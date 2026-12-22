"""Stellar seeing from getfwhm 0.2.1 and QUAC 10.5.0 (MIT, Andrea Rossi)."""
from __future__ import annotations

# Preserve the tested source analysis and profile fitter.
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from astropy.stats import mad_std, sigma_clipped_stats
from photutils.segmentation import SourceCatalog
from scipy.optimize import least_squares

from .reporting import quantity
from . import PhotometryError
from .config import DEFAULTS
from .sources import nearest_neighbor_distance, segment_catalog, source_image

# Retain the thresholds used by the standalone estimator.
DEFAULT_ELONGATION = DEFAULTS.seeing.elongation
GAUSSIAN_FWHM_FACTOR = 2 * np.sqrt(2 * np.log(2))
INITIAL_MOMENT_WIDTH = 5.0
MIN_SOURCE_FWHM = 1.0
MAX_STAR_FWHM = 100.0
MIN_SHAPE_SOURCES = 12


# Limit fitted and moment widths by the image size and the broad stellar ceiling.
def maximum_width(shape):
    return min(MAX_STAR_FWHM, min(shape) / 6)


# Express explicit or measured elongation limits independently of detection and Gaussian profile fitting.
@dataclass
class ElongationSelection:
    minimum: float = 1.
    maximum: float = DEFAULT_ELONGATION
    median: float | None = None
    scatter: float | None = None

    # Identify limits that need the wider profile fit used for elongated stars.
    @property
    def extended(self):
        return self.minimum != 1. or self.maximum != DEFAULT_ELONGATION

    # Reject undefined shapes and select axis ratios within the shared lower/upper interval.
    def accepts(self, elongation: np.ndarray) -> np.ndarray:
        return np.isfinite(elongation) & (elongation >= self.minimum) & (elongation < self.maximum)


# Share background, candidate labels and adaptive areas on the input pixel grid.
@dataclass
class SourceAnalysis:
    labels: np.ndarray
    noise: float
    catalogue: SourceCatalog
    eligible: np.ndarray
    coarse_width: float
    minimum_area: int
    positions: np.ndarray
    neighbours: np.ndarray
    elongation: ElongationSelection = field(default_factory=ElongationSelection)
    options: object = field(default_factory=lambda: DEFAULTS.seeing)

    # Report and enforce the same image-dependent moment-width interval.
    def moment_width_limits(self):
        return (max(MIN_SOURCE_FWHM, .5 * self.coarse_width),
                min(maximum_width(self.labels.shape), 2 * self.coarse_width))


# Keep one set of stellar measurements for both the pipeline and the seeing plot.
class StellarProfiles(NamedTuple):
    positions: np.ndarray
    widths: np.ndarray
    fluxes: np.ndarray

    # Summarize the field by the median and population scatter of fitted stellar widths.
    def seeing(self):
        return float(np.median(self.widths)), float(np.std(self.widths))


# Learn a robust elongation interval without treating population scatter as an error on the median.
def automatic_elongation(values: np.ndarray) -> ElongationSelection:
    values = np.asarray(values, float)
    values = values[np.isfinite(values) & (values >= 1.)]
    if len(values) < MIN_SHAPE_SOURCES:
        raise PhotometryError(f'Automatic elongation needs {MIN_SHAPE_SOURCES} suitable sources; found {len(values)}')
    centre = float(np.median(values))
    scatter = float(mad_std(values))
    # A five-percent relative floor protects nearly identical moment shapes from a zero-width acceptance band.
    tolerance = max(3*scatter, .05*centre)
    return ElongationSelection(max(1., centre-tolerance), centre+tolerance, centre, scatter)


# Apply one consistent brightness, area, shape, isolation and width selection to the FWHM candidate sample.
def stellar_candidate_mask(analysis: SourceAnalysis) -> np.ndarray:
    catalogue = analysis.catalogue
    widths = np.asarray(catalogue.fwhm, float)
    peaks = np.asarray(catalogue.max_value, float)
    xy = analysis.positions
    height, width = analysis.labels.shape
    lower, upper = analysis.moment_width_limits()
    good = np.isfinite(widths) & np.isfinite(peaks)
    good &= analysis.elongation.accepts(np.asarray(catalogue.elongation, float))
    good &= (widths > MIN_SOURCE_FWHM) & (widths >= lower) & (widths <= upper)
    good &= ((peaks >= analysis.options.peak_sigma * analysis.noise)
             & (analysis.neighbours > analysis.options.isolation_widths * widths))
    good &= (xy[:, 0] > widths) & (xy[:, 0] < width-widths)
    good &= (xy[:, 1] > widths) & (xy[:, 1] < height-widths)
    return good & np.isin(catalogue.labels, analysis.eligible)


# Segment once and select candidate areas from the rough stellar population, preserving every neighbour.
def prepare_source_analysis(image, elongation=DEFAULT_ELONGATION, *, background=None, options=DEFAULTS.seeing, locus=False):
    if elongation is not None and (not np.isfinite(elongation) or elongation <= 1):
        raise PhotometryError('Elongation must be finite and greater than 1, or auto')
    selection = ElongationSelection(maximum=np.inf if elongation is None else elongation)
    data, valid, noise, _ = source_image(image) if background is None else background
    segments, catalogue = segment_catalog(data, valid, options.threshold_sigma * noise, options.min_area)
    if segments is None:
        raise PhotometryError('No suitable segmented sources for stellar source analysis')
    widths = np.asarray(catalogue.fwhm, float)
    peaks = np.asarray(catalogue.max_value, float)
    shapes = np.asarray(catalogue.elongation, float)
    # Automatic mode admits all finite axis ratios at this stage, retaining brightness and size requirements.
    bright = np.isfinite(widths) & (widths > MIN_SOURCE_FWHM) & (widths <= maximum_width(image.shape))
    bright &= selection.accepts(shapes) & (peaks >= options.peak_sigma * noise)
    samples = np.sort(widths[bright])
    if locus:
        # The magnitude-dependent locus uses no preliminary width window.
        coarse = 0.
    elif len(samples):
        # The densest factor-1.6 width interval reduces sensitivity to a few extended objects or defects.
        ends = np.searchsorted(samples, samples*1.6, side='right')
        start = int(np.argmax(ends-np.arange(len(samples))))
        coarse = float(np.median(samples[start:ends[start]]))
    else:
        coarse = INITIAL_MOMENT_WIDTH
    # Filter cached region areas; repeating identical thresholding would only remove the same small objects.
    area = max(options.min_area, int(np.ceil(.05*coarse*coarse)))
    eligible = segments.labels[segments.areas >= area]
    xy = np.asarray(catalogue.centroid, float)
    # Undefined centroids still contribute conservative neighbours through their geometric footprint centres.
    if not np.isfinite(xy).all():
        xy = xy.copy()
        for index in np.flatnonzero(~np.isfinite(xy).all(axis=1)):
            section = segments.slices[index]
            pixels = np.argwhere(segments.data[section] == catalogue.labels[index])
            xy[index] = pixels.mean(axis=0)[::-1]+[section[1].start, section[0].start]
    neighbours = nearest_neighbor_distance(xy) if len(xy) > 1 else np.zeros(len(xy))
    analysis = SourceAnalysis(segments.data, noise, catalogue, eligible, coarse, area,
                              xy, neighbours, selection, options)
    # Learn the elongation band before filtering the final sample.
    if elongation is None and not locus:
        pool = stellar_candidate_mask(analysis)
        analysis.elongation = automatic_elongation(shapes[pool])
    return analysis


# Fit a local sky plane first, then a six-parameter elliptical Gaussian with an analytical Jacobian.
def stellar_profile_fwhm(image: np.ndarray, labels: np.ndarray, label: int,
                         position: np.ndarray, width: float, max_radius: float,
                         fallback_noise: float, *, grow_cutout: bool = True,
                         selection: ElongationSelection | None = None,
                         covariance: np.ndarray | None = None,
                         peak_sigma=DEFAULTS.seeing.peak_sigma, with_ratio=False):
    selection = ElongationSelection() if selection is None else selection
    extended_shape = selection.extended
    radius = min(max(6, int(np.ceil(2*width))), int(max_radius))
    x, y = np.rint(position).astype(int)
    if radius < max(6, 1.4*width) or min(x-radius, y-radius) < 0 or (
            x+radius >= image.shape[1] or y+radius >= image.shape[0]):
        return None
    # Mask other regions and invalid pixels, retaining sub-threshold stellar wings and surrounding sky.
    cutout = image[y-radius:y+radius+1, x-radius:x+radius+1]
    regions = labels[y-radius:y+radius+1, x-radius:x+radius+1]
    yy, xx = np.mgrid[y-radius:y+radius+1, x-radius:x+radius+1].astype(float)
    xx, yy = xx-position[0], yy-position[1]
    valid = np.isfinite(cutout) & ((regions == 0) | (regions == label))
    outer = valid & (np.hypot(xx, yy) >= 1.4*width)
    if outer.sum() < 30 or valid.sum() < .8*cutout.size:
        return None
    # Two clipped linear solves remove the local sky slope without three extra nonlinear parameters.
    design = np.column_stack((np.ones(outer.sum()), xx[outer]/radius, yy[outer]/radius))
    sky_values = cutout[outer]
    keep = np.ones(len(sky_values), bool)
    try:
        for _ in range(2):
            plane = np.linalg.lstsq(design[keep], sky_values[keep], rcond=None)[0]
            sky_residual = sky_values-design@plane
            _, centre, local_noise = sigma_clipped_stats(sky_residual[keep], sigma=3)
            if not np.isfinite(local_noise) or local_noise <= 0:
                local_noise = fallback_noise
            keep = np.abs(sky_residual-centre) <= 3*local_noise
            if keep.sum() < 30:
                return None
    except np.linalg.LinAlgError:
        return None
    px, py = xx[valid], yy[valid]
    values = cutout[valid]-(plane[0]+plane[1]*px/radius+plane[2]*py/radius)
    amplitude = float(np.max(values))
    if amplitude < peak_sigma * local_noise:
        return None

    # Evaluate the elliptical profile and its exact derivatives; no numerical derivative images are needed.
    def model_and_jacobian(parameters):
        peak, dx, dy, sx, sy, rho = parameters
        a, b = (px-dx)/sx, (py-dy)/sy
        q = 1-rho*rho
        numerator = a*a+b*b-2*rho*a*b
        profile = np.exp(-numerator/(2*q))
        model = peak*profile
        ax, by = (a-rho*b)/q, (b-rho*a)/q
        jacobian = np.column_stack((profile, model*ax/sx, model*by/sy,
                                    model*a*ax/sx, model*b*by/sy,
                                    model*(a*b/q-rho*numerator/(q*q))))
        return model, jacobian

    # Share the last evaluation between the optimizer's residual and Jacobian calls.
    previous, evaluated = None, None

    # Cache only the current parameter vector; callers never modify the cached arrays.
    def evaluate(parameters):
        nonlocal previous, evaluated
        if previous is None or not np.array_equal(previous, parameters):
            previous = parameters.copy()
            evaluated = model_and_jacobian(parameters)
        return evaluated

    # Normalize residuals by local scatter without interpreting it as an integrated stellar uncertainty.
    def residual(parameters):
        return (evaluate(parameters)[0]-values)/local_noise

    # The exact Jacobian preserves the same parameter and residual conventions as the profile model.
    def jacobian(parameters):
        return evaluate(parameters)[1]/local_noise

    # A broad computational guard bounds fitted sigmas; the measured population sets the narrower sample range.
    sigma = width/GAUSSIAN_FWHM_FACTOR
    maximum_sigma = maximum_width(image.shape)/GAUSSIAN_FWHM_FACTOR
    if extended_shape:
        maximum_sigma *= np.sqrt(2)
    correlation_limit = .999999 if extended_shape else .5
    initial = [amplitude, 0., 0., sigma, sigma, 0.]
    lower = [0., -.5*width, -.5*width, .4, .4, -correlation_limit]
    upper = [np.inf, .5*width, .5*width, maximum_sigma, maximum_sigma, correlation_limit]
    # Moment covariance gives elongated, rotated profiles a suitable start without changing the default fit.
    if (covariance is not None and np.isfinite(covariance).all() and
            np.all(np.diag(covariance) > 0) and np.linalg.det(covariance) > 0):
        sx, sy = np.sqrt(np.diag(covariance))
        initial[3:6] = [np.clip(sx, .401, .999*maximum_sigma),
                        np.clip(sy, .401, .999*maximum_sigma),
                        np.clip(covariance[0, 1]/(sx*sy), -.999*correlation_limit, .999*correlation_limit)]
    try:
        fit = least_squares(residual, initial, jac=jacobian, bounds=(lower, upper),
                            loss='soft_l1', max_nfev=60)
    except (ValueError, np.linalg.LinAlgError):
        return None
    # Validate the fitted shape, centroid, contrast and core residuals independently of optimizer convergence.
    peak, dx, dy, sx, sy, rho = fit.x
    fitted_covariance = np.array([[sx*sx, rho*sx*sy], [rho*sx*sy, sy*sy]])
    eigenvalues = np.linalg.eigvalsh(fitted_covariance)
    fitted_width = GAUSSIAN_FWHM_FACTOR*np.sqrt(np.mean(eigenvalues))
    core = np.hypot(px-dx, py-dy) < fitted_width
    ratio = np.sqrt(eigenvalues[1]/eigenvalues[0]) if eigenvalues[0] > 0 else np.inf
    if (not fit.success or not np.isfinite(fit.x).all() or eigenvalues[0] <= 0 or
            np.any(fit.active_mask[3:5] != 0) or
            not 1.5 <= fitted_width <= maximum_width(image.shape) or
            not selection.accepts(ratio) or
            np.hypot(dx, dy) >= .45*width or peak < 5*local_noise or
            not .7 < fitted_width/width < 2 or not core.any() or
            np.median(np.abs(residual(fit.x)[core]))*local_noise > max(3*local_noise, .2*peak)):
        return None
    # Enlarge once after fitting when needed, respecting neighbours, edges and a valid-pixel area requirement.
    if (grow_cutout and radius < 1.8*fitted_width and
            min(int(max_radius), int(np.ceil(2*fitted_width))) > radius):
        return stellar_profile_fwhm(image, labels, label, position, fitted_width, max_radius,
                                    fallback_noise, grow_cutout=False, selection=selection, peak_sigma=peak_sigma,
                                    with_ratio=with_ratio,
                                    covariance=fitted_covariance if extended_shape else None)
    if valid.sum() <= int(fitted_width+1)**2:
        return None
    # Integrate the fitted sky-subtracted Gaussian for the brightness diagnostic.
    flux = 2 * np.pi * peak * sx * sy * np.sqrt(1 - rho*rho)
    if with_ratio:
        return float(fitted_width), float(flux), float(ratio)
    return float(fitted_width), float(flux)


# Collect the source IDs and widths of accepted profiles on the input grid.
def _fit_stellar_profiles(image: np.ndarray, analysis: SourceAnalysis,
                          selected: np.ndarray, *, with_ratio=False, locus=False):
    # Use QUAC's fitted-width consistency and isolation checks after the quality selection.
    catalogue = analysis.catalogue
    widths = np.asarray(catalogue.fwhm, dtype=float)
    results = []
    for index in np.flatnonzero(selected):
        covariance = np.asarray(catalogue.covariance[index], float) if analysis.elongation.extended else None
        neighbour = analysis.neighbours[index]
        fitted = stellar_profile_fwhm(
            image, analysis.labels, int(catalogue.labels[index]), analysis.positions[index],
            widths[index], np.floor(neighbour/2)-1, analysis.noise, peak_sigma=analysis.options.peak_sigma,
            with_ratio=with_ratio, selection=analysis.elongation, covariance=covariance
        )
        if (fitted is not None and neighbour > analysis.options.isolation_widths * fitted[0]
                and (locus or .5*analysis.coarse_width <= fitted[0] <= 2*analysis.coarse_width)):
            results.append((index, *fitted))
    if not locus and len(results) < analysis.options.min_stars:
        raise PhotometryError(
            f'Only {len(results)} suitable stars for stellar FWHM estimation; need at least {analysis.options.min_stars}'
        )
    return results

# Apply the historical cuts for numeric limits and the standalone seeing command.
def profile_candidates(analysis, report=None, selection=None):
    options = analysis.options
    selected = stellar_candidate_mask(analysis)
    if selection is not None:
        selected &= selection(analysis)
    # Report the cuts on the analysis grid before fitting individual profiles.
    if report is not None:
        lower, upper = analysis.moment_width_limits()
        shape = analysis.elongation
        mode = 'automatic' if shape.median is not None else 'fixed'
        report(f'Seeing selection: {len(analysis.catalogue)} segments; '
               f'{selected.sum()} profile candidates. Threshold {options.threshold_sigma:g}x sky RMS, '
               f'minimum area {analysis.minimum_area} pixels, peak at least '
               f'{options.peak_sigma:g}x sky RMS.')
        report(f'Seeing constraints: coarse width {quantity(analysis.coarse_width)} px; '
               f'moment width {quantity(lower)} to {quantity(upper)} px (strictly > {MIN_SOURCE_FWHM:g}); '
               f'nearest neighbor farther than {options.isolation_widths:g} widths.')
        report(f'Elongation ({mode}): {quantity(shape.minimum)} <= major/minor < {quantity(shape.maximum)}.')
        if shape.median is not None:
            report(f'Elongation sample: median {quantity(shape.median, shape.scatter)}, robust scatter {quantity(shape.scatter, shape.scatter)}.')
    return selected


# Return accepted profiles and the elongation interval for standalone callers.
def measure_profiles_with_elongation(image, elongation=DEFAULT_ELONGATION, *,
                                     background=None, report=None, selection=None, options=DEFAULTS.seeing):
    analysis = prepare_source_analysis(image, elongation, background=background, options=options)
    selected = profile_candidates(analysis, report, selection)
    fitted = _fit_stellar_profiles(image, analysis, selected)
    indices, widths, fluxes = np.asarray(fitted).T
    indices = indices.astype(int)
    if report is not None:
        ratios = np.asarray(analysis.catalogue.elongation, dtype=float)[indices]
        report(f'Seeing: {len(widths)} stars used for FWHM; fitted widths '
               f'{quantity(widths.min())} to {quantity(widths.max())} input px; '
               f'median stellar elongation {quantity(np.median(ratios))}.')
    return StellarProfiles(analysis.positions[indices], widths, fluxes), analysis.elongation


# Return accepted positions, widths, and fluxes on the native pixel grid.
def measure_profiles(image, elongation=DEFAULT_ELONGATION, *,
                     background=None, report=None, selection=None, options=DEFAULTS.seeing):
    profiles, _ = measure_profiles_with_elongation(image, elongation, background=background, report=report,
                                                  selection=selection, options=options)
    return profiles


# Summarize the stellar profiles and return their positions for PSF training.
def estimate(image, elongation=DEFAULT_ELONGATION, *, background=None, report=None, options=DEFAULTS.seeing):
    profiles = measure_profiles(image, elongation, background=background, report=report, options=options)
    fwhm, scatter = profiles.seeing()
    return fwhm, scatter, profiles.positions
