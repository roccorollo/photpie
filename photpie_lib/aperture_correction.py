"""Empirical stellar growth curves extrapolated to a standard aperture radius."""
from __future__ import annotations

# Fit a monotone Moffat growth curve to measured relative aperture fluxes.
import numpy as np
from astropy.stats import mad_std, sigma_clip
from astropy.table import Table
from scipy.optimize import least_squares

from .aperture import measure
from . import PhotometryError
from .config import DEFAULTS

# Express the measured growth curve and reference radius in FWHM units.
GROWTH_RADII = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
REFERENCE_RADIUS = 10.


# Integrate the circular Moffat profile over radius, in units of its FWHM.
def encircled_energy(radius, inverse_beta):
    r2 = (2 * np.asarray(radius))**2
    if inverse_beta == 0:
        return -np.expm1(-r2 * np.log(2.))
    scale = np.expm1(inverse_beta * np.log(2.))
    return -np.expm1((1. - 1. / inverse_beta) * np.log1p(r2 * scale))


# Keep robust statistics for reference-flux ratios shared by at least three stars.
def _summary(science, reference):
    valid = np.isfinite(science) & np.isfinite(reference) & (science > 0) & (reference > 0)
    offsets = -2.5 * np.log10(reference[valid] / science[valid])
    if len(offsets) < 3:
        return np.nan, np.nan, len(offsets)
    offsets = sigma_clip(offsets, sigma=3, maxiters=3, stdfunc=mad_std).compressed()
    if len(offsets) < 3:
        return np.nan, np.nan, len(offsets)
    return float(np.median(offsets)), float(np.std(offsets)), len(offsets)


# Fit robust median growth ratios and return the extrapolated outer flux multiplier.
def fit_growth(relative_flux):
    # The outer aperture normalizes all curves, so its ratio is fixed at one.
    seen = np.isfinite(relative_flux) & (relative_flux > 0)
    usable = np.count_nonzero(seen, axis=0) >= 3
    usable[-1] = False
    if usable.sum() < 3:
        return np.nan, np.nan
    radius = GROWTH_RADII[usable]
    ratios = np.array([np.median(column[good])
                       for column, good in zip(relative_flux[:, usable].T, seen[:, usable].T)])

    # Scale the fit to the measured outer radius; beta > 1 ensures a finite asymptote.
    def residual(parameters):
        inverse_beta = parameters[0]
        anchor_energy = encircled_energy(GROWTH_RADII[-1], inverse_beta)
        return encircled_energy(radius, inverse_beta) / anchor_energy - ratios

    fit = least_squares(residual, [.25], bounds=(0., .98), loss='soft_l1', f_scale=.01)
    if not fit.success:
        return np.nan, np.nan
    inverse_beta = float(fit.x[0])
    tail = encircled_energy(REFERENCE_RADIUS, inverse_beta) / encircled_energy(GROWTH_RADII[-1], inverse_beta)
    return inverse_beta, float(tail)


# Fit the median surface brightness in non-overlapping radial bins, retaining negative samples.
def _wing_fit(profiles, edges, norm):
    # Reject profiles with no measurable outer signal instead of forcing a positive tail.
    if len(profiles) < 3:
        return np.nan, np.nan, 'too few profiles'
    profile = np.median(profiles, axis=0)
    outer = (edges[:-1] >= 2.) & (edges[1:] <= 3.)
    if np.median(profile[outer]) <= 0 or profile[0] <= 0:
        return np.nan, np.nan, 'nonpositive wings'

    # Fit a free amplitude with the measured FWHM fixed, integrating over each ring.
    area = np.pi * np.diff(edges**2)

    # Compare surface brightness in units of core flux per squared FWHM.
    def residual(parameters):
        amplitude, inverse_beta = parameters
        return amplitude * np.diff(encircled_energy(edges, inverse_beta)) / area - profile

    # Scale the robust loss to the observed profile, independent of image units.
    fit = least_squares(residual, [1., .3], bounds=([0., 0.], [np.inf, .98]),
                        loss='soft_l1', f_scale=.1 * profile[0], gtol=1e-12)
    amplitude, inverse_beta = fit.x
    if not fit.success or np.any(fit.active_mask) or not 0 < inverse_beta < .98:
        return np.nan, np.nan, 'fit at limit'

    # The empirical core already contains one unit of flux inside the normalization radius.
    inner, outer = encircled_energy([norm, REFERENCE_RADIUS], inverse_beta)
    correction = -2.5 * np.log10(1. + amplitude * (outer - inner))
    return float(correction), float(1. / inverse_beta), 'ok'


# Sample larger cutouts of the PSF stars using the same sky and core flux as the growth curve.
def _wing_diagnostic(data, mask, labels, measured, fwhm, norm, growth):
    # Limit the transition to the measured radial range and require complete radial coverage.
    edges = np.linspace(1.5, GROWTH_RADII[-1], 15)
    profiles = []
    half = int(np.ceil(edges[-1] * fwhm))
    if edges[0] <= norm <= edges[-1]:
        for row in measured:
            x, y, flux = row['x'], row['y'], row['flux']
            i, j = round(x), round(y)
            if not np.isfinite(flux) or flux <= 0 or i-half < 0 or j-half < 0:
                continue
            if i+half >= data.shape[1] or j+half >= data.shape[0]:
                continue

            # Exclude neighboring segments even when the PSF refinement removed their cores.
            box = np.s_[j-half:j+half+1, i-half:i+half+1]
            yy, xx = np.ogrid[j-half:j+half+1, i-half:i+half+1]
            radius = np.hypot(xx-x, yy-y) / fwhm
            good = ~mask[box] & np.isfinite(data[box])
            if labels is not None:
                good &= (labels[box] == 0) | (labels[box] == labels[j, i])
            values = (data[box] - row['sky']) * fwhm**2 / flux

            # Take the median within each ring to suppress residual companion light.
            profile = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                ring = (radius >= lo) & (radius < hi)
                pixels = values[ring & good]
                if len(pixels) < max(3, .5 * ring.sum()):
                    break
                profile.append(np.median(pixels))
            else:
                profiles.append(profile)

    # Keep both estimators separate from the fitted zeropoints.
    wing, beta, status = _wing_fit(profiles, edges, norm)
    if not edges[0] <= norm <= edges[-1]:
        status = 'normalization outside wing range'
    return dict(growth_correction_mag=float(growth), psf_wing_correction_mag=wing,
                delta_c_mag=wing - float(growth), wing_stars=len(profiles),
                wing_beta=beta, wing_status=status)


# Map each measured stellar aperture to the extrapolated 10 FWHM reference.
def derive(data, mask, variance, xy, radii, fwhm, *, sky_mask=None, labels=None,
           norm_radius=None, options=DEFAULTS.aperture):
    # Reuse the science aperture routine and leave the sky annulus outside all apertures.
    growth_radii = GROWTH_RADII * fwhm
    apertures = np.unique([*radii, *growth_radii])
    if options.annulus_inner_fwhm is None:
        inner = apertures[-1] + .5 * fwhm
    else:
        inner = options.annulus_inner_fwhm * fwhm
        if inner <= apertures[-1]:
            raise PhotometryError('aperture.annulus_inner_fwhm must place the annulus outside all apertures, '
                                  f'including the growth curve (largest radius {apertures[-1] / fwhm:g} FWHM)')
    annulus = (inner, inner + options.annulus_width_fwhm * fwhm)
    measured = measure(data, mask, variance, xy, apertures, annulus, sky_mask=sky_mask)
    fluxes = np.asarray(measured['flux']).reshape(len(xy), len(apertures))
    growth = fluxes[:, np.searchsorted(apertures, growth_radii)]
    anchor = growth[:, -1]
    # Require finite positive anchor flux before normalizing each stellar growth curve.
    relative = np.divide(growth, anchor[:, None], out=np.full_like(growth, np.nan),
                         where=(np.isfinite(anchor) & (anchor > 0))[:, None])
    inverse_beta, tail = fit_growth(relative)
    reference = anchor * tail
    reference_px = REFERENCE_RADIUS * fwhm

    # Preserve the measured-to-outer correction and apply only the fitted tail beyond it.
    rows = [('aperture', radius, reference_px, *_summary(fluxes[:, index], reference))
            for radius, index in zip(radii, np.searchsorted(apertures, radii))]
    rows.append(('psf', np.nan, np.nan, np.nan, np.nan, 0))
    table = Table(rows=rows, names=('method', 'radius_px', 'reference_px', 'correction', 'scatter', 'n_stars'))
    table.meta.update({'growth_outer_radius_px': float(growth_radii[-1]),
                       'growth_inverse_beta': inverse_beta, 'growth_flux_multiplier': tail})
    # Reuse the exact core aperture and local sky for the PSF wing diagnostic.
    if norm_radius is not None:
        core = measured[measured['radius_px'] == norm_radius]
        growth = table['correction'][list(radii).index(norm_radius)] if norm_radius in radii else np.nan
        if norm_radius == reference_px:
            growth = 0.
        table.meta.update(_wing_diagnostic(data, mask, labels, core, fwhm, norm_radius / fwhm, growth))
    return table, annulus
