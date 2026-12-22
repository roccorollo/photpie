"""Measure and rank the stellar population used for Photpie PSF training."""
from __future__ import annotations

# Work on the same pixel grid and noise model used by the final photometry.
from dataclasses import replace

import numpy as np
from astropy.stats import mad_std
from astropy.table import Table
from numpy.polynomial.legendre import leggauss
from scipy.spatial import cKDTree

from . import PhotometryError, fwhm, psf, sources
from .reporting import quantity

# Empirical cuts tested with native segmentation and integrated segment fluxes.
MIN_SN = 20.
MAX_DISTANCE = 2.5
MAX_RISK = .01
ISOLATION_REFERENCE_FWHM = 3.0
ISOLATION_SEARCH_FWHM = 4.0

# Reuse the quadrature nodes and weights for all integrations over a stamp.
MOFFAT_NODES, MOFFAT_WEIGHTS = leggauss(40)


# Sum independent pixel variances over each segment, respecting nonconsecutive labels.
def segment_sn(flux, ids, labels, variance):
    total = np.bincount(labels.ravel(), weights=variance.ravel())[ids]
    return np.divide(flux, np.sqrt(total), out=np.full(len(ids), np.nan), where=total > 0)


# Model the stellar width and axis ratio in equal-population magnitude intervals.
def locus_distance(mag, width, elongation):
    distance = np.full(len(mag), np.inf)
    valid = np.isfinite(mag) & np.isfinite(width) & (width > 0) & np.isfinite(elongation)
    ids = np.flatnonzero(valid)
    ordered = ids[np.argsort(mag[ids])]
    if not len(ids):
        return distance

    # Locate the peak in log width without fitting a Gaussian to the full population.
    for group in np.array_split(ordered, max(1, len(ids)//40)):
        logw = np.log(width[group])
        grid = np.linspace(logw.min(), logw.max(), 256)
        density = np.exp(-.5*((grid[:, None]-logw)/.08)**2).sum(axis=1)
        core = group[abs(logw-grid[np.argmax(density)]) < np.log(1.25)]
        if len(core) < 5:
            core = group

        # Protect nearly identical profiles from zero robust dispersion.
        f, e = np.median(width[core]), np.median(elongation[core])
        sf = max(mad_std(width[core]), .03*f)
        se = max(mad_std(elongation[core]), .05*e)
        distance[group] = np.hypot((width[group]-f)/sf, (elongation[group]-e)/se)
    return distance


# Cap only the S/N contribution to the optional morphology-based scores.
def score(sn, distance, options):
    if options.ranking == 'SN':
        return sn
    weight = np.minimum(sn, options.l_snr)
    if options.ranking == 'R':
        return weight/(1+distance**2)
    return weight*np.exp(-.5*distance**2)


# Store both morphology and signal on the same segment for selection and diagnostics.
def _measurements(xy, flux, sn, width, elongation):
    with np.errstate(divide='ignore', invalid='ignore'):
        mag = -2.5*np.log10(flux)
    d = locus_distance(mag, width, elongation)
    return Table([*xy.T, mag, sn, width, elongation, d],
                 names=('x', 'y', 'segment_mag', 'snr', 'width', 'elongation', 'distance'))


# Select isolated, bright profiles before learning the locus, with no global shape cap.
def _preselect(analysis, sn, mask):
    w = np.asarray(analysis.catalogue.fwhm, float)
    ratios = np.asarray(analysis.catalogue.elongation, float)
    xy = analysis.positions
    edge = np.min(np.minimum(xy, np.array(mask.shape[::-1])-1-xy), axis=1)
    good = (w > fwhm.MIN_SOURCE_FWHM) & (w <= min(fwhm.MAX_STAR_FWHM, min(mask.shape)/6))
    good &= np.isfinite(ratios) & (ratios >= 1) & np.isfinite(sn) & (sn > MIN_SN)
    good &= (analysis.neighbours > analysis.options.isolation_widths*w) & (edge > 2*w)
    # Reject masked cores even when the segmentation omitted the saturated pixels.
    for j in np.flatnonzero(good):
        x, y = np.rint(xy[j]).astype(int)
        r = int(np.ceil(w[j]))
        good[j] = not mask[y-r:y+r+1, x-r:x+r+1].any()
    return good


# Measure Gaussian profiles once for seeing, candidate scoring and plotting.
def profiles(image, background, variance, mask, options, report, *, fixed=False):
    auto = options.elongation == 'auto'
    analysis = fwhm.prepare_source_analysis(image, None if auto else options.elongation,
                                            background=background, options=options, locus=auto)
    cat = analysis.catalogue
    flux = np.asarray(cat.segment_flux, float)
    sn = segment_sn(flux, cat.labels, analysis.labels, variance)
    if auto:
        selected = _preselect(analysis, sn, mask)
        report(f'Seeing selection: {len(cat)} segments; {sum(selected)} profile candidates.')
        report(f'Seeing constraints: integrated S/N > {MIN_SN:g}, peak at least {options.peak_sigma:g}x local RMS.')
        report(f'Elongation (auto): stellar locus D < {MAX_DISTANCE:g}, no fixed maximum.')
    else:
        selected = fwhm.profile_candidates(analysis, report)

        # Count only segments blocked by the explicit shape cut, holding all other cuts fixed.
        relaxed = replace(analysis, elongation=fwhm.ElongationSelection(maximum=np.inf))
        rejected = sum(fwhm.stellar_candidate_mask(relaxed) & ~selected & (sn > MIN_SN))
        if sum(selected & (sn > MIN_SN)) < 15 and rejected:
            report(f'WARNING: elongation alone excludes {rejected} additional segments before fitting. '
                   'Review the limit or try auto. No cut was relaxed.')

    # Numeric limits retain the historical seeing sample. Only auto applies the locus cut.
    fitted = fwhm._fit_stellar_profiles(image, analysis, selected, with_ratio=True, locus=auto)
    if not fitted:
        raise PhotometryError('No valid Gaussian profiles for the stellar locus')
    ids, widths, _, ratios = np.asarray(fitted).T
    ids = ids.astype(int)
    t = _measurements(analysis.positions[ids], flux[ids], sn[ids], widths, ratios)
    t['selected'] = t['distance'] < MAX_DISTANCE if auto else np.ones(len(t), bool)
    count = int(sum(t['selected']))
    minimum = 3 if fixed else options.min_stars
    if count < minimum:
        raise PhotometryError(f'Only {count} stellar profiles after selection; need at least {minimum}')
    used = t[t['selected']]
    report(f'Seeing: {count} stars used for {"PSF screening" if fixed else "FWHM"}; fitted widths '
           f'{quantity(min(used["width"]))} to {quantity(max(used["width"]))} px; '
           f'median stellar elongation {quantity(np.median(used["elongation"]))}.')
    return t


# Keep the supplied-width workflow independent of the minimum seeing sample size.
def fixed_candidates(detections, labels, variance, width, settings):
    xy = sources.positions(detections)
    sn = segment_sn(detections['flux'], detections['id'], labels, variance)
    good = (sources.nearest_neighbor_distance(xy) > settings.isolation.training_fwhm*width)
    good &= (detections['width'] > 1) & (detections['width'] < 1.7*width)
    good &= (detections['elongation'] >= 1) & (detections['elongation'] < settings.seeing.elongation)
    good &= np.isfinite(sn) & (sn > MIN_SN)
    t = _measurements(xy[good], detections['flux'][good], sn[good],
                      detections['width'][good], detections['elongation'][good])
    t['selected'] = np.ones(len(t), bool)
    return t


# Weight a neighbor by its separation in FWHM units within the search radius.
def isolation_weight(distance_fwhm):
    distance_fwhm = np.asarray(distance_fwhm)
    return np.where(distance_fwhm <= ISOLATION_SEARCH_FWHM,
                    (ISOLATION_REFERENCE_FWHM / np.maximum(1, distance_fwhm)) ** 3, 0.)


# Integrate a circular Moffat over a square centered on the rounded training pixel.
def moffat_square_flux(half_width, center, width, beta=2.5):
    grid = MOFFAT_NODES * half_width
    alpha = width / (2 * np.sqrt(2 ** (1 / beta) - 1))
    x, y = center
    values = (1 + ((grid[None, :] - x)**2 + (grid[:, None] - y)**2) / alpha**2) ** (-beta)
    return half_width**2 * (MOFFAT_WEIGHTS @ values @ MOFFAT_WEIGHTS)


# Estimate relative neighbor contamination, integrating on the stamp when requested.
def isolation(points, detections, data, mask, error, width, threshold, *, stamp_radius=None, beta=2.5):
    points = np.asarray(points, dtype=float)
    xy = sources.positions(detections)
    tree = cKDTree(xy)
    distance, index = tree.query(points)
    flux = np.asarray(detections['flux'])
    matched = (distance < .5*width) & (flux[index] > 0)
    significant = sources.significant_peaks(xy, data, mask, error, threshold)
    risk = np.full(len(points), np.inf)
    for i in np.flatnonzero(matched):
        j = np.asarray(tree.query_ball_point(points[i], ISOLATION_SEARCH_FWHM * width), int)
        j = j[(j != index[i]) & significant[j]]
        if not len(j):
            risk[i] = 0.
            continue
        if stamp_radius is None:
            r = np.linalg.norm(xy[j]-points[i], axis=1)/width
            weights = isolation_weight(r)
        else:
            # Match Photutils' odd cutout placement, including half-pixel ties toward the lower pixel.
            origin = np.ceil(points[i] - .5)
            edge = stamp_radius + .5
            own = moffat_square_flux(edge, points[i] - origin, width, beta)
            weights = np.array([moffat_square_flux(edge, neighbor - origin, width, beta)
                                for neighbor in xy[j]]) / own
        risk[i] = np.sum(np.maximum(flux[j], 0) * weights) / flux[index[i]]
    return risk


# Screen both training passes against the same measurements on the original image.
def screen(t, detections, data, mask, error, width, settings, report):
    weight = settings.isolation.weight
    radius = psf.stamp_radius(width, settings.psf) if weight == 'moffat' else None
    risk = isolation(sources.positions(t), detections, data, mask, error, width,
                     settings.isolation.neighbor_peak_sigma, stamp_radius=radius)
    t['risk'] = risk
    t['score'] = score(t['snr'], t['distance'], settings.psf)
    valid = t['selected'] & np.isfinite(t['snr']) & (t['snr'] > MIN_SN)
    t['eligible'] = valid & (risk < MAX_RISK)
    report(f'Initial PSF: {sum(t["eligible"])} isolated candidates for up to {settings.psf.initial_max_stars} '
           f'stars, ranking {settings.psf.ranking}, isolation weight {weight}.')
    report(f'Integrated S/N > {MIN_SN:g}: {sum(valid)}; unmatched or invalid flux: '
           f'{sum(valid & ~np.isfinite(risk))}; neighbor risk >= {MAX_RISK:g}: '
           f'{sum(valid & np.isfinite(risk) & (risk >= MAX_RISK))}.')
    return t[t['eligible']]
