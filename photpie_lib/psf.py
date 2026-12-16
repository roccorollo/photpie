"""Empirical PSF construction and grouped fitting on sky-subtracted images."""
from __future__ import annotations

# Use Photutils for ePSF construction, grouping, and model rendering.
import numpy as np
from astropy.io import fits
from astropy.nddata import NDData
from astropy.table import Table, vstack
from photutils.aperture import CircularAperture
from photutils.centroids import centroid_2dg, centroid_com
from photutils.datasets import make_model_image
from photutils.psf import EPSFBuilder, ImagePSF, PSFPhotometry, SourceGrouper, extract_stars
from scipy.spatial import cKDTree

from .reporting import quantity
from . import PhotometryError
from .config import DEFAULTS, datamax_percentage
from .fwhm import ElongationSelection
from .sources import detect, merge_positions, nearest_neighbor_distance, positions, significant_peaks


# Convert a radius to the size of an odd square fit or model footprint.
def _box(radius):
    return 2 * int(np.ceil(radius)) + 1


# Resolve the PSF-only upper training limit from the input image's saturation metadata.
def training_datamax(value, saturation):
    if value == 'off':
        return None
    percent = datamax_percentage(value)
    if percent is not None:
        if saturation is None or not np.isfinite(saturation) or saturation <= 0:
            return None
        return percent / 100 * saturation
    return value


# Build and return an empirical model and the positions and fluxes accepted by the fitter.
def build(data, mask, candidates, fwhm, limit, *, datamin=None, datamax=None, options=DEFAULTS.psf):
    # Refuse cutouts at the edges or with invalid pixels at the center.
    radius = int(np.ceil(options.stamp_fwhm * fwhm + options.stamp_padding_px))
    candidates = np.asarray(candidates, dtype=float)
    xy = np.rint(candidates).astype(int)
    ny, nx = data.shape
    inside = ((xy[:, 0] >= radius) & (xy[:, 0] < nx - radius)
              & (xy[:, 1] >= radius) & (xy[:, 1] < ny - radius))
    xy, candidates = xy[inside], candidates[inside]
    usable = ~mask[xy[:, 1], xy[:, 0]]
    # Optional training limits apply to all valid pixels in the sky-subtracted cutout.
    if datamin is not None or datamax is not None:
        lower = -np.inf if datamin is None else datamin
        upper = np.inf if datamax is None else datamax
        outside = ~mask & ((data < lower) | (data > upper))
        for index in np.flatnonzero(usable):
            x, y = xy[index]
            usable[index] = not outside[y-radius:y+radius+1, x-radius:x+radius+1].any()
    xy, candidates = xy[usable], candidates[usable]
    rank = np.argsort(data[xy[:, 1], xy[:, 0]])[::-1]
    seeds = candidates[rank[:limit]]
    if len(seeds) < 3:
        raise PhotometryError('Fewer than three candidate stars can supply a PSF cutout')
    stars = extract_stars(NDData(data, mask=mask), Table(seeds, names=('x', 'y')), size=_box(radius))
    # Oversampling needs stars in each half-pixel phase along both axes.
    halves = np.floor(2 * (seeds % 1)).astype(int)
    phase_counts = np.bincount(halves[:, 0] + 2 * halves[:, 1], minlength=4)
    oversampling = options.oversampling
    if oversampling == 'auto':
        oversampling = 2 if np.min(phase_counts) >= 2 else 1
    try:
        # Build the empirical profile before explicitly setting its flux scale.
        model, fitted = EPSFBuilder(oversampling=oversampling, maxiters=options.max_iters, progress_bar=False,
                                   norm_radius=radius)(stars)
    except ValueError as error:
        raise PhotometryError(f'Could not build an empirical PSF: {error}') from error
    # Reject models built from profiles that wandered away from their original source.
    accepted = [star for star in fitted.all_good_stars
                if np.isfinite(star.flux) and star.flux > 0
                and np.linalg.norm(star.center - seeds[star.id_label - 1]) <= .55 * fwhm]
    if len(accepted) < 3 or len(accepted) < len(seeds) / 2 or not np.isfinite(model.data).all():
        raise PhotometryError('Too few stable PSF profiles or an invalid PSF model')

    # Keep the original amplitude convention during iterative neighbor removal.
    model.meta['stamp_radius_px'] = radius
    return model, np.asarray([star.center for star in accepted]), np.asarray([star.flux for star in accepted])


# Normalize a trained profile and return the matching conversion for its fitted amplitudes.
def normalize(model, norm_radius):
    # Reject clipped apertures and require the square sampling used for training.
    if norm_radius > model.meta['stamp_radius_px']:
        raise PhotometryError('PSF normalization aperture exceeds the stamp. Increase psf.stamp_fwhm '
                              'or decrease psf.normalization_fwhm.')
    oversampling = model.oversampling[0]
    if oversampling != model.oversampling[1]:
        raise PhotometryError('PSF normalization requires equal sampling on both axes')

    # Integrate at the model origin, converting oversampled cell areas to image pixels.
    aperture = CircularAperture(model.origin, r=norm_radius * oversampling)
    enclosed, _ = aperture.do_photometry(model.data, method='exact')
    scale = enclosed[0] / oversampling**2
    if not np.isfinite(scale) or scale <= 0:
        raise PhotometryError('PSF normalization requires positive finite enclosed flux')

    # Rebuild the interpolator and rescale training amplitudes to preserve their model images.
    normalized = ImagePSF(model.data / scale, origin=model.origin, oversampling=model.oversampling,
                          fill_value=model.fill_value)
    normalized.meta.update(model.meta, normalization_radius_px=norm_radius)
    return normalized, scale


# Retain flux estimates with usable fit coordinates and a positive model amplitude.
def usable(table):
    return (np.isfinite(table['flux_fit']) & (table['flux_fit'] > 0)
            & np.isfinite(table['x_fit']) & np.isfinite(table['y_fit'])
            & ((table['flags'] & (2 | 4 | 8 | 32)) == 0))


# Estimate alternate centers in a masked cutout and keep the seed when the solution is implausible.
def centers(data, mask, selected, fwhm, mode, *, cbox_px=DEFAULTS.centering.cbox_px,
            cbox_fwhm=DEFAULTS.centering.cbox_fwhm):
    if mode in ('fixed', 'psf'):
        return selected
    measured = selected.copy()
    # Convert the configured full width to a radius, or derive it from the seeing.
    if cbox_fwhm is not None:
        # Select the smallest odd width covering the requested span, at least 3 pixels.
        radius = max(1, int(np.ceil((cbox_fwhm * fwhm - 1) / 2)))
    elif cbox_px == 'auto':
        radius = max(2, int(np.ceil(fwhm)))
    else:
        radius = cbox_px // 2
    limit = max(1., .45 * fwhm)
    ny, nx = data.shape
    centroid = centroid_com if mode == 'com' else centroid_2dg
    for index, position in enumerate(selected):
        if not np.isfinite(position).all():
            continue
        x, y = np.rint(position).astype(int)
        if not (0 <= x < nx and 0 <= y < ny):
            continue
        x0, y0 = max(0, x - radius), max(0, y - radius)
        region = np.s_[y0:min(ny, y + radius + 1), x0:min(nx, x + radius + 1)]
        if np.count_nonzero(~mask[region]) < 7:
            continue
        try:
            candidate = centroid(data[region], mask=mask[region]) + [x0, y0]
        except (ValueError, np.linalg.LinAlgError):
            continue
        if (np.isfinite(candidate).all() and (candidate >= 0).all()
                and (candidate <= [nx - 1, ny - 1]).all()
                and np.linalg.norm(candidate - position) <= limit):
            measured[index] = candidate
    return measured


# Fit requested positions together with nearby detections using one shared sky model.
def fit(data, mask, error, model, selected, fwhm, neighbors=None, *,
        options=DEFAULTS.psf, isolation=DEFAULTS.isolation, fixed_center=False):
    # Keep requested IDs first and only include neighbors of a requested fit.
    selected = np.asarray(selected, float).reshape(-1, 2)
    if not len(selected):
        return empty_fits()
    fit_size = _box(options.fit_half_width_px if fwhm <= options.fit_transition_px
                    else options.fit_half_width_fwhm * fwhm)
    keep = ((selected[:, 0] >= 0) & (selected[:, 0] <= data.shape[1] - 1)
            & (selected[:, 1] >= 0) & (selected[:, 1] <= data.shape[0] - 1)
            & np.isfinite(selected).all(axis=1))
    ids = np.flatnonzero(keep)
    seeds = selected[keep]
    if not len(seeds):
        return empty_fits()
    if neighbors is not None and len(neighbors):
        distance, _ = cKDTree(seeds).query(neighbors)
        extra = (distance > max(1., .45 * fwhm)) & (distance < 1.8 * fwhm)
        chosen = neighbors[extra]
        extra[extra] = significant_peaks(chosen, data, mask, error, threshold=isolation.neighbor_peak_sigma)
        seeds = np.vstack((seeds, neighbors[extra]))
        ids = np.r_[ids, np.arange(len(selected), len(selected) + extra.sum())]

    # Exclude completely invalid boxes so an out-of-coverage position cannot abort a whole group.
    radius = fit_size // 2
    ny, nx = mask.shape
    covered = []
    for x, y in np.rint(seeds).astype(int):
        window = mask[max(0, y-radius):min(ny, y+radius+1), max(0, x-radius):min(nx, x+radius+1)]
        covered.append(window.size - window.sum() >= 7)
    seeds, ids = seeds[covered], ids[covered]
    if not len(ids):
        return empty_fits()

    identifiers = SourceGrouper(1.6 * fwhm)(seeds[:, 0], seeds[:, 1])
    # Pass all manageable groups in one call, keeping global target IDs.
    groups, counts = np.unique(identifiers, return_counts=True)
    oversized = np.isin(identifiers, groups[counts > 25])
    needed = np.isin(identifiers, identifiers[ids < len(selected)])
    active = ~oversized & needed
    result = empty_fits()
    if active.any():
        # Photutils 2.0.2 joins on contiguous IDs. Restore the caller's IDs after fitting.
        original_ids = ids[active] + 1
        init = Table([np.arange(1, len(original_ids) + 1), seeds[active, 0], seeds[active, 1],
                      identifiers[active]], names=('id', 'x_init', 'y_init', 'group_id'))
        # Estimate the starting flux in a circular aperture before fitting the model to the pixels.
        fit_model = model
        if fixed_center:
            fit_model = model.copy()
            fit_model.x_0.fixed = fit_model.y_0.fixed = True
        photometry = PSFPhotometry(fit_model, fit_size, xy_bounds=max(1., .45 * fwhm),
                                   aperture_radius=options.flux_aperture_fwhm * fwhm)
        result = photometry(data, mask=mask, error=error, init_params=init)[result.colnames]
        result['id'] = original_ids[np.asarray(result['id'], dtype=int) - 1]
        result = result[np.asarray(result['id']) <= len(selected)]
    rejected = empty_fits()
    for id_ in ids[oversized & (ids < len(selected))]:
        rejected.add_row((id_ + 1, np.nan, np.nan, np.nan, np.nan, 64))
    return vstack([result, rejected], metadata_conflicts='silent') if len(rejected) else result


# Provide a predictable table even if no coordinates were measurable.
def empty_fits():
    return Table(names=('id', 'x_fit', 'y_fit', 'flux_fit', 'flux_err', 'flags'),
                 dtype=(int, float, float, float, float, int))


# Subtract only explicitly requested, usable fit components from the supplied image.
def subtract(data, model, table, fwhm):
    good = table[usable(table)]
    if not len(good):
        return data.copy()
    return data - render(data.shape, model, good['x_fit'], good['y_fit'], good['flux_fit'], fwhm)


# Render fitted or artificial sources using the same model footprint and normalization.
def render(shape, model, x, y, flux, fwhm):
    parameters = Table([x, y, flux], names=('x_0', 'y_0', 'flux'))
    half_width = model.meta.get('stamp_radius_px', DEFAULTS.psf.stamp_fwhm * fwhm + DEFAULTS.psf.stamp_padding_px)
    return make_model_image(shape, model, parameters, model_shape=_box(half_width))


# Serialize the pixel grid, center, and finite rendering footprint for reuse.
def write_model(path, model, fwhm):
    header = fits.Header({'OVERSMPX': int(model.oversampling[1]), 'OVERSMPY': int(model.oversampling[0]),
                          'PSFORIGX': float(model.origin[0]), 'PSFORIGY': float(model.origin[1]),
                          'PSFFILL': float(model.fill_value), 'FWHMPIX': float(fwhm)})
    if 'stamp_radius_px' in model.meta:
        header['PSFHWID'] = model.meta['stamp_radius_px']
    if 'normalization_radius_px' in model.meta:
        header['PSFNORM'] = (model.meta['normalization_radius_px'], 'Unit-flux aperture radius in image pixels')
    fits.writeto(path, model.data, header, checksum=True)


# Rebuild the saved Photutils model without altering its fitted flux normalization.
def read_model(path, fwhm=None):
    data, header = fits.getdata(path, header=True)
    # Older PSF files used the central pixel as the origin and did not store the FWHM.
    if data.ndim != 2 or not {'OVERSMPY', 'OVERSMPX'}.issubset(header):
        raise PhotometryError('Expected a 2-D photpie PSF with OVERSMPX and OVERSMPY')
    fallback = ((data.shape[1] - 1) / 2, (data.shape[0] - 1) / 2)
    origin = (header.get('PSFORIGX', fallback[0]), header.get('PSFORIGY', fallback[1]))
    fwhm = header.get('FWHMPIX') if fwhm is None else fwhm
    if fwhm is None or not np.isfinite(fwhm) or fwhm <= 0:
        raise PhotometryError('Supply --fwhm in pixels for a PSF without a saved FWHM')
    model = ImagePSF(data, oversampling=(header['OVERSMPY'], header['OVERSMPX']),
                     origin=origin, fill_value=header.get('PSFFILL', 0.0))
    if header.get('PSFHWID', 0) > 0:
        model.meta['stamp_radius_px'] = int(header['PSFHWID'])
    # Saved amplitudes already use the original model scale, including older unmarked files.
    if 'PSFNORM' in header:
        model.meta['normalization_radius_px'] = header['PSFNORM']
    return model, fwhm


# Refine an initial PSF after searching the residual and cleaning its training neighborhoods.
def refine(data, mask, error, initial, stars, detections, fwhm, *, deblend=True, report=None,
           datamin=None, datamax=None, settings=DEFAULTS, elongation=None):
    # Search close to training stars and jointly remove their detected neighbors.
    radius = 4 * fwhm + 2
    near = cKDTree(stars).query(detections)[0] < radius
    peak_sigma = settings.isolation.neighbor_peak_sigma
    fit_options = {'options': settings.psf, 'isolation': settings.isolation}
    near &= significant_peaks(detections, data, mask, error, threshold=peak_sigma)
    known = merge_positions(stars, detections[near], .6 * fwhm)
    first_fit = fit(data, mask, error, initial, known, fwhm, **fit_options)
    residual = subtract(data, initial, first_fit, fwhm)
    if report is not None:
        report('PSF refinement: searching the first residual for additional sources.')
    extra, _ = detect(residual, ~mask, fwhm, deblend=deblend, report=report,
                      threshold=settings.detection.threshold_sigma, min_area=settings.detection.min_area)
    extras = positions(extra)
    neighbors_detected = significant_peaks(extras, residual, mask, error, threshold=peak_sigma)
    all_positions = merge_positions(known, extras[neighbors_detected], .6 * fwhm)

    # Keep the original stars and admit bright, isolated additions within the same shape interval.
    if elongation is None:
        elongation = ElongationSelection()
    bright = significant_peaks(extras, residual, mask, error, threshold=15)
    bright &= ((extra['width'] >= .65 * fwhm) & (extra['width'] <= 1.6 * fwhm)
               & elongation.accepts(np.asarray(extra['elongation'])))
    candidate_ids = np.flatnonzero(bright)
    other = extras[candidate_ids]
    far_from_training = cKDTree(stars).query(other)[0] >= radius
    isolated = nearest_neighbor_distance(extras)[candidate_ids] > settings.isolation.training_fwhm * fwhm
    candidates = np.vstack((stars, other[far_from_training & isolated]))
    distance, _ = cKDTree(stars).query(all_positions)
    clean_fit = fit(data, mask, error, initial, all_positions[distance < radius], fwhm, **fit_options)
    clean_usable = clean_fit[usable(clean_fit)]
    fitted_positions = np.column_stack((clean_usable['x_fit'], clean_usable['y_fit']))
    close_to_training, _ = cKDTree(stars).query(fitted_positions)
    neighbors = clean_usable[close_to_training > .6 * fwhm]
    cleaned = subtract(data, initial, neighbors, fwhm)
    if report is not None:
        report(f'PSF refinement: {len(extra)} residual detections; {len(neighbors)} fitted neighbors '
               f'removed; {len(candidates)} candidates for at most {settings.psf.refined_max_stars} PSF cutouts. '
               f'New stars require {quantity(elongation.minimum)} <= major/minor < {quantity(elongation.maximum)}.')
    return (*build(cleaned, mask, candidates, fwhm, settings.psf.refined_max_stars,
                   datamin=datamin, datamax=datamax, options=settings.psf), residual, cleaned)


# Summarize actual PSF training intensities for each pass in sky-subtracted input units.
def report_training(report, stage, data, mask, model, stars, fwhm):
    radius = int(np.ceil(.5 * fwhm))
    peaks = []
    for x, y in np.rint(stars).astype(int):
        window = np.s_[y-radius:y+radius+1, x-radius:x+radius+1]
        cutout = data[window][~mask[window]]
        if cutout.size:
            peaks.append(float(np.max(cutout)))
    intensity = f'; stellar peaks {quantity(min(peaks))} to {quantity(max(peaks))} input units above the sky' if peaks else ''
    report(f'PSF {stage}: {len(stars)} stars used; sampling {model.oversampling[1]}x{model.oversampling[0]}'
           f'{intensity}.')
