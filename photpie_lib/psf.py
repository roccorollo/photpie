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
from photutils.psf import EPSFBuilder, EPSFStar, EPSFStars, ImagePSF, PSFPhotometry, SourceGrouper, extract_stars
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .reporting import quantity
from . import PhotometryError
from .aperture import _sky
from .config import DEFAULTS, datamax_percentage
from .fwhm import ElongationSelection
from .sources import detect, merge_positions, nearest_neighbor_distance, positions, significant_peaks

# Measure residual sky outside the stamp using radii in FWHM units.
TRAINING_SKY_ANNULUS = (5, 7)


# Convert a radius to the size of an odd square fit or model footprint.
def _box(radius):
    return 2 * int(np.ceil(radius)) + 1


# Resolve the integer half-width of the square ePSF training stamp.
def stamp_radius(fwhm, options):
    return int(np.ceil(options.stamp_fwhm * fwhm + options.stamp_padding_px))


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


# Fill the training list in rank order after measuring and subtracting the residual sky.
def _training_stamps(data, mask, candidates, fwhm, radius, limit, sky_mask, report):
    inner, outer = TRAINING_SKY_ANNULUS
    annulus = (inner * fwhm, outer * fwhm)
    image = NDData(data, mask=mask)
    selected = []
    missing_sky = nonpositive = 0
    offset = 0
    # Extract only as many candidates as needed to fill the remaining slots.
    while offset < len(candidates) and len(selected) < limit:
        batch = candidates[offset:offset + limit - len(selected)]
        offset += len(batch)
        stamps = extract_stars(image, Table(batch, names=('x', 'y')), size=_box(radius))
        for star in stamps.all_stars:
            seed = batch[star.id_label - 1]
            sky, _, _ = _sky(data, mask, seed, annulus, sky_mask)
            if not np.isfinite(sky):
                missing_sky += 1
                continue
            corrected = star.data - sky
            if corrected[~star.mask].sum(dtype=float) <= 0:
                nonpositive += 1
                continue
            # Photutils interpolates masked pixels for its initial flux estimate.
            stamp = EPSFStar(corrected, weights=star.weights, cutout_center=star.cutout_center,
                             origin=star.origin)
            if not np.isfinite(stamp.flux) or stamp.flux <= 0:
                nonpositive += 1
                continue
            selected.append((seed, stamp))
    if report is not None:
        report(f'PSF training sky ({inner}–{outer} FWHM): {len(selected)} cutouts retained, '
               f'{nonpositive} rejected for non-positive or invalid starting flux, '
               f'{missing_sky} rejected for insufficient sky pixels.')
    return selected


# Build and return an empirical model and the positions and fluxes accepted by the fitter.
def build(data, mask, candidates, fwhm, limit, *, datamin=None, datamax=None, options=DEFAULTS.psf,
          scores=None, sky_mask=None, report=None):
    # Refuse cutouts at the edges or with invalid pixels at the center.
    radius = stamp_radius(fwhm, options)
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
    # Apply the integrated score after pixel checks. Preserve peak order for direct legacy callers.
    if scores is None:
        rank = np.argsort(data[xy[:, 1], xy[:, 0]])[::-1]
    else:
        rank = np.argsort(-np.asarray(scores)[inside][usable], kind='stable')
    if min(len(rank), limit) < 3:
        raise PhotometryError('Fewer than three candidate stars can supply a PSF cutout')
    selected = _training_stamps(data, mask, candidates[rank], fwhm, radius, limit, sky_mask, report)
    if len(selected) < 3:
        raise PhotometryError('Fewer than three PSF cutouts have measurable sky and positive starting flux')
    # Match the tested builder order after the stellar sample has been fixed.
    if scores is not None:
        x, y = np.rint([seed for seed, _ in selected]).astype(int).T
        selected = [selected[i] for i in np.argsort(data[y, x])[::-1]]
    seeds = np.asarray([seed for seed, _ in selected])
    for label, (_, star) in enumerate(selected, start=1):
        star.id_label = label
    stars = EPSFStars([star for _, star in selected])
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


# Resolve a full width to an odd cutout. Keep the historical automatic box for other roles.
def _centroid_radius(fwhm, cbox_px, cbox_fwhm):
    if cbox_fwhm is not None:
        return max(1, int(np.ceil((cbox_fwhm * fwhm - 1) / 2)))
    if cbox_px == 'auto':
        return max(2, int(np.ceil(fwhm)))
    return cbox_px // 2


# Use the excess above each marginal mean to avoid cancellation by negative sky residuals.
def _target_com(cutout, mask):
    valid = ~mask & np.isfinite(cutout)
    if not valid.any():
        raise ValueError('Empty target window')
    values = np.where(valid, cutout, 0.).astype(float, copy=False)
    coordinates = []
    # Average only populated rows or columns and preserve their original pixel indices.
    for axis in (0, 1):
        count = valid.sum(axis=axis)
        index = np.flatnonzero(count)
        profile = values.sum(axis=axis)[index] / count[index]
        # Unequal valid counts can produce roundoff-scale peaks on a uniform sky.
        tolerance = 2 * max(cutout.shape) * np.finfo(float).eps * np.max(np.abs(profile))
        if np.ptp(profile) <= tolerance:
            raise ValueError('Flat target profile')
        weights = np.maximum(profile - profile.mean(), 0.)
        coordinates.append(np.average(index, weights=weights))
    return np.array(coordinates)


# Measure one masked centroid and convert the cutout coordinates to image pixels.
def _centroid(data, mask, position, radius, centroid):
    if not np.isfinite(position).all():
        return None
    x, y = np.rint(position).astype(int)
    ny, nx = data.shape
    if not (0 <= x < nx and 0 <= y < ny):
        return None

    # Clip at the detector edges and require enough usable pixels for a fit.
    x0, y0 = max(0, x - radius), max(0, y - radius)
    region = np.s_[y0:min(ny, y + radius + 1), x0:min(nx, x + radius + 1)]
    if np.count_nonzero(~mask[region]) < 7:
        return None
    try:
        candidate = centroid(data[region], mask=mask[region]) + [x0, y0]
    except (ValueError, np.linalg.LinAlgError):
        return None
    if np.isfinite(candidate).all() and (candidate >= 0).all() and (candidate <= [nx-1, ny-1]).all():
        return candidate
    return None


# Preserve the single-step estimator for the archived comparison experiments.
def centers(data, mask, selected, fwhm, mode, *, cbox_px='auto', cbox_fwhm=None):
    if mode in ('fixed', 'psf'):
        return selected
    radius = _centroid_radius(fwhm, cbox_px, cbox_fwhm)
    centroid = centroid_com if mode == 'com' else centroid_2dg
    measured = selected.copy()
    for index, position in enumerate(selected):
        candidate = _centroid(data, mask, position, radius, centroid)
        if candidate is not None and np.linalg.norm(candidate - position) <= max(1., .45 * fwhm):
            measured[index] = candidate
    return measured


# Resolve a role-specific box. Listed sources always use the default 1.5 FWHM width.
def target_center(data, mask, seed, fwhm, options, role='target'):
    mode = getattr(options, role, 'com')
    if mode in ('fixed', 'psf'):
        return seed, 0, mode
    pixels = getattr(options, f'{role}_cbox_px', None)
    width = getattr(options, f'{role}_cbox_fwhm', 1.5)
    radius = _centroid_radius(fwhm, pixels, width if pixels is None else None)

    # Reject off-window extrapolations and distinguish exhausted iterations from invalid data.
    centroid = _target_com if mode == 'com' else centroid_2dg
    position = seed
    windows = {}
    estimates = []
    for step in range(1, options.max_iters + 1):
        origin = np.rint(position)
        candidate = _centroid(data, mask, position, radius, centroid)
        if candidate is None or np.any(np.abs(candidate - origin) > radius + .5):
            return seed, step, 'invalid'
        # A repeated integer window recovers the same centroid. Average a compact
        # cycle across a pixel boundary only if every estimate agrees within half a pixel.
        windows[tuple(origin)] = len(estimates)
        estimates.append(candidate)
        next_window = tuple(np.rint(candidate))
        if next_window in windows:
            cycle = estimates[windows[next_window]:]
            if np.all(np.ptp(cycle, axis=0) <= .5):
                return np.mean(cycle, axis=0), step, 'converged'
            return seed, step, 'unconverged'
        position = candidate
    return seed, step, 'unconverged'


# Fit one common residual sky and all stellar components on the union of the fit windows.
def _local_group(data, mask, error, model, seeds, radius, limit, background, fixed=None):
    # Keep each independent pixel once, including at the edges of overlapping boxes.
    ny, nx = data.shape
    windows = []
    for x, y in np.rint(seeds).astype(int):
        yy, xx = np.mgrid[max(0, y-radius):min(ny, y+radius+1), max(0, x-radius):min(nx, x+radius+1)]
        windows.append((yy*nx + xx).ravel())
    y, x = np.divmod(np.unique(np.concatenate(windows)), nx)
    good = ~mask[y, x] & np.isfinite(data[y, x]) & np.isfinite(error[y, x]) & (error[y, x] > 0)
    x, y = x[good], y[good]
    sigma = error[y, x]
    obs = data[y, x] / sigma

    # Center slope coordinates on the group to avoid conditioning on detector coordinates.
    sky = [] if background == 'map' else [np.ones(len(x))]
    if background == 'plane':
        sky.extend([x - seeds[:, 0].mean(), y - seeds[:, 1].mean()])
    n = len(seeds)
    # Include only movable coordinates in the Jacobian and its covariance.
    movable = np.ones(n, bool) if fixed is None else ~fixed
    offset = 2 * int(movable.sum()) if limit else 0
    if len(x) < len(sky) + n + offset:
        raise np.linalg.LinAlgError('Insufficient pixels')

    # Use the same unit-flux model for each star, preserving any fixed shape parameters.
    def design(positions):
        stars = [model.evaluate(x, y, 1., u, v, *model.parameters[3:]) for u, v in positions]
        return np.column_stack(stars + sky) / sigma[:, None]

    # Solve the linear coefficients exactly for fixed centers and initialize the free fit.
    jac = design(seeds)
    coeff = np.linalg.lstsq(jac, obs, rcond=None)[0]
    positions = seeds
    flags = np.zeros(n, dtype=int)
    if offset:
        # Keep forced companions in every evaluation of the same blended model.
        def unpack(params):
            points = seeds.copy()
            points[movable] = params[:offset].reshape(-1, 2)
            return points

        # Fit positions and linear terms together, constraining only the positions.
        def residual(params):
            return design(unpack(params)) @ params[offset:] - obs

        start = np.r_[seeds[movable].ravel(), coeff]
        bounds = np.r_[np.full(offset, limit), np.full(len(coeff), np.inf)]
        fit = least_squares(residual, start, bounds=(start-bounds, start+bounds), x_scale='jac')
        positions = unpack(fit.x)
        coeff = fit.x[offset:]
        jac = fit.jac
        flags[movable] = 32 * np.any(fit.active_mask[:offset].reshape(-1, 2), axis=1)
        if not fit.success:
            flags |= 8

    # The input sigma is absolute. Include sky, neighbor and position covariance without rescaling.
    if np.linalg.matrix_rank(jac) < jac.shape[1]:
        raise np.linalg.LinAlgError('Degenerate PSF and sky fit')
    inverse = np.linalg.pinv(jac)
    errors = np.linalg.norm(inverse[offset:offset+n], axis=1)
    flags[coeff[:n] <= 0] |= 4
    flags[(positions < 0).any(axis=1) | (positions > [nx-1, ny-1]).any(axis=1)] |= 2
    return zip(positions, coeff[:n], errors, flags)


# Fit requested positions together with nearby detections using one shared sky model.
def fit(data, mask, error, model, selected, fwhm, neighbors=None, *,
        options=DEFAULTS.psf, isolation=DEFAULTS.isolation, fixed_center=False, background='map'):
    if background not in ('map', 'constant', 'plane'):
        raise PhotometryError(f'Unsupported PSF background: {background}')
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
    # Map per-source constraints through coverage filtering and grouping. Neighbors
    # follow the group unless all requested positions in it are fixed.
    requested = ids < len(selected)
    fixed = np.zeros(len(ids), bool)
    fixed[requested] = np.broadcast_to(fixed_center, (len(selected),))[ids[requested]]
    free_groups = np.unique(identifiers[requested & ~fixed])
    fixed_groups = np.unique(identifiers[requested & fixed])
    fixed[~requested] = ~np.isin(identifiers[~requested], free_groups)
    # Solve forced and mixed groups jointly even on a map, with no added sky term.
    local = active if background != 'map' else active & np.isin(identifiers, fixed_groups)
    if local.any():
        for group in np.unique(identifiers[local]):
            rows = np.flatnonzero(identifiers == group)
            try:
                fits = _local_group(data, mask, error, model, seeds[rows], radius,
                                    max(1., .45 * fwhm), background, fixed[rows])
            except np.linalg.LinAlgError:
                fits = [
                    (point, np.nan, np.nan, 8) for point in seeds[rows]]
            for index, (point, flux, uncertainty, flag) in zip(ids[rows], fits):
                if index < len(selected):
                    result.add_row((index + 1, *point, flux, uncertainty, flag))
    # Keep the Photutils map workflow for groups with all positions free.
    subset = active & ~local
    if subset.any():
        # Photutils 2.0.2 joins on contiguous IDs. Restore the caller's IDs after fitting.
        original_ids = ids[subset] + 1
        init = Table([np.arange(1, len(original_ids) + 1), seeds[subset, 0], seeds[subset, 1],
                      identifiers[subset]], names=('id', 'x_init', 'y_init', 'group_id'))
        # Estimate the starting flux in a circular aperture before fitting the model to the pixels.
        photometry = PSFPhotometry(model, fit_size, xy_bounds=max(1., .45 * fwhm),
                                   aperture_radius=options.flux_aperture_fwhm * fwhm)
        batch = photometry(data, mask=mask, error=error, init_params=init)[result.colnames]
        batch['id'] = original_ids[np.asarray(batch['id'], dtype=int) - 1]
        result = vstack([result, batch[np.asarray(batch['id']) <= len(selected)]], metadata_conflicts='silent')
    result.sort('id')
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
           datamin=None, datamax=None, settings=DEFAULTS, elongation=None, pool=None, sky_mask=None):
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
    # Match residual additions to independently screened original-image candidates.
    scores = None
    if pool is not None:
        distance, index = cKDTree(positions(pool)).query(candidates)
        # The builder accepts initial centroid shifts up to 0.55 FWHM. Give those stars priority.
        if np.any(distance[:len(stars)] > .55*fwhm):
            raise PhotometryError('An initial PSF star lost its original segment association')
        eligible = np.flatnonzero(distance < .5*fwhm)
        eligible = np.r_[np.arange(len(stars)), eligible[eligible >= len(stars)]]
        _, first = np.unique(index[eligible], return_index=True)
        keep = eligible[np.sort(first)]
        candidates = candidates[keep]
        scores = pool['score'][index[keep]]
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
               + (f'New stars require {quantity(elongation.minimum)} <= major/minor < {quantity(elongation.maximum)}.'
                  if np.isfinite(elongation.maximum) else 'New stars require stellar locus membership.'))
    return (*build(cleaned, mask, candidates, fwhm, settings.psf.refined_max_stars,
                   datamin=datamin, datamax=datamax, options=settings.psf, scores=scores,
                   sky_mask=sky_mask, report=report), residual, cleaned)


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
