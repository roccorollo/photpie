"""Run image analysis, PSF refinement, calibration, and target photometry."""
from __future__ import annotations

# Keep sequencing separate from the scientific measurement modules.
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from photutils.psf import ImagePSF

from . import PhotometryError, __version__
from .config import DEFAULTS, DEFAULT_RON, datamax_percentage
from .reporting import SUMMARY_ERRORS, display_table, quantity
from . import aperture, aperture_correction, calibration, catalog, fits_io, fwhm as seeing, psf, selection, sources, upper_limits


# Resolve the read-noise override, header measurement, and fallback in that order.
def _read_noise(frame, override):
    if override is not None:
        return override, 'override'
    if frame.ron is not None:
        return frame.ron, 'header'
    return DEFAULT_RON, 'default'


# Estimate pixel variance from measured sky, detector read noise, and source counts.
def _variance(frame, data, noise, effective_gain, ron):
    if frame.variance is not None:
        return frame.variance, 'fits_variance'
    if effective_gain is None:
        return np.full(data.shape, noise**2), 'empirical_sky_only'

    # The measured sky already includes read noise. Use RON as a floor in the input units.
    sky_variance = noise**2
    basis = 'empirical_sky_and_source_poisson'
    if ron is not None and (ron / effective_gain)**2 > sky_variance:
        sky_variance = (ron / effective_gain)**2
        basis = 'read_noise_floor_and_source_poisson'
    return sky_variance + np.maximum(data, 0) / effective_gain, basis


# Apply the same radial guard to centroid and PSF positions, always relative to the input.
def _centered_fit(data, mask, error, model, xy, detections, fwhm, name, settings, report):
    options = settings.centering
    limit = options.max_distance_fwhm * fwhm
    positions = np.array(xy, dtype=float)
    free = np.zeros(len(xy), dtype=bool)
    records = []

    # Store rejected coordinates separately so an input-position fit remains auditable.
    def reject(i, candidate, reason='distance_limit'):
        records[i].update(center_status=reason, rejected_xy=candidate.tolist())
        positions[i] = xy[i]
        free[i] = False

    # Start each listed source independently, including any without a usable centroid.
    for i, seed in enumerate(xy):
        center, steps, status = psf.target_center(data, mask, seed, fwhm, options, name)
        records.append(dict(pixel_origin=0, input_xy=seed.tolist(), centroid_xy=center.tolist(),
                            center_status=status, center_steps=steps))
        positions[i] = center
        free[i] = status == 'psf' or (status == 'converged' and options.refine_psf)
        if np.linalg.norm(center - seed) > limit:
            reject(i, center)

    # Reuse the one-pixel input duplicate tolerance. Recheck after each fallback,
    # since a restored input position can coincide with another moved source.
    def restore_collisions(points):
        if len(points) < 2:
            return False
        moved = np.any(points != xy, axis=1)
        close = moved & (sources.nearest_neighbor_distance(points) <= 1.)
        for i in np.flatnonzero(close):
            reject(i, points[i], 'collision')
        return close.any()

    # Each retry fixes at least one additional source. Jointly fit its flux
    # alongside any neighbors still free to move, without reusing rejected fluxes.
    while True:
        if restore_collisions(positions):
            continue
        fitted = psf.fit(data, mask, error, model, positions, fwhm, detections,
                         options=settings.psf, isolation=settings.isolation, fixed_center=~free,
                         background=getattr(settings.psf, f'background_{name}'))
        proposed = positions.copy()
        retry = False
        for row in fitted[psf.usable(fitted)]:
            i = int(row['id']) - 1
            if not free[i]:
                continue
            point = np.array([row['x_fit'], row['y_fit']])
            if np.linalg.norm(point - xy[i]) > limit:
                reject(i, point)
                retry = True
            else:
                proposed[i] = point
        if not retry and not restore_collisions(proposed):
            positions = proposed
            break

    # Report the final displacement and distinguish a rejected candidate from an accepted BigShift.
    for i, record in enumerate(records):
        label = f'list source {i+1}' if name == 'subtract_list' else name
        delta = positions[i] - xy[i]
        big = bool(np.any(np.abs(delta) > options.maxshift_px))
        record.update(psf_free=bool(free[i]), shift_xy=delta.tolist(), big_shift=big)
        if record['center_status'] == 'collision':
            report(f'WARNING: {label} coincides with another listed source. Using the fixed input position.')
        elif 'rejected_xy' in record:
            distance = np.linalg.norm(record['rejected_xy'] - xy[i]) / fwhm
            report(f'WARNING: {label} displacement {distance:.3g} FWHM exceeds max_distance_fwhm='
                   f'{options.max_distance_fwhm:g}. Fitting at the fixed input position.')
        elif record['center_status'] in ('invalid', 'unconverged'):
            report(f"WARNING: {label} centroid {record['center_status']} after {record['center_steps']} steps. "
                   "Using input position.")
        elif big:
            report(f"WARNING: BigShift {label} (zero-based px) ({xy[i,0]:.2f}, {xy[i,1]:.2f})"
                   f" -> ({positions[i,0]:.2f}, {positions[i,1]:.2f}), dx={delta[0]:+.3g}, dy={delta[1]:+.3g}.")
    return positions, fitted, records


# Use the same accepted or forced position for aperture and PSF photometry.
def _measure_source(data, frame, variance, error, model, xy, detections, fwhm,
                    radii, annulus, sky_mask, zeropoint, corrections, psf_zp, aperture_zp, name, settings,
                    report=print):
    measured, fitted, records = _centered_fit(data, frame.mask, error, model, xy, detections,
                                               fwhm, name, settings, report)
    good = fitted[psf.usable(fitted)]
    table = aperture.measure(data, frame.mask, variance, measured, radii, annulus, sky_mask=sky_mask)
    table.meta.update(records[0])

    # Keep the original fit flags separate from the centering status.
    table.rename_column('source', 'source_index')
    table['method'] = np.full(len(table), 'aperture')
    table['fit_flags'] = np.zeros(len(table), dtype=int)
    flux, flux_error = (np.nan, np.nan) if not len(good) else (good['flux_fit'][0], good['flux_err'][0])
    flags = 128 if not len(fitted) else fitted['flags'][0]
    table.add_row({'source_index': 0, 'x': measured[0, 0], 'y': measured[0, 1],
                   'radius_px': np.nan, 'area_px2': np.nan, 'sky': np.nan, 'aperture_sum': np.nan,
                   'flux': flux, 'flux_err': flux_error, 'method': 'psf', 'fit_flags': flags})
    table['object'] = np.full(len(table), name)
    table.meta['flux_units'] = 'rate' if frame.is_rate else 'counts'

    # Report finite-aperture and stellar-corrected magnitudes alongside the PSF result.
    mag, err = aperture.magnitudes(table['flux'], table['flux_err'], zeropoint, frame.divisor)
    table['mag_input'] = mag
    table['mag_err'] = err
    table['aperture_correction'] = corrections['correction']
    table['apcor_scatter'] = corrections['scatter']
    table['mag_apcor'] = mag + table['aperture_correction']
    table['mag_calibrated'] = np.full(len(table), np.nan)
    table['mag_calibrated_aperture'] = np.full(len(table), np.nan)
    if aperture_zp is not None:
        table['mag_calibrated'][:-1] = table['mag_apcor'][:-1] + aperture_zp - zeropoint
        table['mag_calibrated_aperture'][:-1] = mag[:-1] + aperture_zp - zeropoint
    if psf_zp is not None:
        table['mag_calibrated'][-1] = mag[-1] + psf_zp - zeropoint
    # Sort after applying the corrections in their measurement order. NaN puts the PSF row last.
    order = np.argsort(table['radius_px'], kind='stable')
    return table[order], fitted


# Keep the closest eligible catalog entry when multiple rows want the same detection.
def _unique_matches(index, separation, acceptable):
    options = np.flatnonzero(acceptable)
    options = options[np.argsort(separation[options], kind='stable')]
    _, first = np.unique(index[options], return_index=True)
    return options[first]


# Measure the figure's 1- and 2-FWHM apertures when omitted from the requested science radii.
def _diagnostic_source(role, coordinates, table, data, frame, variance, fwhm, annulus, sky_mask, aperture_zp):
    psf_row = table[-1]
    radii = (fwhm, 2 * fwhm)
    pairs = {}
    # Reuse any aperture values already reported for this position.
    for radius in radii:
        available = table[np.isclose(table['radius_px'], radius, rtol=1e-10, atol=1e-10)]
        if len(available):
            pairs[radius] = available[0]['mag_calibrated_aperture'], available[0]['mag_err']
    # Measure any remaining radii together so both apertures share the same sky estimate.
    missing = [radius for radius in radii if radius not in pairs]
    if missing and aperture_zp is not None:
        position = [(psf_row['x'], psf_row['y'])]
        measured = aperture.measure(data, frame.mask, variance, position, missing, annulus, sky_mask=sky_mask)
        magnitudes, errors = aperture.magnitudes(measured['flux'], measured['flux_err'], aperture_zp, frame.divisor)
        pairs.update(zip(missing, zip(magnitudes, errors)))
    return role, coordinates, tuple(pairs.get(radius, (np.nan, np.nan)) for radius in radii), (
        psf_row['mag_calibrated'], psf_row['mag_err'])


# Match standards to detections once, then measure those selected positions on the original image.
def _calibrate(frame, data, variance, error, model, catalog, detections, fwhm, starting_zp,
               radius, annulus, sky_mask, correction, report, settings, *, psf_correction=np.nan):
    cuts = settings.calibration
    sky = SkyCoord([row[0] for row in catalog])
    xy = frame.pixels(sky)
    catalog_mag = np.asarray([row[1] for row in catalog])
    catalog_err = np.asarray([row[2] for row in catalog])
    det_xy = sources.positions(detections)
    detected_sky = frame.wcs.pixel_to_world(det_xy[:, 0], det_xy[:, 1])
    index, separation, _ = sky.match_to_catalog_sky(detected_sky)
    in_field = ((xy[:, 0] >= 0) & (xy[:, 0] < data.shape[1])
                & (xy[:, 1] >= 0) & (xy[:, 1] < data.shape[0]))
    separation_arcsec = separation.arcsec
    acceptable = (in_field & (detections['elongation'][index] < cuts.max_elongation)
                  & (detections['width'][index] > cuts.min_width_px))
    if cuts.min_mag is not None:
        acceptable &= catalog_mag >= cuts.min_mag
    if cuts.max_mag is not None:
        acceptable &= catalog_mag <= cuts.max_mag
    if cuts.max_catalog_error is not None:
        acceptable &= catalog_err <= cuts.max_catalog_error
    # Use isolated significant detections to estimate the radius before selecting standards.
    significant = sources.significant_peaks(det_xy, data, frame.mask, error,
                                            threshold=settings.isolation.neighbor_peak_sigma)
    neighbor_distance = sources.nearest_neighbor_distance(det_xy, significant)
    psf_separation = cuts.psf_isolation_fwhm * fwhm
    reliable = acceptable & significant[index] & (neighbor_distance[index] > psf_separation)
    provisional = _unique_matches(index, separation_arcsec, reliable)
    match_arcsec, match_mode, reference_pairs = calibration.match_radius(
        separation_arcsec[provisional], fwhm * frame.scale, fixed=cuts.match_arcsec)
    nearby = (separation_arcsec <= match_arcsec) & in_field
    matched = _unique_matches(index, separation_arcsec, acceptable & nearby)

    # Use the same neighbor distances for both methods with their own isolation cuts.
    nearest = neighbor_distance[index[matched]]
    aperture_separation = (2 * radius if cuts.aperture_isolation_fwhm is None
                           else cuts.aperture_isolation_fwhm * fwhm)
    psf_isolated = matched[nearest > psf_separation]
    aperture_isolated = matched[nearest > aperture_separation]
    eligible = np.zeros(len(catalog), dtype=bool)
    eligible[psf_isolated] = True
    # Fit standard positions freely from the matched detections.
    psf_xy = det_xy[index[psf_isolated]]
    fit = psf.fit(data, frame.mask, error, model, psf_xy, fwhm, det_xy, options=settings.psf,
                  isolation=settings.isolation, background=settings.psf.background_standards)
    flux = np.full(len(catalog), np.nan)
    flux_error = flux.copy()
    flags = np.full(len(catalog), 128)
    rows = psf_isolated[np.asarray(fit['id'], dtype=int) - 1]
    flags[rows] = fit['flags']
    good = psf.usable(fit)
    flux[rows[good]], flux_error[rows[good]] = fit['flux_fit'][good], fit['flux_err'][good]
    mag, err = aperture.magnitudes(flux, flux_error, starting_zp, frame.divisor)

    # Use the raw PSF-fit magnitudes on their own system.
    table = Table([np.arange(1, len(catalog) + 1), sky.icrs.ra.deg, sky.icrs.dec.deg, xy[:, 0], xy[:, 1],
                   catalog_mag, catalog_err, separation.arcsec, flux, flux_error, flags, mag,
                   mag, err, eligible],
                  names=('id', 'ra_deg', 'dec_deg', 'x', 'y', 'mag_catalog', 'mag_catalog_err',
                         'match_arcsec', 'flux', 'flux_err', 'fit_flags', 'mag_psf', 'mag_input',
                         'mag_input_err', 'eligible'))
    # Use detection positions for the independent aperture calibration.
    aperture_xy = det_xy[index[aperture_isolated]]
    measured = aperture.measure(data, frame.mask, variance, aperture_xy, [radius],
                               annulus, sky_mask=sky_mask)
    aperture_flux, aperture_flux_err = np.full(len(catalog), np.nan), np.full(len(catalog), np.nan)
    aperture_flux[aperture_isolated], aperture_flux_err[aperture_isolated] = measured['flux'], measured['flux_err']
    aperture_mag, aperture_err = aperture.magnitudes(aperture_flux, aperture_flux_err, starting_zp, frame.divisor)
    table['aperture_flux'] = aperture_flux
    table['aperture_flux_err'] = aperture_flux_err
    table['aperture_mag_input'] = aperture_mag + correction
    table['aperture_mag_input_err'] = aperture_err
    table['aperture_eligible'] = np.isin(np.arange(len(table)), aperture_isolated)
    table['nearest_neighbor_px'] = np.full(len(table), np.nan)
    table['nearest_neighbor_px'][matched] = nearest
    table.meta.update({'aperture_radius_px': radius, 'aperture_reference_px': aperture_correction.REFERENCE_RADIUS * fwhm,
                       'aperture_correction_mag': float(correction),
                       'psf_normalization_px': model.meta['normalization_radius_px'],
                       'psf_correction_mag': float(psf_correction)})
    derived, uncertainty, aperture_zp = calibration.fit_methods(table, starting_zp, clip_sigma=cuts.clip_sigma)
    table.meta.update({'starting_zp': starting_zp, 'in_image': int(in_field.sum()),
                       'match_radius_arcsec': match_arcsec, 'match_radius_mode': match_mode,
                       'match_reference_pairs': reference_pairs, 'matched_within_radius': int(nearby.sum()),
                       'clip_sigma': cuts.clip_sigma,
                       'unique_eligible': len(psf_isolated), 'unique_after_shape_cuts': len(matched),
                       'psf_isolation_px': psf_separation, 'aperture_isolation_px': aperture_separation,
                       'usable_psf_fits': int(good.sum())})
    if match_arcsec == 1:
        table.meta['matched_within_1_arcsec'] = int(nearby.sum())
    report(f'Standards match radius: {quantity(match_arcsec)} arcsec ({match_mode}; '
           f'{reference_pairs} preliminary pairs used to assess positional scatter).')
    report(f'Standards: {len(table)} catalog entries, {in_field.sum()} in the image, '
           f'{nearby.sum()} matched within {quantity(match_arcsec)} arcsec, {len(matched)} unique after selection '
           f'(major/minor < {quantity(cuts.max_elongation)}, width > {quantity(cuts.min_width_px)} px). '
           f'Isolation: {len(psf_isolated)} for PSF '
           f'(neighbor farther than {quantity(psf_separation)} px), {len(aperture_isolated)} for aperture '
           f'(farther than {quantity(aperture_separation)} px). {good.sum()} usable PSF fits, '
           f'{table["used"].sum()} used in the zeropoint fit.')
    return table, derived, uncertainty, aperture_zp


# Confirm target is on the usable image and keep explicit subtraction roles separate.
def _subtraction_positions(frame, args):
    parsed = [fits_io.sky_pair(*pair) for pair in args.source]
    xy = frame.pixels(SkyCoord(parsed))
    target = xy[-1:]
    ny, nx = frame.data.shape
    x, y = target[0]
    if not (0 <= x < nx and 0 <= y < ny):
        raise PhotometryError('The science target falls outside the science image')
    contaminant = xy[:1] if len(xy) == 2 else np.empty((0, 2))
    removal = (frame.pixels(SkyCoord([row[0] for row in fits_io.read_sky_list(args.subtract_list, 2)]))
               if args.subtract_list else np.empty((0, 2)))
    if len(removal):
        # Drop duplicate coordinates while preserving the ordered removal list.
        distinct = []
        for point in removal:
            if all(np.linalg.norm(point - previous) > 1.0 for previous in distinct):
                distinct.append(point)
        removal = np.asarray(distinct, dtype=float).reshape(-1, 2)
        if np.any(np.linalg.norm(removal - target, axis=1) <= 1.0):
            raise PhotometryError('The subtraction list contains the science target')
        if len(contaminant) and np.any(np.linalg.norm(removal - contaminant, axis=1) <= 1.0):
            raise PhotometryError('The contaminant is already present in the subtraction list')
    if len(contaminant) and np.linalg.norm(contaminant - target) <= 1.0:
        raise PhotometryError('The contaminant and target identify the same position')
    return target, contaminant, removal


# Hold the source measurements and PSF training products used by both workflows.
@dataclass
class ImageAnalysis:
    data: np.ndarray
    valid: np.ndarray
    sky: np.ndarray
    noise: float
    variance: np.ndarray
    error: np.ndarray
    noise_basis: str
    fwhm: float
    scatter: float
    seeing_positions: np.ndarray
    detections: Table
    labels: np.ndarray
    model: ImagePSF
    first_model: ImagePSF
    initial_psf_stars: int
    stars: np.ndarray
    psf_flux: np.ndarray
    psf_status: str
    residual: np.ndarray
    training: np.ndarray
    candidates: Table

    # Keep the existing count available for terminal and table summaries.
    @property
    def seeing_stars(self):
        return len(self.seeing_positions)


# Estimate seeing, detect stars, and build the PSF independently of target and standards.
def prepare_image(frame, args, report=print, *, datamin=None, datamax=None):
    settings = getattr(args, 'settings', DEFAULTS)
    elongation = settings.seeing.elongation
    datamin = settings.psf.datamin if datamin is None else datamin
    datamax_setting = settings.psf.datamax if datamax is None else datamax
    datamax = psf.training_datamax(datamax_setting, frame.saturation)
    if datamin is not None and datamax is not None and datamin >= datamax:
        raise PhotometryError('psf.datamin must be less than the effective PSF datamax')
    # Estimate seeing and science background with one shared analysis on the native grid.
    image_for_seeing = np.where(frame.mask, np.nan, frame.data)
    background = sources.source_image(image_for_seeing)
    data, valid, noise, sky = background
    # Let explicit detector parameters override the available count-image FITS metadata.
    gain = frame.gain if args.gain is None else args.gain
    ron, ron_source = _read_noise(frame, args.ron)
    if args.ron is not None and gain is None and frame.variance is None:
        raise PhotometryError('--ron requires an effective gain. Use --gain or supply count-image FITS gain metadata.')
    variance, noise_basis = _variance(frame, data, noise, gain, ron)
    if frame.variance is None and gain is not None:
        source = 'header' if args.gain is None else 'override'
        ron_label = f'; readout RMS {quantity(ron)} electrons ({ron_source})'
        report(f'Noise inputs: gain {quantity(gain)} electrons per input unit ({source}){ron_label}.')
        report('')
    error = np.sqrt(np.where(frame.mask, 1, variance))
    # Auto uses fitted stellar shapes even when a supplied FWHM fixes the geometry.
    candidates = None
    if args.fwhm is None or elongation == 'auto':
        candidates = selection.profiles(image_for_seeing, background, variance, frame.mask,
                                        settings.seeing, report, fixed=args.fwhm is not None)
    if args.fwhm is None:
        measured = candidates[candidates['selected']]
        seeing_positions = sources.positions(measured)
        fwhm, scatter = float(np.median(measured['width'])), float(np.std(measured['width']))
        width = f'{quantity(fwhm, scatter)} +/- {quantity(scatter, scatter)} px'
        if frame.scale_source != 'assumed':
            angular_error = scatter * frame.scale
            width += f'; {quantity(fwhm * frame.scale, angular_error)} +/- {quantity(angular_error, angular_error)} arcsec'
        report(f'FWHM: {width} (median and stellar scatter).')
    else:
        fwhm, scatter, seeing_positions = args.fwhm, np.nan, np.empty((0, 2))
        angular = '' if frame.scale_source == 'assumed' else f' ({quantity(fwhm * frame.scale)} arcsec)'
        report(f'FWHM: supplied {quantity(fwhm)} px{angular}.')
    report(f'Sky RMS: {quantity(noise)} input units; uncertainty model: {noise_basis.replace("_", " ")}.')
    report('')
    detections, labels = sources.detect(data, valid, fwhm, deblend=args.deblend, report=report,
                                        threshold=settings.detection.threshold_sigma,
                                        min_area=settings.detection.min_area)
    report(f'Initial source catalog: {len(detections)} detections.')
    if len(detections) < 3:
        raise PhotometryError('Fewer than three science detections')
    report('')
    detection_xy = sources.positions(detections)
    # Evaluate integrated S/N and nearby flux before selecting either training list.
    if candidates is None:
        candidates = selection.fixed_candidates(detections, labels, variance, fwhm, settings)
    pool = selection.screen(candidates, detections, data, frame.mask, error, fwhm, settings, report)
    seeds = sources.positions(pool)
    shape = seeing.ElongationSelection(maximum=np.inf if elongation == 'auto' else elongation)
    percent_cutoff = datamax_percentage(datamax_setting) is not None
    if datamax is not None:
        source = f'{datamax_setting} of saturation' if percent_cutoff else 'explicit'
        report(f'PSF training datamax: {quantity(datamax)} input units above the sky ({source}).')
    elif percent_cutoff:
        report('PSF training datamax: unavailable (no positive saturation level).')

    # Construct a second PSF on neighbor-cleaned data, with an explicit initial-model fallback.
    training_sky_mask = labels != 0
    model, stars, psf_flux = psf.build(data, frame.mask, seeds, fwhm, settings.psf.initial_max_stars,
                                      datamin=datamin, datamax=datamax, options=settings.psf, scores=pool['score'],
                                      sky_mask=training_sky_mask, report=report)
    # Keep the training scale for neighbor fits so normalization cannot change their selection.
    norm_radius = settings.psf.normalization_fwhm * fwhm
    first_model, scale = psf.normalize(model, norm_radius)
    report(f'PSF unit-flux radius: {quantity(norm_radius)} px ({quantity(settings.psf.normalization_fwhm)} x FWHM).')
    initial_psf_stars = len(stars)
    if initial_psf_stars < min(15, settings.psf.initial_max_stars):
        report(f'WARNING: only {initial_psf_stars} initial PSF stars. Check S/N, isolation and stamp limits.')

    psf.report_training(report, 'initial', data, frame.mask, model, stars, fwhm)
    psf_status = 'refined'
    try:
        refined, refined_stars, refined_flux, residual, training = psf.refine(
            data, frame.mask, error, model, stars, detection_xy, fwhm, deblend=args.deblend, report=report,
            datamin=datamin, datamax=datamax, settings=settings, elongation=shape, pool=pool,
            sky_mask=training_sky_mask)
        model, scale = psf.normalize(refined, norm_radius)
        stars, psf_flux = refined_stars, refined_flux
    except PhotometryError as problem:
        model = first_model
        residual = training = data
        psf_status = 'initial'
        warnings.warn(f'PSF refinement unavailable: {problem}. Using the initial PSF.', stacklevel=2)
    # Convert the adopted training fluxes to the same units as the normalized model.
    psf_flux = psf_flux * scale
    psf.report_training(report, f'adopted ({psf_status})', training, frame.mask, model, stars, fwhm)

    return ImageAnalysis(data, valid, sky, noise, variance, error, noise_basis, fwhm, scatter, seeing_positions,
                         detections, labels, model, first_model, initial_psf_stars, stars, psf_flux,
                         psf_status, residual, training, candidates)


# Export the positions and amplitudes of the adopted PSF training stars.
def psf_star_table(analysis):
    table = Table([*analysis.stars.T, analysis.psf_flux], names=('x', 'y', 'psf_flux'))
    table.meta.update({'pixel_origin': 0, 'fwhm_px': analysis.fwhm, 'psf_pass': analysis.psf_status})
    return table


# Publish one run after outputs have all been created successfully.
def run(args, *, report=print):
    settings = getattr(args, 'settings', DEFAULTS)
    make_diagnostic = getattr(args, 'plot', False)
    output = args.output.resolve()
    if output.exists():
        raise PhotometryError(f'Output already exists: {output}')
    if not output.parent.is_dir():
        raise PhotometryError(f'Output parent directory does not exist: {output.parent}')
    frame = fits_io.read_image(args.image, args.hdu, pixel_scale=args.pixel_scale,
                               flux_units=args.flux_units, saturation=args.saturation, exptime=args.exptime)
    target_xy, contaminant_xy, removal_xy = _subtraction_positions(frame, args)
    report(f'Image: {args.image.name}, {frame.data.shape[1]}x{frame.data.shape[0]} px, '
           f'{quantity(frame.scale)} arcsec/px, {frame.mask.sum()} masked pixels.')
    if frame.saturation is not None:
        report(f'Pixel screening: saturation cutoff {quantity(frame.saturation)} input units.')

    # Resolve the reference catalog before running the photometry stages.
    catalog_meta = {}
    if args.standards is None:
        report('')
        standard_rows, catalog_meta = catalog.download(frame, args.image, args.catalog_filter, report)
    else:
        standard_rows = fits_io.read_sky_list(args.standards, 4)

    # Reuse the same image preparation and PSF training as the standalone PSF command.
    report('')
    analysis = prepare_image(frame, args, report)
    data, valid, sky = analysis.data, analysis.valid, analysis.sky
    variance, error = analysis.variance, analysis.error
    fwhm, model = analysis.fwhm, analysis.model
    detections, labels = analysis.detections, analysis.labels
    detection_xy = sources.positions(detections)
    stars, training = analysis.stars, analysis.training

    # Measure the stellar growth curve and fit both zeropoints on the image before subtraction.
    report('')
    aperture_radius = settings.aperture.calibration_fwhm * fwhm
    depth_radius = settings.aperture.depth_fwhm * fwhm
    radii = [*(value / frame.scale for value in settings.aperture.radii_arcsec),
             *(value * fwhm for value in settings.aperture.radii_fwhm), *settings.aperture.radii_px]
    correction_radii = list(dict.fromkeys([*radii, aperture_radius, depth_radius]))
    # Sample the PSF normalization radius on the same growth curve without moving the sky annulus.
    norm_radius = model.meta['normalization_radius_px']
    if norm_radius not in correction_radii and norm_radius <= aperture_correction.GROWTH_RADII[-1] * fwhm:
        correction_radii.append(norm_radius)
    sky_mask = labels != 0
    all_corrections, annulus = aperture_correction.derive(
        training, frame.mask, variance, stars, correction_radii, fwhm, sky_mask=sky_mask,
        labels=labels, norm_radius=norm_radius, options=settings.aperture)
    corrections = all_corrections[[*(correction_radii.index(radius) for radius in radii), -1]]
    # Keep the fitted PSF flux scale intact. Only the comparison uses the 10-FWHM reference.
    by_radius = dict(zip(correction_radii, all_corrections['correction']))
    correction = by_radius[aperture_radius]
    depth_correction = by_radius[depth_radius]
    psf_correction = all_corrections.meta['growth_correction_mag']
    standards, zp, zp_error, aperture_zp = _calibrate(
        frame, data, variance, error, model, standard_rows, detections, fwhm, args.zeropoint,
        aperture_radius, annulus, sky_mask, correction, report, settings, psf_correction=psf_correction)
    # Carry the diagnostic through saved calibrations and the target summary.
    standards.meta.update(all_corrections.meta)
    standards.meta.update(catalog_meta)
    report(f'Aperture reference radius: {quantity(corrections["reference_px"][0])} px; '
           f'sky annulus {quantity(annulus[0])} to {quantity(annulus[1])} px.')
    if np.isfinite(corrections.meta['growth_flux_multiplier']):
        report(f'Growth curve: extrapolated from {quantity(corrections.meta["growth_outer_radius_px"])} px '
               f'with a flux multiplier of {quantity(corrections.meta["growth_flux_multiplier"])}.')
    else:
        report('Aperture growth curve unavailable.')
    if zp is None:
        report(f'Zeropoint: starting {quantity(args.zeropoint)}; fitted zeropoint unavailable.')
    else:
        report(f'Zeropoint: starting {quantity(args.zeropoint)}; fitted {quantity(zp, zp_error)} '
               f'+/- {quantity(zp_error, zp_error)} (offset {quantity(zp - args.zeropoint, zp_error)} mag).')
        report(f'Calibration residual RMS: {quantity(standards.meta["residual_rms_mag"])} mag; '
               f'reduced chi-squared: {quantity(standards.meta["reduced_chi2"])}.')

    # Fit the optional list and then the optional contaminant. Render only their own components.
    report('')
    working = data
    final_detections, final_labels = detections, labels
    after_list = None
    detection_options = dict(deblend=args.deblend, threshold=settings.detection.threshold_sigma,
                             min_area=settings.detection.min_area)
    if len(removal_xy):
        _, removed, removal_records = _centered_fit(
            working, frame.mask, error, model, removal_xy, detection_xy, fwhm, 'subtract_list', settings, report)
        count = int(psf.usable(removed).sum())
        if count:
            working = psf.subtract(working, model, removed, fwhm)
            final_detections, final_labels = sources.detect(working, valid, fwhm, **detection_options)
        after_list = working
        report(f'Subtraction list: {count} of {len(removal_xy)} sources subtracted.')
    contaminant_table = None
    diagnostic_sources = []
    if len(contaminant_xy):
        contaminant_table, fitted = _measure_source(
            working, frame, variance, error, model, contaminant_xy, sources.positions(final_detections), fwhm,
            radii, annulus, sky_mask, args.zeropoint, corrections, zp, aperture_zp, 'contaminant', settings, report=report)
        if make_diagnostic:
            diagnostic_sources.append(_diagnostic_source(
                'Contaminant', args.source[0], contaminant_table, working, frame, variance,
                fwhm, annulus, sky_mask, aperture_zp))
        if psf.usable(fitted).any():
            working = psf.subtract(working, model, fitted, fwhm)
            final_detections, final_labels = sources.detect(working, valid, fwhm, **detection_options)
            report('Contaminant: fitted and subtracted.')
        else:
            report(f'Contaminant: PSF subtraction unavailable (fit flags {contaminant_table["fit_flags"][-1]}).')

    # Force the final target measurement even when no object was detected at its position.
    target_sky_mask = final_labels != 0
    target, fitted = _measure_source(
        working, frame, variance, error, model, target_xy, sources.positions(final_detections), fwhm,
        radii, annulus, target_sky_mask, args.zeropoint, corrections, zp, aperture_zp, 'target', settings, report=report)
    if make_diagnostic:
        diagnostic_sources.insert(0, _diagnostic_source(
            'Target', args.source[-1], target, working, frame, variance, fwhm, annulus, target_sky_mask, aperture_zp))
    report(f'Target: {np.isfinite(target["flux"][:-1]).sum()} valid aperture measurements; '
           f'PSF fit flags {target["fit_flags"][-1]}.')

    # Reuse the initial source list for the field depth and the final image for local blank apertures.
    depth_measurements = aperture.measure(frame.data, frame.mask, variance, detection_xy,
                                         [depth_radius], annulus, sky_mask=sky_mask)
    depth_mag, depth_error = aperture.magnitudes(
        depth_measurements['flux'], depth_measurements['flux_err'], args.zeropoint, frame.divisor)
    limits = upper_limits.limits(
        working + sky, frame.mask, variance, final_labels, target_xy[0], depth_radius, annulus, fwhm,
        depth_mag, depth_error, args.zeropoint, frame.divisor, depth_correction)

    # Record the adopted noise and calibration conventions with each run.
    summary = Table(rows=[(fwhm, analysis.scatter, frame.scale, frame.divisor, analysis.noise, analysis.psf_status, len(stars),
                           args.zeropoint, np.nan if zp is None else zp,
                           np.nan if zp_error is None else zp_error, int(standards['used'].sum()))],
                    names=('fwhm_px', 'fwhm_scatter_px', 'arcsec_per_px', 'flux_divisor', 'sky_rms',
                           'psf_pass', 'psf_stars', 'starting_zp', 'fitted_zp', 'fitted_zp_err', 'standards_used'))
    summary['seeing_stars'] = [analysis.seeing_stars]
    summary['initial_psf_stars'] = [analysis.initial_psf_stars]
    summary['detections'] = [len(detections)]
    summary['residual_rms_mag'] = [standards.meta['residual_rms_mag']]
    summary['reduced_chi2'] = [standards.meta['reduced_chi2']]
    # Include the independent aperture zeropoint and the paired-star consistency check.
    for name in ('aperture_fitted_zp', 'aperture_fitted_zp_err', 'aperture_minus_psf_zp', 'aperture_minus_psf_zp_err',
                 'psf_zp_10fwhm', 'aperture_minus_psf_zp_10fwhm', 'aperture_minus_psf_zp_10fwhm_err',
                 'aperture_residual_rms_mag', 'aperture_reduced_chi2', 'paired_scatter_mag', 'paired_stars'):
        value = standards.meta[name]
        summary[name] = [np.nan if value is None else value]
    summary['aperture_standards_used'] = [int(standards['aperture_used'].sum())]
    summary['aperture_reference_px'] = [standards.meta['aperture_reference_px']]
    summary['growth_outer_radius_px'] = [corrections.meta['growth_outer_radius_px']]
    summary['growth_flux_multiplier'] = [corrections.meta['growth_flux_multiplier']]
    for name in ('growth_correction_mag', 'psf_wing_correction_mag', 'delta_c_mag', 'wing_stars',
                 'wing_beta', 'wing_status'):
        if name in standards.meta:
            summary[name] = [standards.meta[name]]
    summary.meta.update({'version': __version__, 'uncertainty': analysis.noise_basis,
                         'exptime_seconds': frame.exposure,
                         'gain': frame.gain if args.gain is None else args.gain,
                         'ron_electrons': _read_noise(frame, args.ron)[0]})
    # Retain the selected sky treatments with the photometric results.
    summary.meta.update({k: v for k, v in vars(settings.psf).items() if k.startswith('background_')})
    # Record the configured training selection even for runs with no diagnostic figure.
    summary.meta.update(psf_ranking=settings.psf.ranking, l_snr=settings.psf.l_snr,
                        elongation=settings.seeing.elongation, psf_isolation_weight=settings.isolation.weight)
    summary.meta.update(catalog_meta)
    tables = {'target': target, 'calibration': standards}
    if args.full:
        # Assemble the reusable field catalog only when the caller requests the full outputs.
        by_id = detections.copy()
        for name in ('radius_px', 'area_px2', 'sky', 'aperture_sum'):
            by_id[name] = depth_measurements[name]
        by_id.meta.update({'flux_units': 'rate' if frame.is_rate else 'counts',
                           'starting_zp': args.zeropoint, 'flux_divisor': frame.divisor,
                           'aperture_correction': float(depth_correction)})
        by_id['aperture_flux'] = depth_measurements['flux']
        by_id['aperture_flux_err'] = depth_measurements['flux_err']
        by_id['mag_input'], by_id['mag_err'] = depth_mag, depth_error
        tables.update({'summary': summary, 'detections': by_id, 'aperture_corrections': all_corrections,
                       'upper_limits': limits, 'psf_stars': psf_star_table(analysis)})
    if contaminant_table is not None:
        tables['contaminant'] = contaminant_table
    if len(removal_xy):
        # Include every requested position, including those outside valid image coverage.
        table = Table([np.arange(1, len(removal_xy) + 1), *removal_xy.T], names=('id', 'x_input', 'y_input'))
        for name in removed.colnames[1:]:
            table[name] = np.full(len(table), 128 if name == 'flags' else np.nan)
            table[name][np.asarray(removed['id'], int) - 1] = removed[name]
        for key in ('center_status', 'center_steps', 'big_shift'):
            table[key] = [record[key] for record in removal_records]
        tables['subtraction_list'] = table

    # Stage output files alongside the requested directory before publishing them together.
    with TemporaryDirectory(prefix='.photpie-', dir=output.parent) as temp:
        stage = Path(temp) / 'run'
        stage.mkdir()
        for name, table in tables.items():
            table.write(stage / f'{name}.ecsv')
        # Append a readable summary as ECSV comments so readers still load only target rows.
        with (stage / 'target.ecsv').open('a') as stream:
            stream.write('\n\n\n# Run summary\n')
            for line in display_table(summary, errors=SUMMARY_ERRORS).pformat(max_width=-1):
                stream.write(f'# {line}\n')
            for key, value in summary.meta.items():
                stream.write(f'# {key} {quantity(value)}\n')

        # Save the adopted model always and the diagnostic products on request.
        psf.write_model(stage / 'psf.fits', model, fwhm)
        if len(contaminant_xy) or len(removal_xy):
            fits_io.write_image(stage / 'target_image.fits', working + sky, frame)
        # Share the target-subtracted image between the combined diagnostic and the full FITS outputs.
        final_residual = working
        if (args.full or make_diagnostic) and psf.usable(fitted).any():
            final_residual = psf.subtract(working, model, fitted, fwhm)
        if args.full:
            psf.write_model(stage / 'psf_initial.fits', analysis.first_model, fwhm)
            if analysis.psf_status == 'refined':
                fits_io.write_image(stage / 'psf_first_residual.fits', analysis.residual + sky, frame)
                fits_io.write_image(stage / 'psf_training_image.fits', training + sky, frame)
            if after_list is not None:
                fits_io.write_image(stage / 'after_subtraction_list.fits', after_list + sky, frame)
            fits_io.write_image(stage / 'target_residual.fits', final_residual + sky, frame)
        calibration.plot(standards, args.zeropoint, zp, stage / 'calibration.png')
        upper_limits.plot(depth_mag, depth_error, limits, stage / 'depth.png', aperture_zp=aperture_zp)
        # Compose the optional figure before publishing the run directory.
        if make_diagnostic:
            from . import diagnostic
            diagnostic.plot_selection(stage / 'selection.png', analysis, args.image.name)
            reference = catalog.diagnostic_reference(frame, args.image, catalog_meta)
            diagnostic.plot(stage / diagnostic.FILENAME, name=args.image.name, frame=frame, reference=reference, after=working,
                            residual=final_residual, sky=sky, target_xy=(target['x'][-1], target['y'][-1]),
                            fwhm=fwhm, scatter=analysis.scatter,
                            seeing_positions=analysis.seeing_positions, standards=standards,
                            measurements=diagnostic_sources, model=model, depth=(depth_mag, depth_error, limits),
                            subtracted=working is not data)
        if output.exists():
            raise PhotometryError(f'Output already exists: {output}')
        stage.rename(output)
    report('')
    calibration.report_comparison(standards, report)
    return summary, target, limits, output
