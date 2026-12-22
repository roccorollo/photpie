"""Run individual photometry stages using saved measurements and models."""
from __future__ import annotations

# Read the same FITS and ECSV artifacts as the full workflow.
import argparse
from pathlib import Path
import sys

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table

from . import PhotometryError, __version__
from . import calibration, fits_io, psf, upper_limits
from .cli import check_outputs, finite, image_options, positive, seeing_options
from .reporting import display_table, quantity


# Read the starting zeropoint and exposure divisor from an older run, if present.
def _legacy_summary(input_path):
    path = input_path.with_name('summary.ecsv')
    if not path.is_file():
        return {}
    summary = Table.read(path, format='ascii.ecsv')
    return dict(zip(summary.colnames, summary[0]))


# Read the saved column or metadata value needed to interpret a magnitude table.
def _starting_zp(table, path, explicit=None):
    value = table.meta.get('starting_zp')
    if value is None:
        summary = _legacy_summary(path)
        value = summary.get('starting_zp', explicit)
    if value is None or not np.isfinite(value):
        raise PhotometryError('The starting zeropoint is missing. Supply --starting-zeropoint for this table.')
    return float(value)


# Return the correction for a legacy detection aperture, if its table is available.
def _legacy_correction(path, radius):
    path = path.with_name('aperture_corrections.ecsv')
    if path.is_file() and np.isfinite(radius):
        corrections = Table.read(path, format='ascii.ecsv')
        matches = corrections[np.isclose(corrections['radius_px'], radius)]
        if len(matches):
            return float(matches['correction'][0])
    return np.nan


# Rerun the catalog depth and optionally rescale previously measured local sky noise.
def _limits(parser, argv):
    parser.add_argument('--detections', type=Path, required=True, help='saved photpie detections ECSV')
    parser.add_argument('--local-results', type=Path, help='reuse blank-aperture scatter from upper_limits.ecsv')
    parser.add_argument('--starting-zeropoint', type=finite, help='original zeropoint if missing from the saved run')
    parser.add_argument('-z', '--zeropoint', type=finite, help='new zeropoint for the reported limits')
    parser.add_argument('--flux-divisor', type=positive, help='counts-to-rate divisor if missing from the saved run')
    parser.add_argument('-o', '--output', type=Path, required=True, help='new limits ECSV')
    args = parser.parse_args(argv)

    # Rebase the saved magnitudes while retaining their propagated errors.
    detections = Table.read(args.detections, format='ascii.ecsv')
    starting = _starting_zp(detections, args.detections, args.starting_zeropoint)
    zeropoint = starting if args.zeropoint is None else args.zeropoint
    magnitudes = np.ma.asarray(detections['mag_input'], dtype=float).filled(np.nan) + (zeropoint - starting)
    mag_errors = np.ma.asarray(detections['mag_err'], dtype=float).filled(np.nan)
    radius = float(detections['radius_px'][0]) if len(detections) and 'radius_px' in detections.colnames else np.nan
    correction = detections.meta.get('aperture_correction')
    if correction is None:
        correction = _legacy_correction(args.detections, radius)

    # Require the correct flux scale and aperture when using saved blank measurements.
    scatter, count = np.nan, 0
    divisor = args.flux_divisor
    if divisor is None:
        divisor = detections.meta.get('flux_divisor')
    if args.local_results is not None:
        local = Table.read(args.local_results, format='ascii.ecsv')
        local_radius = local.meta['radius_px']
        if not np.isfinite(radius) or not np.isclose(radius, local_radius):
            raise PhotometryError('The catalog and blank-aperture radii must match')
        scatter, count = local.meta['blank_flux_sigma'], int(local['n_blank_apertures'][0])
        local_divisor = local.meta.get('flux_divisor')
        if divisor is None:
            summary = _legacy_summary(args.detections)
            divisor = summary.get('flux_divisor')
        if divisor is None or not np.isfinite(divisor) or divisor <= 0:
            raise PhotometryError('Local limits require the original --flux-divisor')
        if local_divisor is not None and not np.isclose(divisor, local_divisor):
            raise PhotometryError('The catalog and blank-aperture flux divisors must match')

    # Write full precision to disk and round only the display.
    table = upper_limits.depth_table(magnitudes, mag_errors, zeropoint,
                                     np.nan if divisor is None else divisor, correction, radius, scatter, count)
    table.write(args.output, format='ascii.ecsv')
    display_table(table, errors={'mag_error': 'mag_error'}).pprint(max_width=-1)
    print(f'Saved {args.output}')


# Repeat the weighted zeropoint fit on already matched and measured standards.
def _calibrate(parser, argv):
    parser.add_argument('--table', type=Path, required=True, help='saved photpie calibration ECSV')
    parser.add_argument('--starting-zeropoint', type=finite, help='original zeropoint if missing from the saved run')
    parser.add_argument('-z', '--zeropoint', type=finite, help='new starting zeropoint for the fit and plot')
    parser.add_argument('--exclude', nargs='+', type=int, default=[], metavar='ID', help='standard IDs to reject')
    parser.add_argument('--clip-sigma', type=positive, default=3., help='sigma clipping threshold (default 3)')
    parser.add_argument('--plot', type=Path, help='save a PNG of the fit and residuals')
    parser.add_argument('-o', '--output', type=Path, required=True, help='new calibration ECSV')
    args = parser.parse_args(argv)
    check_outputs(args.output, args.plot)

    # Shift the instrumental zeropoint consistently and preserve the original matching cuts.
    table = Table.read(args.table, format='ascii.ecsv')
    starting = _starting_zp(table, args.table, args.starting_zeropoint)
    zeropoint = starting if args.zeropoint is None else args.zeropoint
    ids = set(table['id'])
    if missing := set(args.exclude) - ids:
        raise PhotometryError(f'Unknown standard IDs: {sorted(missing)}')
    for name in ('mag_input', 'mag_psf', 'aperture_mag_input'):
        if name in table.colnames:
            table[name] = table[name] + (zeropoint - starting)
    # Apply explicit exclusions to both measurements before fitting their independent offsets.
    retained = ~np.isin(table['id'], args.exclude)
    for name in ('eligible', 'aperture_eligible'):
        if name in table.colnames:
            table[name] = table[name] & retained
    # Older calibration tables need the original PSF header to identify its flux radius.
    model_path = args.table.with_name('psf.fits')
    if 'aperture_mag_input' in table.colnames and 'psf_correction_mag' not in table.meta and model_path.is_file():
        header = fits.getheader(model_path)
        radius = header.get('PSFNORM', np.nan)
        reference = table.meta.get('aperture_reference_px', np.nan)
        if np.isfinite(radius) and np.isclose(reference, 10 * header.get('FWHMPIX', np.nan)):
            table.meta['psf_normalization_px'] = radius
            if np.isclose(radius, table.meta.get('aperture_radius_px', np.nan)):
                table.meta['psf_correction_mag'] = table.meta.get('aperture_correction_mag', np.nan)
            else:
                table.meta['psf_correction_mag'] = _legacy_correction(args.table, radius)

    # Refit on the original magnitude scales and compare at the common reference.
    fitted, error, _ = calibration.fit_methods(table, zeropoint, clip_sigma=args.clip_sigma)
    table.meta.update({'starting_zp': zeropoint, 'clip_sigma': args.clip_sigma})

    # Use the same fit rows for the ECSV, terminal, and optional plot.
    table.write(args.output, format='ascii.ecsv')
    if args.plot is not None:
        with args.plot.open('xb') as stream:
            calibration.plot(table, zeropoint, fitted, stream)
    result = 'unavailable' if fitted is None else f'{quantity(fitted, error)} +/- {quantity(error, error)}'
    print(f'Zeropoint: starting {quantity(zeropoint)}; fitted {result}; {int(table["used"].sum())} standards used.')
    if fitted is not None:
        print(f'Calibration residual RMS: {quantity(table.meta["residual_rms_mag"])} mag; '
              f'reduced chi-squared: {quantity(table.meta["reduced_chi2"])}.')
    print(f'Saved {args.output}')
    calibration.report_comparison(table, lambda message: print(message, file=sys.stderr))


# Build the survey image PSF without reading a photometric target or standards.
def _build_psf(parser, argv):
    from .pipeline import prepare_image, psf_star_table

    # Share the science image and seeing controls with the full pipeline.
    parser.add_argument('-i', '--image', type=Path, required=True, help='science FITS image')
    parser.add_argument('-o', '--output', type=Path, required=True, help='new PSF FITS file')
    parser.add_argument('--stars', type=Path, help='save the adopted training stars as ECSV')
    image_options(parser)
    seeing_options(parser)
    args = parser.parse_args(argv)
    check_outputs(args.output, args.stars)

    # PSF training works in native pixel and flux units without absolute calibration metadata.
    frame = fits_io.read_image(args.image, args.hdu, pixel_scale=args.pixel_scale, flux_units=args.flux_units,
                               saturation=args.saturation, exptime=args.exptime, require_wcs=False, require_exposure=False)
    analysis = prepare_image(frame, args)
    psf.write_model(args.output, analysis.model, analysis.fwhm)
    if args.stars is not None:
        psf_star_table(analysis).write(args.stars, format='ascii.ecsv')
    print(f'Saved {args.output}')


# Read artificial star positions and model amplitudes or magnitudes from a text list.
def _injection_stars(path, mode, frame):
    # FITS XY input is one-based. WCS input uses the same RA and Dec syntax as photpie.
    if mode == 'wcs':
        rows = fits_io.read_sky_list(path, 3)
        return frame.pixels(SkyCoord([row[0] for row in rows])), np.asarray([row[1] for row in rows])
    rows = np.loadtxt(path, ndmin=2)
    if not len(rows) or rows.shape[1] != 3:
        raise PhotometryError('Expected one or more rows of X Y flux or magnitude')
    return rows[:, :2] - 1, rows[:, 2]


# Add a noiseless realization of artificial stars using the same renderer as subtraction.
def _inject(parser, argv):
    parser.add_argument('-i', '--image', type=Path, required=True, help='science FITS image')
    parser.add_argument('--psf', type=Path, required=True, help='saved photpie PSF FITS')
    parser.add_argument('--stars', type=Path, required=True, help='whitespace-separated position and flux or magnitude rows')
    parser.add_argument('-p', '--position', choices=('xy', 'wcs'), default='xy',
                        help='FITS 1-based XY (default) or RA Dec')
    parser.add_argument('-f', '--fwhm', type=positive, help='PSF width in pixels for models without FWHMPIX')
    parser.add_argument('-z', '--zeropoint', type=finite,
                        help='use magnitudes in the list and convert with this PSF-system zeropoint')
    parser.add_argument('-o', '--output', type=Path, required=True, help='new injected FITS image')
    image_options(parser)
    args = parser.parse_args(argv)
    check_outputs(args.output)

    # Match the saved model's footprint, validate positions, and convert any magnitudes.
    frame = fits_io.read_image(args.image, args.hdu, pixel_scale=args.pixel_scale, flux_units=args.flux_units,
                               saturation=args.saturation, exptime=args.exptime, require_wcs=args.position == 'wcs',
                               require_exposure=args.zeropoint is not None)
    model, fwhm = psf.read_model(args.psf, args.fwhm)
    xy, flux = _injection_stars(args.stars, args.position, frame)
    if (not np.isfinite(xy).all() or (xy < 0).any()
            or (xy > np.asarray(frame.data.shape[::-1]) - 1).any()):
        raise PhotometryError('Each artificial star must have a finite position within the science image')
    if args.zeropoint is not None:
        with np.errstate(over='ignore', under='ignore'):
            flux = frame.divisor * 10**(.4 * (args.zeropoint - flux))
    if not np.isfinite(flux).all() or (flux <= 0).any():
        raise PhotometryError('Each artificial star must have a finite positive PSF amplitude')

    # Write a separate FITS file and preserve ancillary planes and masked pixels.
    signal = psf.render(frame.data.shape, model, *xy.T, flux, fwhm)
    if not np.isfinite(signal).all():
        raise PhotometryError('The model signal overflowed. Check the requested fluxes.')
    fits_io.write_injected(args.output, args.image, frame, signal)
    print(f'Injected {len(flux)} PSF models. Saved {args.output}')


# Associate each stage with its help and callable.
COMMANDS = {
    'limits': ('Recompute limiting magnitudes from saved photometry.', _limits),
    'calibrate': ('Refit the zeropoint from saved standard-star measurements.', _calibrate),
    'psf': ('Build a reusable empirical PSF.', _build_psf),
    'inject': ('Add artificial stars from a saved empirical PSF.', _inject),
}


# Report input failures consistently across all four stages.
def main(stage, argv):
    description, command = COMMANDS[stage]
    parser = argparse.ArgumentParser(prog=f'photpie {stage}', description=description)
    parser.add_argument('-v', '--version', action='version', version=f'photpie {__version__}')
    try:
        command(parser, argv)
    except (OSError, ValueError, KeyError, IndexError, ImportError) as error:
        print(f'{parser.prog}: {error}', file=sys.stderr)
        return 1
    return 0
