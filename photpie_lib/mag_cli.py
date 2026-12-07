"""Measure aperture fluxes and magnitudes at a position in a FITS image."""
from __future__ import annotations

# Use the same coordinate, mask, and aperture conventions as photpie.
import argparse
from pathlib import Path
import sys

import numpy as np
from astropy.table import Table

from .reporting import display_table, quantity
from . import __version__, aperture
from .cli import DEFAULT_FWHM_ARCSEC, coordinate_arguments, exposure_option
from .fits_io import read_image, sky_pair

# Define the default aperture and sky-annulus geometry.
DEFAULT_RADII = np.array([1.0, 1.2, 1.5, 2.0, 2.6, 3.0, 3.4, 3.8])
MIN_ANNULUS_WIDTH = 3.0


# Parse pixels as plain numbers, or multiples of a supplied FWHM with an f suffix.
def _radius(value, supplied_fwhm):
    text = value.strip().lower()
    if text.endswith('f'):
        if supplied_fwhm is None:
            raise ValueError(f'{value} requires --fwhm in pixels')
        radius = float(text[:-1]) * supplied_fwhm
    else:
        radius = float(text)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('Aperture and annulus dimensions must be finite and positive')
    return radius


# Resolve custom apertures and one sky annulus in pixels.
def geometry(args, fwhm):
    # Sort radii so the last aperture sets the minimum possible inner sky radius.
    radii = (np.sort([_radius(value, args.fwhm) for value in args.radii])
             if args.radii else DEFAULT_RADII * fwhm)
    inner = (max(4 * fwhm, radii[-1]) if args.annulmin is None
             else _radius(args.annulmin, args.fwhm))
    if args.annulmax is not None:
        outer = _radius(args.annulmax, args.fwhm)
    else:
        width = (max(2 * fwhm, MIN_ANNULUS_WIDTH) if args.annulwide is None
                 else _radius(args.annulwide, args.fwhm))
        outer = inner + width
    if inner < radii[-1]:
        raise ValueError('The sky annulus must start at or beyond the largest aperture')
    if outer < inner + MIN_ANNULUS_WIDTH:
        raise ValueError(f'The sky annulus must be at least {MIN_ANNULUS_WIDTH:g} pixels wide')
    return radii, (inner, outer)


# Resolve the user position on the zero-based NumPy image grid.
def _position(pair, mode, wcs, shape):
    # FITS XY places (1, 1) at the center of the first pixel.
    first, second = (part.strip() for part in pair)
    if mode == 'xy':
        x, y = float(first) - 1, float(second) - 1
    else:
        if wcs is None or not wcs.has_celestial:
            raise ValueError('RA Dec needs a celestial WCS. Supply -p xy for FITS pixel coordinates.')
        coordinate = sky_pair(first, second)
        x, y = (float(value) for value in wcs.world_to_pixel(coordinate))
    if not (-.5 <= x < shape[1] - .5 and -.5 <= y < shape[0] - .5):
        raise ValueError('The requested position lies outside the science image')
    return float(x), float(y)


# Measure and format the count and count-rate columns while retaining image input units for the sky.
def measure(data, mask, variance, position, radii, annulus, exposure, is_rate, zeropoint):
    # Measure identical apertures through the same masked-pixel and variance logic as photpie.
    measurements = aperture.measure(data, mask, variance, [position], radii, annulus)
    sky = measurements['sky']
    flux, flux_error = measurements['flux'], measurements['flux_err']
    if not np.isfinite(sky[0]):
        raise ValueError('Fewer than 20 usable pixels in the clipped sky annulus')
    if not np.isfinite(flux).any():
        raise ValueError('No aperture is fully covered by valid science pixels')

    # Preserve the measured flux when exposure metadata is missing.
    if is_rate:
        counts = flux * exposure if exposure is not None else np.full_like(flux, np.nan)
        rate = flux
    else:
        counts = flux
        rate = flux / exposure if exposure is not None else np.full_like(flux, np.nan)
    divisor = exposure if not is_rate and exposure is not None else 1.0
    mag, mag_error = aperture.magnitudes(flux, flux_error, 0.0, divisor)
    table = Table([radii, measurements['area_px2'], sky, measurements['aperture_sum'], counts, rate, mag, mag_error],
                  names=('radius_px', 'area_px2', 'sky_per_px', 'aperture_sum', 'counts',
                         'counts_per_s', 'mag_inst', 'mag_err'))
    if zeropoint is not None:
        table['mag_cal'] = mag + zeropoint
    return table


# Run the standalone command with no required calibration, catalog, or PSF artifacts.
def main(argv=None):
    # Resolve syntax and reject ambiguous annulus requests before opening the FITS file.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-i', '--image', type=Path, required=True, help='input FITS image')
    parser.add_argument('-c', '--coordinates', required=True, nargs=2, metavar=('RA_OR_X', 'DEC_OR_Y'))
    parser.add_argument('-p', '--position', choices=('wcs', 'xy'), default='wcs',
                        help='coordinate mode (default: wcs; xy uses 1-based FITS pixels)')
    parser.add_argument('-f', '--fwhm', type=float, help='FWHM in pixels')
    parser.add_argument('-r', '--radii', nargs='+', metavar='RADIUS', help='aperture radii in pixels or e.g. 2f')
    parser.add_argument('-a', '--annulwide', metavar='WIDTH', help='sky annulus width in pixels or e.g. 2f')
    parser.add_argument('--annulmin', metavar='RADIUS', help='inner sky radius in pixels or FWHM units')
    parser.add_argument('--annulmax', metavar='RADIUS', help='outer sky radius in pixels or FWHM units')
    parser.add_argument('-z', '--zeropoint', type=float, help='image zeropoint for counts per second')
    exposure_option(parser)
    parser.add_argument('--hdu', help='science HDU index or extension name')
    parser.add_argument('--flux-units', choices=('auto', 'counts', 'rate'), default='auto',
                        help='override detection of count-rate units from BUNIT')
    parser.add_argument('-v', '--version', action='version', version=f'domag {__version__}')
    arguments = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(coordinate_arguments(arguments))
    if args.annulwide is not None and args.annulmax is not None:
        parser.error('specify --annulwide or --annulmax')
    if args.fwhm is not None and not (np.isfinite(args.fwhm) and args.fwhm > 0):
        parser.error('--fwhm must be finite and positive')
    if args.zeropoint is not None and not np.isfinite(args.zeropoint):
        parser.error('--zeropoint must be finite')

    try:
        # Read FITS pixels and ancillary planes before measuring the selected apertures.
        frame = read_image(args.image, args.hdu, flux_units=args.flux_units, require_wcs=False,
                           require_exposure=args.zeropoint is not None, exptime=args.exptime)
        position = _position(args.coordinates, args.position, frame.wcs, frame.data.shape)
        scale, scale_source = frame.scale, frame.scale_source
        fwhm = DEFAULT_FWHM_ARCSEC / scale if args.fwhm is None else args.fwhm
        radii, annulus = geometry(args, fwhm)
        exposure, is_rate, noise_type = frame.exposure, frame.is_rate, frame.noise_type
        table = measure(frame.data, frame.mask, frame.variance, position, radii, annulus,
                        exposure, is_rate, args.zeropoint)
    except (OSError, ValueError, KeyError, IndexError) as error:
        print(f'domag: {error}', file=sys.stderr)
        return 1

    # Label the adopted input and magnitude units and retain negative fluxes in the table.
    input_units = 'counts/s' if is_rate else 'counts'
    magnitude_basis = 'counts/s' if is_rate or exposure is not None else 'counts'
    fwhm_source = 'assumed 1 arcsec' if args.fwhm is None else 'supplied'
    exposure_text = f'{quantity(exposure)} s' if exposure is not None else 'unavailable'
    print(f'Position (FITS XY): {quantity(position[0] + 1)}, {quantity(position[1] + 1)}')
    print(f'Pixel scale: {quantity(scale)} arcsec/px ({scale_source}); FWHM: {quantity(fwhm)} px ({fwhm_source})')
    print(f'Sky annulus: {quantity(annulus[0])} to {quantity(annulus[1])} px')
    print(f'Image input: {input_units}; exposure: {exposure_text}; instrumental magnitude basis: {magnitude_basis}')
    print(f'Flux uncertainty: {noise_type or "annulus sky scatter and sky-estimation error"}')
    if args.zeropoint is not None:
        print(f'Image zeropoint: {quantity(args.zeropoint)}')
    display_table(table, errors={'mag_inst': 'mag_err', 'mag_err': 'mag_err',
                                 'mag_cal': 'mag_err'}).pprint(max_width=-1, max_lines=-1)
    return 0


# Run only when invoked as the script.
if __name__ == '__main__':
    raise SystemExit(main())
