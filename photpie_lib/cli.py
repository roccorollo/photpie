"""Argument parsing shared by the photometry commands."""
from __future__ import annotations

# Keep simple argument validation independent of astronomy imports.
import argparse
from math import isfinite
import re

from . import PhotometryError


# Share the angular seeing fallback used by standalone aperture and detection commands.
DEFAULT_FWHM_ARCSEC = 1.0


# Name outputs after a FITS file, stripping optional compression before the FITS suffix.
def image_stem(image):
    if image.suffix.lower() in ('.gz', '.fz'):
        image = image.with_suffix('')
    return image.stem


# Parse explicit positive scales, widths, and detector gain.
def positive(value):
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('expected a finite positive value')
    return number


# Accept any finite scalar magnitude zeropoint or other signed float.
def finite(value):
    number = float(value)
    if not isfinite(number):
        raise argparse.ArgumentTypeError('expected a finite value')
    return number


# Let argparse distinguish signed sexagesimal coordinates from option flags.
def coordinate_arguments(arguments):
    # Python writes small TOML declinations as -1e-05, which argparse also takes for a flag.
    pattern = r'-[0-9][0-9:.dms ]*[:dms ][0-9:.dms ]*|-([0-9]+\.?[0-9]*|\.[0-9]+)e[+-]?[0-9]+'
    return [' ' + value if re.fullmatch(pattern, value, re.I) else value for value in arguments]


# Require a nonnegative finite detector read-noise standard deviation.
def nonnegative(value):
    number = finite(value)
    if number < 0:
        raise argparse.ArgumentTypeError('expected zero or a positive value')
    return number


# Accept an explicit exposure time for the shared FITS input.
def exposure_option(parser):
    parser.add_argument('--exptime', type=positive, help='exposure in seconds, overriding FITS EXPTIME')


# Select the science plane in a multi-extension FITS file.
def hdu_option(parser):
    parser.add_argument('--hdu', help='science HDU index or extension name')


# Allow an explicit scale when the FITS WCS scale needs to be overridden.
def pixel_scale_option(parser):
    parser.add_argument('-ps', '--pixel-scale', type=positive, help='override the WCS scale in arcsec per pixel')


# Select how the FITS pixel units are interpreted.
def flux_units_option(parser, default='auto'):
    parser.add_argument('--flux-units', choices=('auto', 'counts', 'rate'), default=default,
                        help='counts use EXPTIME, rates are used directly')


# Mask pixels at or above the specified value.
def saturation_option(parser):
    parser.add_argument('--saturation', type=float, help='mask input pixels at or above this value')


# Keep the established FITS option order for the image stages.
def image_options(parser):
    exposure_option(parser)
    hdu_option(parser)
    pixel_scale_option(parser)
    flux_units_option(parser)
    saturation_option(parser)


# Keep existing files safe and require an existing destination directory.
def check_outputs(*paths):
    paths = [path for path in paths if path is not None]
    if len({path.resolve() for path in paths}) != len(paths):
        raise PhotometryError('Output paths must be distinct')
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'Output already exists: {path}')
        if not path.parent.is_dir():
            raise FileNotFoundError(f'Output directory does not exist: {path.parent}')


# Allow a supplied seeing measurement in input-image pixels.
def fwhm_option(parser):
    parser.add_argument('-f', '--fwhm', type=positive, help='use a measured FWHM in input-image pixels')


# Add the detector noise overrides and the source deblending switch.
def detection_options(parser):
    parser.add_argument('--gain', type=positive, help='effective electrons per input unit, overriding FITS gain')
    parser.add_argument('--ron', type=nonnegative, help='effective readout RMS in electrons, overriding FITS read noise')
    parser.add_argument('--no-deblend', action='store_false', dest='deblend', help='disable watershed deblending')


# Keep the established seeing and detection option order for the PSF stage.
def seeing_options(parser):
    fwhm_option(parser)
    detection_options(parser)
