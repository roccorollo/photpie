"""Default settings and TOML input for the main photometry command."""
from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

from . import PhotometryError


# Fill in a missing starting zeropoint or missing detector read noise.
DEFAULT_ZEROPOINT = 0.0
DEFAULT_RON = 1.0
DEFAULT_PSF_DATAMAX = '20%'


# Link the file's run settings to the existing argument parser and its validation.
RUN_OPTIONS = {
    'image': ('--image', 'image.fits'), 'zeropoint': ('--zeropoint', DEFAULT_ZEROPOINT),
    'coordinates': ('--coordinates', [['RA', 'DEC']]),
    'standards': ('--standards', 'standards.txt'), 'getcat': ('--getcat', False),
    'catalog_filter': ('--catalog-filter', 'r'), 'fwhm': ('--fwhm', 3.0),
    'pixel_scale': ('--pixel-scale', 0.25), 'output': ('--output', 'photometry'),
    'subtract_list': ('--subtract-list', 'remove.txt'), 'saturation': ('--saturation', 50000.0),
    'flux_units': ('--flux-units', 'auto'), 'exptime': ('--exptime', 60.0),
    'gain': ('--gain', 1.0), 'ron': ('--ron', DEFAULT_RON), 'no_deblend': ('--no-deblend', False),
    'hdu': ('--hdu', 0), 'full': ('--full', False),
    'plot': ('--plot', False), 'graphics': ('--graphics', False),
}
PATH_OPTIONS = {'image', 'standards', 'output', 'subtract_list'}


# Define the science defaults together with their accepted values and template comments.
SCIENCE = {
    'seeing': {
        'elongation': (1.3, 'elongation', 'Maximum major/minor axis ratio, or "auto".'),
        'threshold_sigma': (3.0, 'positive', 'Segmentation threshold in sky RMS.'),
        'min_area': (9, 'integer', 'Minimum seeing segmentation area in pixels.'),
        'peak_sigma': (10.0, 'positive', 'Minimum stellar peak in sky RMS.'),
        'min_stars': (10, 'integer', 'Minimum number of accepted stellar profiles.'),
        'isolation_widths': (2.0, 'positive', 'Minimum neighbor distance in units of each star width.'),
    },
    'detection': {
        'threshold_sigma': (1.5, 'positive', 'Science and residual detection threshold in filtered RMS.'),
        'min_area': (None, 'integer', 'Minimum area in pixels. Omit for max(3, round((FWHM/4 + 1)^2)).'),
    },
    'isolation': {
        'training_fwhm': (2.7, 'positive', 'Minimum neighbor distance for fixed-FWHM seeds and new refinement stars.'),
        'neighbor_peak_sigma': (4.0, 'positive', 'Minimum local peak S/N to count a neighbor in fitting and calibration.'),
    },
    'psf': {
        'datamin': (None, 'finite', 'Minimum allowed pixel value above the sky in training stamps.'),
        'datamax': (DEFAULT_PSF_DATAMAX, 'datamax',
                    'Maximum sky-subtracted pixel value in PSF training stamps. Choose "20%" of saturation, a number, or "off".'),
        'stamp_fwhm': (2.0, 'positive', 'Training and rendering half-width multiplier.'),
        'stamp_padding_px': (1.0, 'nonnegative', 'Added half-width before rounding up to whole pixels.'),
        'fit_half_width_fwhm': (0.9, 'positive', 'Fit half-width multiplier for seeing above the fit-width transition.'),
        'fit_half_width_px': (3, 'integer', 'Fit half-width in pixels at or below fit_transition_px.'),
        'fit_transition_px': (3.0, 'positive', 'FWHM in pixels where the fit width switches to seeing units.'),
        'flux_aperture_fwhm': (2.0, 'positive', 'Starting-flux circular aperture radius.'),
        'max_iters': (5, 'integer', 'Maximum ePSF construction iterations.'),
        'oversampling': ('auto', 'sampling', 'Pixels in the ePSF per image pixel, or "auto" (1 or 2).'),
        'initial_max_stars': (25, 'stars', 'Maximum cutouts for initial ePSF.'),
        'refined_max_stars': (55, 'stars', 'Maximum cutouts for refined ePSF.'),
    },
    'centering': {
        'target': ('com', 'centering', 'Position for target flux fit and apertures.'),
        'standards': ('psf', 'centering', 'Standard positions. Default uses detection centers for apertures.'),
        'contaminant': ('psf', 'centering', 'Position for contaminant fitting and subtraction.'),
        'subtract_list': ('com', 'centering', 'Positions for additional sources to subtract.'),
        'cbox_px': ('auto', 'centering_box',
                    'Full centroid box width in pixels for com and gaussian. Use "auto" or an odd integer >= 3.'),
    },
    'aperture': {
        'radii_fwhm': ((1.0, 1.5, 2.0, 2.4, 2.8, 3.2, 3.6), 'radii', 'Science apertures in FWHM units.'),
        'radii_arcsec': ((1.0,), 'radii', 'Additional science apertures in arcsec.'),
        'radii_px': ((), 'radii', 'Additional science apertures in pixels.'),
        'annulus_inner_fwhm': (None, 'positive', 'Sky annulus inner radius. Omit for largest measured aperture + 0.5 FWHM.'),
        'annulus_width_fwhm': (3.0, 'positive', 'Sky annulus width.'),
        'calibration_fwhm': (2.0, 'positive', 'Radius for aperture zeropoint standards.'),
        'depth_fwhm': (1.5, 'positive', 'Radius for field and local limiting magnitudes.'),
    },
    'calibration': {
        'match_arcsec': (None, 'positive', 'Fixed maximum sky separation in arcsec. Omit for adaptive matching.'),
        'max_elongation': (1.3, 'ratio', 'Maximum major/minor axis ratio for matched detections.'),
        'min_width_px': (1.0, 'nonnegative', 'Minimum detected FWHM in pixels.'),
        'psf_isolation_fwhm': (2.7, 'nonnegative', 'Neighbor exclusion distance for PSF standards.'),
        'aperture_isolation_fwhm': (None, 'nonnegative', 'Neighbor exclusion distance for aperture standards. Omit for 2 × aperture radius.'),
        'min_mag': (None, 'finite', 'Optional lower catalog magnitude bound.'),
        'max_mag': (None, 'finite', 'Optional upper catalog magnitude bound.'),
        'max_catalog_error': (None, 'positive', 'Maximum catalog magnitude uncertainty.'),
        'clip_sigma': (3.0, 'positive', 'Zeropoint residual clipping threshold.'),
    },
}


# Omit these controls from the compact template while keeping them available in any input file.
FULL_TEMPLATE_FIELDS = {
    'seeing': {'peak_sigma', 'min_stars', 'min_area'},
    'psf': {'refined_max_stars', 'stamp_fwhm', 'fit_half_width_px', 'fit_transition_px', 'max_iters'},
    'aperture': {'depth_fwhm', 'radii_px'},
    'calibration': {'min_width_px', 'psf_isolation_fwhm', 'aperture_isolation_fwhm'},
}


# Use strict type checks so boolean and nonfinite TOML values cannot become numeric settings.
def _validate(value, rule):
    number = type(value) in (float, int) and isfinite(value)
    if rule == 'finite':
        return number
    if rule == 'datamax':
        return number or value in (DEFAULT_PSF_DATAMAX, 'off')
    if rule in ('integer', 'stars'):
        return type(value) is int and value >= (3 if rule == 'stars' else 1)
    if rule == 'sampling':
        return value == 'auto' or _validate(value, 'integer')
    if rule == 'centering':
        return value in ('psf', 'fixed', 'com', 'gaussian')
    if rule == 'centering_box':
        return value == 'auto' or (type(value) is int and value >= 3 and value % 2 == 1)
    if rule == 'elongation':
        return value == 'auto' or _validate(value, 'ratio')
    if rule == 'radii':
        return isinstance(value, (tuple, list)) and all(_validate(radius, 'positive') for radius in value)
    if rule == 'ratio':
        return number and value > 1
    return number and (value >= 0 if rule == 'nonnegative' else value > 0)


# Merge validated sections with the defaults used by direct scientific callers.
def settings(data=None):
    data = {} if data is None else data
    result = {}
    for section, fields in SCIENCE.items():
        supplied = data.get(section, {})
        if not isinstance(supplied, dict):
            raise PhotometryError(f'[{section}] must be a TOML table')
        for key, value in supplied.items():
            if key not in fields:
                raise PhotometryError(f'Unknown setting {section}.{key}')
            if not _validate(value, fields[key][1]):
                raise PhotometryError(f'Invalid value for {section}.{key}: {value!r} ({fields[key][1]} required)')
        values = {key: supplied.get(key, spec[0]) for key, spec in fields.items()}
        for key, (_, rule, _) in fields.items():
            if rule == 'radii':
                values[key] = tuple(values[key])
        result[section] = SimpleNamespace(**values)

    # Validate settings whose meaning depends on another value in the same section.
    for section, lower, upper in (('psf', 'datamin', 'datamax'), ('calibration', 'min_mag', 'max_mag')):
        low, high = (getattr(result[section], field) for field in (lower, upper))
        if low is not None and type(high) in (float, int) and low >= high:
            raise PhotometryError(f'{section}.{lower} must be less than {section}.{upper}')
    apertures = result['aperture']
    if not any((apertures.radii_fwhm, apertures.radii_arcsec, apertures.radii_px)):
        raise PhotometryError('Configure at least one science aperture radius')
    return SimpleNamespace(**result)


# Share the default science setup with reusable functions and subcommands.
DEFAULTS = settings()


# Validate the elongation option using the same rules as the TOML setting.
def elongation_argument(text):
    value = 'auto' if text.lower() == 'auto' else float(text)
    if not _validate(value, 'elongation'):
        raise ValueError('elongation must be greater than 1, or auto')
    return value


# Translate run settings to the same flags and validation used by the command line.
def _run_arguments(run, directory):
    if not isinstance(run, dict):
        raise PhotometryError('[run] must be a TOML table')
    arguments = []
    for key, value in run.items():
        if key not in RUN_OPTIONS:
            raise PhotometryError(f'Unknown setting run.{key}')
        flag, example = RUN_OPTIONS[key]
        if isinstance(example, bool) and type(value) is bool:
            if value:
                arguments.append(flag)
        elif key == 'coordinates' and isinstance(value, list):
            # Accept a single pair or the same ordered pair list used by repeated -c.
            pairs = [value] if len(value) == 2 and not isinstance(value[0], list) else value
            for pair in pairs:
                if not isinstance(pair, list) or len(pair) != 2 or any(type(item) not in (str, int, float) for item in pair):
                    raise PhotometryError('run.coordinates must give [RA, DEC] or a list of coordinate pairs')
                arguments.extend((flag, *map(str, pair)))
        elif key in PATH_OPTIONS and isinstance(value, str) and value.strip():
            arguments.extend((flag, str(directory / value)))
        elif key == 'hdu' and type(value) in (int, str):
            arguments.extend((flag, str(value)))
        elif ((isinstance(example, float) and _validate(value, 'finite'))
              or (isinstance(example, str) and key not in PATH_OPTIONS and isinstance(value, str) and value.strip())):
            arguments.extend((flag, str(value)))
        else:
            raise PhotometryError(f'Invalid value for run.{key}: {value!r}')
    return arguments


# Parse TOML with the stdlib where available and its Python 3.10 backport otherwise.
def load(path):
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    with path.open('rb') as stream:
        data = tomllib.load(stream)
    for section in data:
        if section not in SCIENCE and section != 'run':
            raise PhotometryError(f'Unknown TOML section [{section}]')
    return _run_arguments(data.get('run', {}), path.resolve().parent), settings(data)


# Generate an editable file from the same defaults and schema used to read it.
def write_template(path=Path('photpie.toml'), *, full=False):
    lines = ['# photpie configuration. Command-line values override [run] and seeing elongation.',
             '# Paths in [run] are relative to this file.', '', '[run]',
             '# Supply image, coordinates, and either standards or getcat.',
             '# Zeropoint defaults to 0.0. RON uses the FITS value or defaults to 1.0 electron.']
    for key, (_, example) in RUN_OPTIONS.items():
        lines.append(f'# {key} = {json.dumps(example)}')
    # Show examples for optional settings without enabling them.
    examples = {'datamin': -100.0, 'annulus_inner_fwhm': 5.5,
                'min_area': 5, 'aperture_isolation_fwhm': 4.0, 'min_mag': 15.0,
                'max_mag': 21.0, 'max_catalog_error': 0.1, 'match_arcsec': 1.0}
    for section, fields in SCIENCE.items():
        lines.extend(('', f'[{section}]'))
        if section == 'centering':
            lines.append('# Choose "psf", "fixed", "com" (center of mass), or "gaussian" (2-D fit).')
        for key, (default, _, description) in fields.items():
            if not full and key in FULL_TEMPLATE_FIELDS.get(section, ()):
                continue
            lines.append(f'# {description}')
            if default is None:
                lines.append(f'# {key} = {json.dumps(examples[key])}')
            else:
                lines.append(f'{key} = {json.dumps(default)}')
    with path.open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines) + '\n')
