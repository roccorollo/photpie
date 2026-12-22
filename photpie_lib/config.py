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


# Pair each run setting's validation rule with an independent template example.
RUN_OPTIONS = {
    'image': ('path', 'image.fits'), 'zeropoint': ('finite', DEFAULT_ZEROPOINT),
    'coordinates': ('coordinates', [['RA', 'DEC']]),
    'standards': ('path', 'standards.txt'), 'getcat': ('flag', False),
    'catalog_filter': ('text', 'r'), 'fwhm': ('finite', 3.0),
    'pixel_scale': ('finite', 0.25), 'output': ('path', 'photometry'),
    'subtract_list': ('path', 'remove.txt'), 'saturation': ('finite', 50000.0),
    'flux_units': ('text', 'auto'), 'exptime': ('finite', 60.0),
    'gain': ('finite', 1.0), 'ron': ('finite', DEFAULT_RON), 'no_deblend': ('flag', False),
    'hdu': ('hdu', 0), 'full': ('flag', False),
    'plot': ('flag', False), 'graphics': ('flag', False),
}


# Define the science defaults together with their accepted values and template comments.
SCIENCE = {
    'seeing': {
        'elongation': (1.3, 'elongation', 'Maximum major/minor ratio, or "auto" for the stellar locus without a fixed cap.'),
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
        'weight': ('cubic', 'isolation_weight', 'PSF training neighbor weight. Use "cubic" or "moffat" (beta = 2.5).'),
    },
    'psf': {
        'datamin': (None, 'finite', 'Minimum allowed pixel value above the sky in training stamps.'),
        'datamax': (DEFAULT_PSF_DATAMAX, 'datamax',
                    'Maximum sky-subtracted pixel value in PSF training stamps. '
                    'Use a number, a quoted percentage of saturation from "0%" to "100%", or "off".'),
        'stamp_fwhm': (2.0, 'positive', 'Training and rendering half-width multiplier.'),
        'stamp_padding_px': (1.0, 'nonnegative', 'Added half-width before rounding up to whole pixels.'),
        'background_target': ('constant', 'background', 'Residual sky for the target.'),
        'background_contaminant': ('constant', 'background', 'Residual sky for the contaminant.'),
        'background_standards': ('map', 'background', 'Residual sky for PSF calibration stars.'),
        'background_subtract_list': ('constant', 'background', 'Residual sky for listed sources.'),
        'fit_half_width_fwhm': (0.9, 'positive', 'Fit half-width multiplier for seeing above the fit-width transition.'),
        'fit_half_width_px': (3, 'positive', 'Fit half-width in pixels at or below fit_transition_px. Rounded up.'),
        'fit_transition_px': (3.0, 'positive', 'FWHM in pixels where the fit width switches to seeing units.'),
        'normalization_fwhm': (2.0, 'positive', 'Radius enclosing unit PSF flux in FWHM. Must fit inside the stamp.'),
        'flux_aperture_fwhm': (2.0, 'positive', 'Starting-flux circular aperture radius.'),
        'max_iters': (5, 'integer', 'Maximum ePSF construction iterations.'),
        'oversampling': (1, 'sampling', 'ePSF samples per image pixel per axis. Use 1, 2 or "auto".'),
        'initial_max_stars': (25, 'stars', 'Maximum cutouts for initial ePSF.'),
        'ranking': ('SN', 'ranking', 'Rank by integrated S/N ("SN"), rational ("R") or exponential ("E") score.'),
        'l_snr': (50., 'positive', 'S/N cap for R and E. Try E with 50 or 100. At 20 only morphology matters.'),
        'refined_max_stars': (25, 'stars', 'Maximum cutouts for refined ePSF.'),
    },
    'centering': {
        'target': ('com', 'centering', 'Position for target flux fit and apertures.'),
        'contaminant': ('com', 'centering', 'Position for contaminant fitting and subtraction.'),
        'target_cbox_fwhm': (1.5, 'positive', 'Full target centroid width in FWHM.'),
        'contaminant_cbox_fwhm': (1.5, 'positive', 'Full contaminant centroid width in FWHM.'),
        'refine_psf': (True, 'flag', 'Refine converged centroids during PSF fitting.'),
        'max_distance_fwhm': (3.0, 'positive', 'Beyond this radial shift, warn and fit at the input position.'),
        'target_cbox_px': (None, 'centering_box', 'Override target width in pixels (odd, at least 3).'),
        'contaminant_cbox_px': (None, 'centering_box', 'Override contaminant width in pixels (odd, at least 3).'),
        'maxshift_px': (1.0, 'nonnegative', 'Warn on larger shifts along either axis in pixels.'),
        'max_iters': (10, 'integer', 'Maximum centroid steps with a moving box.'),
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
    'centering': {'target_cbox_fwhm', 'contaminant_cbox_fwhm', 'refine_psf', 'max_distance_fwhm',
                  'target_cbox_px', 'contaminant_cbox_px', 'max_iters', 'maxshift_px'},
    'seeing': {'peak_sigma', 'min_stars', 'min_area'},
    'isolation': {'weight'},
    'psf': {'oversampling', 'refined_max_stars', 'stamp_fwhm', 'fit_half_width_px', 'fit_transition_px', 'max_iters'},
    'aperture': {'depth_fwhm', 'radii_px'},
    'calibration': {'min_width_px', 'psf_isolation_fwhm', 'aperture_isolation_fwhm'},
}


# Read a saturation percentage while keeping absolute pixel cutoffs numeric.
def datamax_percentage(value):
    if not isinstance(value, str) or not value.endswith('%'):
        return None
    try:
        percent = float(value[:-1])
    except ValueError:
        return None
    return percent if 0 <= percent <= 100 else None


# Normalize only exact whole floats for settings that require discrete counts or indices.
def _whole(value):
    return int(value) if type(value) is float and value.is_integer() else value


# Use strict type checks so boolean and nonfinite TOML values cannot become numeric settings.
def _validate(value, rule):
    number = type(value) in (float, int) and isfinite(value)
    if rule == 'flag':
        return type(value) is bool
    if rule == 'finite':
        return number
    if rule == 'datamax':
        return number or value == 'off' or datamax_percentage(value) is not None
    if rule in ('integer', 'stars'):
        return type(value) is int and value >= (3 if rule == 'stars' else 1)
    if rule == 'ranking':
        return value in ('SN', 'R', 'E')
    if rule == 'isolation_weight':
        return value in ('cubic', 'moffat')
    if rule == 'sampling':
        return value == 'auto' or _validate(value, 'integer')
    if rule == 'background':
        return value in ('map', 'constant', 'plane')
    if rule == 'centering':
        return value in ('psf', 'fixed', 'com', 'gaussian')
    if rule == 'centering_box':
        return type(value) is int and value >= 3 and value % 2 == 1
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
        # Accept the previous template's automatic settings and migrate shared widths.
        if section == 'centering':
            supplied = supplied.copy()
            for key, default in [('standards', 'psf'), ('subtract_list', 'com'), ('cbox_px', 'auto')]:
                if supplied.get(key) == default:
                    del supplied[key]
            for key in ('cbox_px', 'cbox_fwhm'):
                if key in supplied:
                    width = supplied.pop(key)
                    for role in ('target', 'contaminant'):
                        supplied.setdefault(f'{role}_{key}', width)
        # Normalize discrete inputs before validation without modifying the caller's table.
        values = {key: spec[0] for key, spec in fields.items()}
        for key, value in supplied.items():
            if key not in fields:
                raise PhotometryError(f'Unknown setting {section}.{key}')
            _, rule, description = fields[key]
            if rule in ('integer', 'stars', 'sampling', 'centering_box'):
                value = _whole(value)
            if not _validate(value, rule):
                detail = description if rule == 'datamax' else f'{rule} required'
                raise PhotometryError(f'Invalid value for {section}.{key}: {value!r} ({detail})')
            values[key] = tuple(value) if rule == 'radii' else value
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
        # Long CLI names use hyphens where the TOML keys use underscores.
        flag = '--' + key.replace('_', '-')
        rule, _ = RUN_OPTIONS[key]
        if rule == 'hdu':
            value = _whole(value)
        if rule == 'flag' and type(value) is bool:
            if value:
                arguments.append(flag)
        elif rule == 'coordinates' and isinstance(value, list):
            # Accept a single pair or the same ordered pair list used by repeated -c.
            pairs = [value] if len(value) == 2 and not isinstance(value[0], list) else value
            for pair in pairs:
                if not isinstance(pair, list) or len(pair) != 2 or any(type(item) not in (str, int, float) for item in pair):
                    raise PhotometryError('run.coordinates must give [RA, DEC] or a list of coordinate pairs')
                arguments.extend((flag, *map(str, pair)))
        elif rule in ('path', 'text') and isinstance(value, str) and value.strip():
            arguments.extend((flag, str(directory / value) if rule == 'path' else value))
        elif ((rule == 'hdu' and type(value) in (int, str))
              or (rule == 'finite' and _validate(value, rule))):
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
    examples = {'target_cbox_px': 9, 'contaminant_cbox_px': 9, 'datamin': -100.0, 'annulus_inner_fwhm': 5.5,
                'min_area': 5, 'aperture_isolation_fwhm': 4.0, 'min_mag': 15.0,
                'max_mag': 21.0, 'max_catalog_error': 0.1, 'match_arcsec': 1.0}
    for section, fields in SCIENCE.items():
        lines.extend(('', f'[{section}]'))
        if section == 'psf':
            lines.append('# Background: "map" alone, or add a fitted "constant" or "plane" per group.')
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
