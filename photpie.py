#!/usr/bin/env python3
# SPDX-License-Identifier: MIT

"""PSF photometry, aperture photometry, and photometric calibration.

Author: Andrea Rossi, with the assistance of ChatGPT.
"""
from __future__ import annotations

# Keep CLI parsing light enough to run help and version without the science imports.
import argparse
from math import isfinite
from pathlib import Path
import sys

from photpie_lib import __version__, config
from photpie_lib.cli import (coordinate_arguments, detection_options, exposure_option, flux_units_option,
                           fwhm_option, hdu_option, image_stem, pixel_scale_option, saturation_option)
from photpie_lib.reporting import SUMMARY_ERRORS, TARGET_ERRORS, display_table

# Recognize stage commands while preserving the original option-based invocation.
STAGES = ('limits', 'calibrate', 'psf', 'inject')


# Share the default folder name between help and the full pipeline.
DEFAULT_OUTPUT = 'photpie_{image}'


# Describe effective run defaults without changing argparse's suppressed defaults.
class RunHelpFormatter(argparse.HelpFormatter):
    # Show useful values and metadata fallbacks for the main command.
    defaults = {
        'zeropoint': str(config.DEFAULT_ZEROPOINT),
        'catalog_filter': 'FITS filter',
        'fwhm': 'measured from image',
        'elongation': str(config.DEFAULTS.seeing.elongation),
        'pixel_scale': 'FITS WCS',
        'output': DEFAULT_OUTPUT.format(image='IMAGE'),
        'saturation': 'FITS SATURATE, if present',
        'flux_units': 'auto from FITS BUNIT',
        'exptime': 'FITS EXPTIME',
        'gain': 'FITS gain for counts, if present',
        'ron': f'FITS value for counts, else {config.DEFAULT_RON} electrons',
        'hdu': 'auto if one science HDU',
    }

    # Leave required inputs and opt-in flags free of default labels.
    def _get_help_string(self, action):
        help_text = super()._get_help_string(action)
        default = self.defaults.get(action.dest)
        return help_text if default is None else f'{help_text} [{default}]'


# Keep the CLI and the scientific implementation independently callable.
def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] in STAGES:
        from photpie_lib.stage_cli import main as stage_main
        return stage_main(arguments[0], arguments[1:])

    # The full pipeline remains the default CLI.
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', 1)[0], argument_default=argparse.SUPPRESS,
                                     formatter_class=RunHelpFormatter,
                                     epilog='Available stages: limits, calibrate, psf, inject. '
                                            'Run photpie STAGE --help for stage options.')
    parser.add_argument('-i', '--image', type=Path, help='science FITS image')
    parser.add_argument('-z', '--zeropoint', type=float, help='starting zeropoint for flux rates')
    parser.add_argument('-c', '--coordinates', '--source', dest='source', action='append', nargs=2,
                        metavar=('RA', 'DEC'),
                        help='target, or contaminant then target when supplied twice')
    # Accept either a local standards table or an automatic catalog for the image.
    standards = parser.add_mutually_exclusive_group()
    standards.add_argument('-s', '--standards', type=Path, help='RA DEC mag mag_err table')
    standards.add_argument('-gc', '--getcat', action='store_true',
                           help='download standards with get_cat.py on PATH')
    parser.add_argument('--catalog-filter', metavar='BAND', help='override the FITS filter for --getcat')
    # List measurement and output controls before the more specialized image settings.
    fwhm_option(parser)
    parser.add_argument('-e', '--elongation', type=config.elongation_argument, metavar='MAX_OR_AUTO',
                        help='seeing major/minor axis ratio cutoff or auto')
    pixel_scale_option(parser)
    parser.add_argument('-o', '--output', type=Path, help='new output directory')
    parser.add_argument('-p', '--plot', action='store_true', help='save the diagnostic and selection PNGs')
    parser.add_argument('-g', '--graphics', action='store_true',
                        help='save both PNGs and open the combined diagnostic in the system viewer')
    parser.add_argument('--subtract-list', type=Path, help='optional RA DEC stars to remove before target fitting')
    saturation_option(parser)
    flux_units_option(parser, default=argparse.SUPPRESS)
    exposure_option(parser)
    detection_options(parser)
    hdu_option(parser)
    parser.add_argument('--full', action='store_true', help='save the summary, detections and other diagnostic files')
    parser.add_argument('--config', nargs='?', const=True, metavar='FILE|full',
                        help='read TOML settings, or create photpie.toml with bare --config or --config full')
    parser.add_argument('-v', '--version', action='version', version=f'photpie {__version__}')

    # Apply explicit CLI values last, replacing a configured catalog choice or coordinate list as a unit.
    cli = vars(parser.parse_args(coordinate_arguments(arguments)))
    config_path = cli.pop('config', None)
    file_args = {}
    settings = config.settings()
    try:
        if config_path is True or config_path == 'full':
            if cli:
                parser.error('use --config or --config full by itself to create photpie.toml')
            config.write_template(full=config_path == 'full')
            print('Saved photpie.toml')
            return 0
        if config_path is not None:
            tokens, settings = config.load(Path(config_path))
            file_args = vars(parser.parse_args(coordinate_arguments(tokens)))
    except (OSError, ValueError, ImportError) as error:
        print(f'photpie: {error}', file=sys.stderr)
        return 1
    if 'standards' in cli or 'getcat' in cli:
        file_args.pop('standards', None)
        file_args.pop('getcat', None)
        if 'standards' in cli:
            file_args.pop('catalog_filter', None)
    defaults = dict.fromkeys(('image', 'source', 'standards', 'catalog_filter', 'fwhm',
                              'pixel_scale', 'output', 'subtract_list', 'saturation', 'exptime',
                              'gain', 'ron', 'hdu'))
    defaults.update(zeropoint=config.DEFAULT_ZEROPOINT, flux_units='auto', deblend=True, full=False, getcat=False,
                    plot=False, graphics=False)
    args = argparse.Namespace(**{**defaults, **file_args, **cli})

    # Validate required run settings after merging the two sources.
    if args.image is None or args.source is None:
        parser.error('supply image and coordinates by command line or [run]')
    if args.standards is None and not args.getcat:
        parser.error('supply --standards or --getcat by command line or [run]')
    if len(args.source) not in (1, 2):
        parser.error('supply one target or a contaminant followed by a target')
    if not isfinite(args.zeropoint):
        parser.error('zeropoint must be finite')
    if args.catalog_filter is not None and not args.getcat:
        parser.error('--catalog-filter requires --getcat')
    if hasattr(args, 'elongation'):
        settings.seeing.elongation = args.elongation
    args.settings = settings
    args.source = [tuple(value.strip() for value in pair) for pair in args.source]
    args.plot = args.plot or args.graphics
    if args.output is None:
        args.output = Path(DEFAULT_OUTPUT.format(image=image_stem(args.image)))

    # Print the science tables and leave the full machine-readable results in the output directory.
    try:
        from photpie_lib.pipeline import run
        summary, target, limits, output = run(args, report=lambda message: print(message, file=sys.stderr, flush=True))
    except (OSError, ValueError, ImportError) as error:
        print(f'photpie: {error}', file=sys.stderr)
        return 1
    # Open only the newly published combined figure, keeping viewer failures independent of photometry.
    if args.graphics:
        from photpie_lib.diagnostic import FILENAME, open_viewer
        open_viewer(output / FILENAME, lambda message: print(message, file=sys.stderr))
    # Separate the summary, target measurements, and limiting magnitudes.
    print()
    display_table(summary, ['fwhm_px', 'psf_pass', 'starting_zp', 'fitted_zp', 'fitted_zp_err',
                            'standards_used', 'aperture_fitted_zp', 'aperture_fitted_zp_err',
                            'aperture_standards_used', 'residual_rms_mag', 'reduced_chi2'],
                  SUMMARY_ERRORS).pprint(max_width=-1)
    target_display = display_table(target, ['method', 'radius_px', 'area_px2', 'sky', 'aperture_sum', 'flux',
                                            'mag_input', 'mag_err', 'mag_apcor', 'mag_calibrated',
                                            'mag_calibrated_aperture'], TARGET_ERRORS)
    flux_label = 'flux_rate' if target.meta['flux_units'] == 'rate' else 'flux_counts'
    target_display.rename_column('flux', flux_label)
    print()
    target_display.pprint(max_width=-1, max_lines=-1)
    print()
    display_table(limits, ['snr', 'mag_error', 'catalog_mag_apcor', 'local_mag_apcor'],
                  {'mag_error': 'mag_error'}).pprint(max_width=-1)
    print()
    print(f'Saved {output}')
    return 0


# Run only when the file is invoked directly.
if __name__ == '__main__':
    raise SystemExit(main())
