"""Measure the stellar FWHM and optionally save a two-panel diagnostic."""
from __future__ import annotations

# Keep SExtractor matching and plotting outside the shared profile fitter.
import argparse
from functools import partial
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from astropy.io import ascii
from scipy.spatial import cKDTree

from .reporting import quantity
from . import PhotometryError, __version__
from .cli import image_stem
from .fits_io import read_image
from .fwhm import MIN_SOURCE_FWHM, SourceAnalysis, StellarProfiles, measure_profiles

# Match catalog positions within two native image pixels.
CATALOG_MATCH_RADIUS_PX = 2.0


# Read an optional SExtractor ASCII_HEAD catalog and compute its quality selection.
def _catalog_selection(
    path: Path, class_star_min: float | None, mag_error_max: float | None, mag_error_column: str
) -> tuple[np.ndarray, np.ndarray]:
    # Validate scalar columns before using them as positions or selection measurements.
    table = ascii.read(path, format='sextractor', guess=False)
    names = ['X_IMAGE', 'Y_IMAGE']
    if 'FWHM_IMAGE' in table.colnames:
        names.append('FWHM_IMAGE')
    if class_star_min is not None:
        names.append('CLASS_STAR')
    if mag_error_max is not None:
        names.append(mag_error_column)
    values = {}
    for name in names:
        if name not in table.colnames or table[name].ndim != 1:
            raise PhotometryError(f'Catalog must contain a scalar {name} column')
        values[name] = np.ma.asarray(table[name], dtype=float).filled(np.nan)

    # Convert the FITS pixel origin to the array convention and retain failed rows for matching.
    positions = np.column_stack((values['X_IMAGE'], values['Y_IMAGE'])) - 1
    finite_positions = np.isfinite(positions).all(axis=1)
    if not finite_positions.any():
        raise PhotometryError('Catalog has no finite image positions')
    accepted = finite_positions.copy()
    # Apply the same strict lower bound to the measured SExtractor width when available.
    if 'FWHM_IMAGE' in values:
        widths = values['FWHM_IMAGE']
        accepted &= np.isfinite(widths) & (widths > MIN_SOURCE_FWHM)
    if class_star_min is not None:
        scores = values['CLASS_STAR']
        accepted &= (scores >= class_star_min) & (scores <= 1)
    if mag_error_max is not None:
        errors = values[mag_error_column]
        accepted &= (errors >= 0) & (errors <= mag_error_max)
    return positions[finite_positions], accepted[finite_positions]


# Associate measurements to reciprocal nearest neighbors within two original pixels.
def _catalog_mask(analysis: SourceAnalysis,
                  catalog: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    positions, accepted = catalog
    original = analysis.positions
    distances, index = cKDTree(positions).query(original)
    _, reverse = cKDTree(original).query(positions)
    return (distances <= CATALOG_MATCH_RADIUS_PX) & (reverse[index] == np.arange(len(original))) & accepted[index]


# Render and save the two-panel diagnostic next to the input image.
def _plot_measurement(image: Path, profiles: StellarProfiles, fwhm: float, overwrite: bool) -> Path:
    # Use the noninteractive Agg canvas so plotting works without a desktop session.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    output = image.with_name(f'{image_stem(image)}_fwhm.png')
    if not overwrite and output.exists():
        raise PhotometryError(f'Plot already exists: {output}; supply --overwrite to replace it')

    # Plot the distribution and the brightness dependence for the same accepted profiles.
    figure = Figure(figsize=(10, 4), layout='constrained')
    FigureCanvasAgg(figure)
    distribution, magnitude = figure.subplots(1, 2)
    distribution.hist(profiles.widths, bins='auto', color='#39698a')
    distribution.axvline(fwhm, color='#8b3e2f', linestyle='--', label='Median')
    distribution.set(xlabel='FWHM (px)', ylabel='Stars')
    distribution.legend()
    magnitude.scatter(-2.5 * np.log10(profiles.fluxes), profiles.widths, s=12, color='#39698a', alpha=.7)
    magnitude.axhline(fwhm, color='#8b3e2f', linestyle='--')
    magnitude.set(xlabel='Instrumental magnitude', ylabel='FWHM (px)')
    figure.suptitle(f'Fitted stellar widths ({len(profiles.widths)} stars)')

    # Render before opening the destination and preserve an existing plot by default.
    buffer = BytesIO()
    figure.savefig(buffer, format='png', dpi=150)
    with output.open('wb' if overwrite else 'xb') as stream:
        stream.write(buffer.getbuffer())
    return output


# Parse, measure, and report pixel and angular widths with one optional diagnostic.
def main(argv: list[str] | None = None) -> int:
    # Provide explicit image, quality-selection, and display options.
    parser = argparse.ArgumentParser(description='Measure the stellar FWHM in a FITS image.')
    parser.add_argument('-i', '--image', type=Path, required=True, help='FITS image to read')
    parser.add_argument('--hdu', metavar='INDEX_OR_NAME', help='2-D image HDU (zero-based index or EXTNAME)')
    parser.add_argument('-ps', '--pixel-scale', type=float, metavar='ARCSEC_PER_PIXEL', help='override the FITS scale')
    parser.add_argument('-c', '--catalog', type=Path, metavar='CATALOG', help='SExtractor ASCII_HEAD catalog of the same image')
    parser.add_argument('-cs', '--class-star-min', type=float, metavar='MIN', help='minimum catalog CLASS_STAR')
    parser.add_argument('--mag-error-max', type=float, metavar='MAX', help='maximum catalog magnitude error')
    parser.add_argument('--mag-error-column', default='MAGERR_AUTO',
                        help='catalog magnitude error column (default: MAGERR_AUTO)')
    parser.add_argument('-p', '--plot', action='store_true', help='save the FWHM diagnostic PNG')
    parser.add_argument('-o', '--overwrite', action='store_true', help='allow replacement of an existing PNG')
    parser.add_argument('-v', '--version', action='version', version=f'getfwhm {__version__}')
    args = parser.parse_args(argv)

    # Check settings before reading any science data.
    if args.pixel_scale is not None and not (np.isfinite(args.pixel_scale) and args.pixel_scale > 0):
        parser.error('--pixel-scale must be finite and positive')
    if args.class_star_min is not None and not 0 <= args.class_star_min <= 1:
        parser.error('--class-star-min must be between 0 and 1')
    if args.mag_error_max is not None and not (np.isfinite(args.mag_error_max) and args.mag_error_max >= 0):
        parser.error('--mag-error-max must be finite and nonnegative')
    if args.catalog is None and (args.class_star_min is not None or args.mag_error_max is not None):
        parser.error('catalog quality cuts require --catalog')

    # Run the same measurement with or without the optional empirical catalog selection.
    try:
        frame = read_image(args.image, args.hdu, pixel_scale=args.pixel_scale,
                           require_wcs=False, require_exposure=False)
        if frame.scale_source == 'assumed':
            raise PhotometryError('No usable angular pixel scale in the FITS header; supply --pixel-scale')
        image = np.where(frame.mask, np.nan, frame.data)
        scale = frame.scale
        selection = None
        if args.catalog is not None:
            catalog = _catalog_selection(args.catalog, args.class_star_min, args.mag_error_max,
                                         args.mag_error_column)
            selection = partial(_catalog_mask, catalog=catalog)
        profiles = measure_profiles(image, selection=selection)
        fwhm, scatter = profiles.seeing()
        output = _plot_measurement(args.image, profiles, fwhm, args.overwrite) if args.plot else None
    except (OSError, ValueError, KeyError, IndexError, ImportError) as error:
        print(f'{parser.prog}: {error}', file=sys.stderr)
        return 1

    # Match the user-facing pixel and angular summaries, with population scatter in both units.
    print(f'Used {len(profiles.widths)} stars')
    print(f'FWHM in pixels is {quantity(fwhm, scatter)} +- {quantity(scatter, scatter)}')
    print(f'Pixel scale is {quantity(scale)} arcsec/pixel')
    scatter_arcsec = scatter * scale
    print(f'FWHM in arcsec is {quantity(fwhm * scale, scatter_arcsec)} '
          f'+- {quantity(scatter_arcsec, scatter_arcsec)}')
    if output is not None:
        print(f'Saved {output}')
    return 0


# Run the CLI only when the standalone file is called directly.
if __name__ == '__main__':
    raise SystemExit(main())
