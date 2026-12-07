"""Detect sources and save a catalog from a two-dimensional FITS image."""
from __future__ import annotations

# Use the same image background and segmentation as the photometry pipeline.
import argparse
from pathlib import Path
import sys

import numpy as np

from .reporting import quantity
from . import PhotometryError, __version__
from .cli import DEFAULT_FWHM_ARCSEC, check_outputs, image_stem
from .fits_io import celestial_wcs, pixel_geometry, read_quality_image, write_map
from .sources import detect
from .stat_cli import analyze_image


# Read an image, estimate the sky, detect sources, and save the requested products.
def main(argv=None):
    # Validate selection settings and require distinct destinations for each product.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-i', '--image', type=Path, required=True, help='input FITS image')
    parser.add_argument('--hdu', help='science HDU index or extension name')
    parser.add_argument('-f', '--fwhm', type=float, help='seeing FWHM in pixels')
    parser.add_argument('-t', '--threshold', type=float, default=1.5, help='threshold in filtered sky RMS units')
    parser.add_argument('--min-area', type=int, help='minimum number of connected pixels per detection')
    parser.add_argument('--no-deblend', action='store_false', dest='deblend', help='disable watershed deblending')
    parser.add_argument('-o', '--output', type=Path, help='catalog path (default: IMAGE_sources.ecsv)')
    parser.add_argument('--segmentation-output', type=Path, help='save the source labels as a FITS image')
    parser.add_argument('--background-output', type=Path, help='save the background model as a FITS image')
    parser.add_argument('-v', '--version', action='version', version=f'dodetect {__version__}')
    args = parser.parse_args(argv)
    if not np.isfinite(args.threshold) or args.threshold <= 0:
        parser.error('--threshold must be finite and positive')
    if args.fwhm is not None and not (np.isfinite(args.fwhm) and args.fwhm > 0):
        parser.error('--fwhm must be finite and positive')
    if args.min_area is not None and args.min_area < 1:
        parser.error('--min-area must be a positive integer')
    output = args.output or Path(f'{image_stem(args.image)}_sources.ecsv')

    # Check the destinations before spending time detecting sources.
    try:
        try:
            check_outputs(output, args.segmentation_output, args.background_output)
        except PhotometryError:
            parser.error('output, segmentation and background paths must be distinct')

        # Detect on the sky-subtracted image, with an explicit or inferred seeing scale.
        image = read_quality_image(args.image, args.hdu)
        stats = analyze_image(image.data, image.valid)
        wcs = celestial_wcs(image.header)
        scale, scale_source = pixel_geometry(wcs, (image.header, image.primary_header))
        fwhm = DEFAULT_FWHM_ARCSEC / scale if args.fwhm is None else args.fwhm
        width_source = 'assumed 1 arcsec' if args.fwhm is None else 'supplied'
        print(f'Pixel scale: {quantity(scale)} arcsec/px ({scale_source}); FWHM: {quantity(fwhm)} px ({width_source})')
        print(f'Mean: {quantity(stats.mean)}; median: {quantity(stats.median)}; sigma-clipped sky RMS: {quantity(stats.sky_rms)}')
        sources, labels = detect(image.data - stats.background, image.valid, fwhm,
                                 threshold=args.threshold, min_area=args.min_area,
                                 deblend=args.deblend, report=print)

        # Publish one-based FITS centers for direct use with aperture photometry tools.
        sources['x'] += 1
        sources['y'] += 1
        sources.rename_columns(('width', 'flux', 'segment_area_px2'), ('fwhm_px', 'segment_flux', 'area_px2'))
        sources = sources['id', 'x', 'y', 'fwhm_px', 'elongation', 'area_px2', 'segment_flux']

        # Add sky coordinates when available and record the pixel origin and detection settings.
        if wcs is not None:
            sky = wcs.pixel_to_world(sources['x'] - 1, sources['y'] - 1).icrs
            sources['ra_deg'] = sky.ra.deg
            sources['dec_deg'] = sky.dec.deg
        sources.meta.update({'pixel_origin': 1, 'fwhm_px': float(fwhm), 'pixel_scale_arcsec': scale,
                             'sky_rms': stats.sky_rms, 'threshold_sigma': args.threshold, 'deblended': args.deblend,
                             'input_unit': str(image.header.get('BUNIT', image.primary_header.get('BUNIT', '')))})
        sources.write(output, format='ascii.ecsv')
        if args.segmentation_output is not None:
            labels_header = image.header.copy()
            labels_header.pop('BUNIT', None)
            write_map(args.segmentation_output, np.asarray(labels, dtype=np.int32), labels_header)
        if args.background_output is not None:
            write_map(args.background_output, stats.background.astype(np.float32), image.header)
    except (OSError, ValueError, KeyError, IndexError, ImportError) as error:
        print(f'dodetect: {error}', file=sys.stderr)
        return 1
    print(f'Saved {len(sources)} sources to {output}')
    return 0


# Run only when invoked directly.
if __name__ == '__main__':
    raise SystemExit(main())
