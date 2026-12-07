"""Measure image statistics and estimate the sky background of a 2-D FITS image."""
from __future__ import annotations

# Use the same sky estimation approach as the photometry pipeline.
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from astropy.stats import sigma_clip

from .reporting import quantity
from . import __version__
from .fits_io import read_quality_image, write_map
from .sources import estimate_background

# Set the histogram mode and optional raw image clipping conventions.
MODE_BIN_SIGMA = .1
IMAGE_CLIP_SIGMA = 3.0


# Keep the raw image statistics distinct from the estimated background and sky noise.
@dataclass
class ImageStatistics:
    mean: float
    median: float
    sky_rms: float
    background: np.ndarray
    method: str


# Estimate a mesh background and measure clipped sky RMS after subtracting it.
def analyze_image(data, valid):
    # Compute the arithmetic mean and median on the unmodified valid pixels.
    values = data[valid]
    if not values.size:
        raise ValueError('The science image has no valid pixels')
    mean, median = float(np.mean(values)), float(np.median(values))

    # Measure sky noise using the same mesh and clipping as source detection.
    background, rms, method = estimate_background(data, valid)
    if not np.isfinite(rms):
        raise ValueError('Could not estimate the sigma-clipped sky RMS')
    return ImageStatistics(mean, median, rms, background, method)


# Summarize the valid pixel range and estimate the mode from the most populated bin.
def _distribution(values):
    minimum, maximum = float(np.min(values)), float(np.max(values))
    deviation = float(np.std(values, ddof=1)) if values.size > 1 else np.nan
    if minimum == maximum:
        return minimum, maximum, minimum, deviation

    # Use bins approximately 0.1 sample standard deviations wide.
    # The median in the peak bin estimates its typical pixel value.
    bins = max(1, int(np.ceil((maximum - minimum) / (MODE_BIN_SIGMA * deviation))))
    counts, edges = np.histogram(values, bins=bins, range=(minimum, maximum))
    peak = int(np.argmax(counts))
    in_peak = (values >= edges[peak]) & (values <= edges[peak + 1] if peak == bins - 1
                                         else values < edges[peak + 1])
    mode = float(np.median(values[in_peak]))
    return minimum, maximum, mode, deviation


# Compute standardized central moments for the optional shape diagnostics.
def _moments(values, mean):
    # Constant distributions and samples too small for both measures are undefined.
    if values.size < 4:
        return np.nan, np.nan
    offsets = values - mean
    variance = np.mean(offsets**2)
    if variance <= 0 or not np.isfinite(variance):
        return np.nan, np.nan
    standardized = offsets / np.sqrt(variance)
    squared = standardized**2
    return float(np.mean(standardized * squared)), float(np.mean(squared**2) - 3)


# Use the same distribution and moment formulas for the raw and clipped reports.
def _report_distribution(values, mean, median, *, prefix='', moments=False):
    minimum, maximum, mode, deviation = _distribution(values)
    print(f'{prefix}Mean: {quantity(mean)}')
    print(f'{prefix}Median: {quantity(median)}')
    print(f'{prefix}Min: {quantity(minimum)}')
    print(f'{prefix}Max: {quantity(maximum)}')
    print(f'{prefix}Mode: {quantity(mode)}')
    print(f'{prefix}Std dev: {quantity(deviation)}')
    if moments:
        skewness, kurtosis = _moments(values, mean)
        print(f'{prefix}Skewness: {quantity(skewness)}')
        print(f'{prefix}Excess kurtosis: {quantity(kurtosis)}')


# Report the image statistics and optionally save its background model.
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-i', '--image', type=Path, required=True, help='input FITS image')
    parser.add_argument('--hdu', help='science HDU index or extension name')
    parser.add_argument('-o', '--output', type=Path, help='save the background map as a new FITS image')
    parser.add_argument('--moments', action='store_true', help='report skewness and excess kurtosis')
    parser.add_argument('--nclip', type=int, default=0, metavar='CYCLES',
                        help=f'also report image statistics after up to CYCLES of {IMAGE_CLIP_SIGMA:g}-sigma clipping')
    parser.add_argument('-v', '--version', action='version', version=f'dostat {__version__}')
    args = parser.parse_args(argv)
    if args.nclip < 0:
        parser.error('--nclip must be zero or a positive integer')
    try:
        # Keep the optional output on the same pixel grid as the science image.
        image = read_quality_image(args.image, args.hdu)
        stats = analyze_image(image.data, image.valid)
        values = image.data[image.valid]
        if args.output is not None:
            write_map(args.output, stats.background.astype(np.float32), image.header)
    except (OSError, ValueError, KeyError, IndexError) as error:
        print(f'dostat: {error}', file=sys.stderr)
        return 1

    # Label the raw image summaries and the fitted-sky diagnostics separately.
    print(f'Valid pixels: {values.size} / {image.data.size}')
    _report_distribution(values, stats.mean, stats.median, moments=args.moments)

    # Clip only the optional distribution report. The fitted sky has its own estimator.
    if args.nclip:
        clipped = sigma_clip(values, sigma=IMAGE_CLIP_SIGMA, maxiters=args.nclip,
                             cenfunc='median', stdfunc='std').compressed()
        print(f'Clipped valid pixels: {clipped.size} / {values.size} '
              f'(up to {args.nclip} cycles at {IMAGE_CLIP_SIGMA:g} sigma)')
        if clipped.size:
            _report_distribution(clipped, np.mean(clipped), np.median(clipped),
                                 prefix='Clipped ', moments=args.moments)
    print(f'Background median: {quantity(np.median(stats.background[image.valid]))} ({stats.method})')
    print(f'Sigma-clipped sky RMS: {quantity(stats.sky_rms)}')
    if args.output is not None:
        print(f'Saved {args.output}')
    return 0


# Run the standalone command as a Python module.
if __name__ == '__main__':
    raise SystemExit(main())
