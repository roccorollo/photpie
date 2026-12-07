"""Sky estimation and source detection shared by all image passes."""
from __future__ import annotations

# Use the same masked image conventions for seeing and photometric detections.
import numpy as np
from astropy.convolution import Gaussian2DKernel, convolve
from astropy.stats import sigma_clipped_stats
from astropy.table import Table
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import SourceCatalog, deblend_sources, detect_sources
from scipy.spatial import cKDTree

from .reporting import quantity
from . import PhotometryError

# Background box size in pixels, reduced on small images.
BACKGROUND_BOX_SIZE = 256


# Estimate the sky map and clipped residual noise on the supplied pixel mask.
def estimate_background(image, valid):
    if not valid.any():
        raise PhotometryError('The science image has no valid pixels')
    # Use smooth sky meshes where the image supports them.
    if min(image.shape) >= 24 and valid.sum() >= 100:
        try:
            model = Background2D(image, box_size=min(BACKGROUND_BOX_SIZE, max(16, min(image.shape)//4)),
                                 filter_size=(3, 3), mask=~valid, bkg_estimator=MedianBackground())
            level = model.background
            _, _, sigma = sigma_clipped_stats(image[valid] - level[valid], sigma=3)
            return level, float(sigma), 'mesh median'
        except (ValueError, TypeError):
            pass
    # Fall back to the clipped global sky for small images or failed meshes.
    _, median, sigma = sigma_clipped_stats(image[valid], sigma=3)
    return np.full(image.shape, median), float(sigma), 'global clipped median'


# Subtract the local sky and require sufficient pixels and noise for source analysis.
def source_image(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    valid = np.isfinite(image)
    if min(image.shape) < 24 or valid.sum() < 100:
        raise PhotometryError("Image too small or contains too few finite pixels")
    level, sigma, _ = estimate_background(image, valid)
    if not np.isfinite(sigma) or sigma <= 0:
        raise PhotometryError("Cannot estimate positive image noise")
    return np.where(valid, image - level, 0.0), valid, sigma, level


# Share the segmentation and catalog construction across seeing and photometric detections.
def segment_catalog(data, valid, threshold, area, *, detection=None, deblend=False):
    filtered = data if detection is None else detection
    segments = detect_sources(filtered, threshold, area, mask=~valid)
    if segments is None:
        return None, None
    if deblend:
        segments = deblend_sources(filtered, segments, area, nlevels=32, contrast=.005, progress_bar=False)
    return segments, SourceCatalog(data, segments, convolved_data=detection, mask=~valid)


# Make a source table and footprint map from a sky-subtracted image.
def detect(data, valid, fwhm, *, threshold=1.5, min_area=None, deblend=True, report=None):
    # Filter only the detection image and estimate its clipped pixel scatter.
    kernel = Gaussian2DKernel(np.clip(fwhm / 5, .65, 2.0))
    filtered = convolve(np.where(valid, data, 0), kernel, boundary='extend')
    _, _, scatter = sigma_clipped_stats(filtered[valid], sigma=3)
    if not np.isfinite(scatter) or scatter <= 0:
        raise PhotometryError('Cannot estimate the filtered background scatter')
    area = max(3, round((fwhm / 4 + 1)**2)) if min_area is None else min_area
    if report is not None:
        mode = 'on' if deblend else 'off'
        report(f'Detection: threshold {threshold:g}x filtered RMS ({quantity(threshold * scatter)} input units); '
               f'minimum area {area} px; deblending {mode}.')
    segments, catalog = segment_catalog(data, valid, threshold * scatter, area,
                                        detection=filtered, deblend=deblend)
    if catalog is None:
        empty = Table(names=('id', 'x', 'y', 'width', 'elongation', 'flux', 'segment_area_px2'),
                      dtype=(int, *([float] * 6)))
        return empty, np.zeros(data.shape, dtype=np.int32)

    xy = np.asarray(catalog.centroid)
    sources = Table([catalog.labels, xy[:, 0], xy[:, 1], catalog.fwhm.value,
                     np.asarray(catalog.elongation), catalog.segment_flux, catalog.area.value],
                    names=('id', 'x', 'y', 'width', 'elongation', 'flux', 'segment_area_px2'))
    return sources[np.isfinite(xy).all(axis=1)], segments.data


# Find the nearest other detection, optionally considering only selected neighbors.
def nearest_neighbor_distance(xy, neighbors=None):
    if neighbors is None:
        return cKDTree(xy).query(xy, k=2)[0][:, 1]
    # A source in the neighbor tree finds itself first. Others use the first match.
    distances = cKDTree(xy[neighbors]).query(xy, k=2)[0]
    return np.where(neighbors, distances[:, 1], distances[:, 0])


# Use local peak significance to keep background fragments out of PSF fits.
def significant_peaks(xy, data, mask, error, threshold=4):
    x, y = np.rint(xy).astype(int).T
    ny, nx = data.shape
    inside = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
    xx, yy = x[inside], y[inside]
    inside[inside] = ~mask[yy, xx] & (data[yy, xx] >= threshold * error[yy, xx])
    return inside


# Return zero-based positions in the shape used by fitters and matchers.
def positions(sources):
    return np.column_stack((sources['x'], sources['y']))


# Combine catalog passes while preserving the original positions of already known sources.
def merge_positions(original, additional, radius):
    if not len(original):
        return additional
    if not len(additional):
        return original
    distances, _ = cKDTree(original).query(additional)
    return np.vstack((original, additional[distances > radius]))
