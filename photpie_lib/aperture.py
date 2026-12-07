"""Fixed-aperture fluxes, local sky estimates, and magnitude conversions."""
from __future__ import annotations

# Use exact fractional aperture weights and a clipped local sky.
import numpy as np
from astropy.stats import sigma_clip
from astropy.table import Table
from photutils.aperture import CircularAnnulus, CircularAperture

# Magnitude error factor from the derivative of the Pogson relation.
MAG_FACTOR = 2.5 / np.log(10.0)


# Return calibrated magnitudes and linear-propagation errors for positive fluxes.
def magnitudes(flux, error, zeropoint, divisor=1.0):
    flux, error = np.broadcast_arrays(np.asarray(flux, float), np.asarray(error, float))
    valid = np.isfinite(flux) & (flux > 0)
    rate = np.divide(flux, divisor, where=valid, out=np.ones_like(flux))
    mag = np.where(valid, zeropoint - 2.5 * np.log10(rate), np.nan)
    mag_error = np.divide(MAG_FACTOR * error, flux, where=valid, out=np.full_like(flux, np.nan))
    return mag, mag_error


# Measure the clipped sky in one annulus, optionally excluding other sources.
def _sky(data, mask, position, annulus, sky_mask):
    aperture = CircularAnnulus(position, *annulus).to_mask(method='center')
    large, small = aperture.get_overlap_slices(data.shape)
    if large is None:
        return np.nan, np.nan, np.nan
    good = (aperture.data[small] > 0) & ~mask[large]
    if sky_mask is not None:
        good &= ~sky_mask[large]
    sky = sigma_clip(data[large][good], sigma=3, maxiters=5).compressed()
    if len(sky) < 20:
        return np.nan, np.nan, np.nan
    # Approximate the variance of a sample median for near-Gaussian sky noise.
    pixel_variance = float(np.var(sky, ddof=1))
    return float(np.median(sky)), np.pi / 2 * pixel_variance / len(sky), pixel_variance


# Measure one aperture only when all its contributing pixels are available.
def _aperture_values(data, mask, variance, position, radius, sky, sky_variance):
    aperture = CircularAperture(position, radius).to_mask(method='exact')
    large, small = aperture.get_overlap_slices(data.shape)
    if large is None or not np.isfinite(sky):
        return np.nan, np.nan, np.nan, np.nan
    weights = aperture.data[small]
    active = weights > 0
    area = np.sum(weights)
    if not np.isclose(area, np.pi * radius**2) or np.any(mask[large][active]):
        return np.nan, np.nan, np.nan, np.nan
    # Use the same pixels and fractional weights for the sum, net flux, and error.
    weights = weights[active]
    pixels = data[large][active]
    aperture_sum = np.sum(weights * pixels)
    flux = np.sum(weights * (pixels - sky))
    pixel_variance = variance if np.ndim(variance) == 0 else variance[large][active]
    error = np.sqrt(np.sum(weights**2 * pixel_variance) + area**2 * sky_variance)
    return float(flux), float(error), float(area), float(aperture_sum)


# Use one sky estimate per position across every requested circular aperture.
def measure(data, mask, variance, positions, radii, annulus, *, sky_mask=None):
    rows = []
    for index, position in enumerate(positions):
        # Use the per-pixel uncertainty plane, or estimate variance from this annulus.
        sky, sky_variance, pixel_variance = _sky(data, mask, position, annulus, sky_mask)
        local_variance = pixel_variance if variance is None else variance
        for radius in radii:
            flux, error, area, aperture_sum = _aperture_values(
                data, mask, local_variance, position, radius, sky, sky_variance)
            rows.append((index, *position, radius, area, sky, aperture_sum, flux, error))
    return Table(rows=rows or None, names=('source', 'x', 'y', 'radius_px', 'area_px2', 'sky',
                                  'aperture_sum', 'flux', 'flux_err'), dtype=(int, *([float] * 8)))
