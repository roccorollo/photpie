"""Catalog-based depth and local target limiting fluxes."""
from __future__ import annotations

# Reuse the science aperture measurement and the propagated magnitude error.
import numpy as np
from astropy.stats import mad_std, sigma_clip
from astropy.table import Table

from .aperture import MAG_FACTOR, magnitudes, measure

# Report flux S/N and the corresponding linear-propagation magnitude error.
LEVELS = np.array([3., 5., 10.])


# Build the monotonic trend used for both depth crossings and the diagnostic plot.
def _catalog_trend(magnitude, error):
    valid = np.isfinite(magnitude) & np.isfinite(error) & (error > 0)
    order = np.flatnonzero(valid)[np.argsort(magnitude[valid])]
    if len(order) < 10:
        return np.empty(0), np.empty(0)
    bins = np.array_split(order, min(10, len(order) // 5))
    x = np.asarray([np.median(magnitude[group]) for group in bins])
    y = np.maximum.accumulate([np.median(error[group]) for group in bins])
    distinct, indexes = np.unique(y, return_index=True)
    return x[indexes], distinct


# Evaluate the trend only where the data bracket a crossing.
def catalog_depth(magnitude, error):
    x, y = _catalog_trend(magnitude, error)
    if len(y) < 2:
        return np.full(len(LEVELS), np.nan)
    return np.interp(MAG_FACTOR / LEVELS, y, x, left=np.nan, right=np.nan)


# Plot the field measurements and the same depth crossings saved by the pipeline.
def plot(magnitude, error, limits, output, *, aperture_zp=None):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    figure = Figure(figsize=(7, 4.5), layout='constrained')
    FigureCanvasAgg(figure)
    draw(figure.subplots(), magnitude, error, limits, aperture_zp=aperture_zp)
    figure.savefig(output, format='png', dpi=150)


# Reuse the standalone depth plot in the combined diagnostic.
def draw(axis, magnitude, error, limits, *, aperture_zp=None, compact=False):
    # Use the same magnitude scale as the tabulated limits when a correction is available.
    correction = limits.meta['aperture_correction']
    corrected = np.isfinite(correction)
    shift = correction if corrected else 0.
    limit_column = 'catalog_mag_apcor' if corrected else 'catalog_mag'
    label = 'Aperture-corrected magnitude' if corrected else 'Aperture magnitude'
    low, high = .10, .50
    visible = np.isfinite(magnitude) & (error >= low) & (error <= high)
    shown = magnitude[visible] + shift

    # Draw visible source measurements and determine where the trend enters the zoomed window.
    if len(shown):
        axis.scatter(shown, error[visible], s=10, color='#316c85', alpha=.45, linewidths=0,
                     label='Sources' if compact else 'Detected sources')
    x, y = _catalog_trend(magnitude, error)
    if len(y) >= 2 and y[0] <= high and y[-1] >= low:
        axis.plot(x + shift, y, color='#242a33', linewidth=1.5, label='Trend' if compact else 'Binned median trend')
        shown = np.r_[shown, np.interp([low, high], y, x) + shift]

    # Label only finite crossings supported by the source trend.
    for row in limits:
        crossing, threshold = row[limit_column], row['mag_error']
        if np.isfinite(crossing) and low <= threshold <= high:
            axis.scatter(crossing, threshold, color='#b6421d', zorder=3)
            axis.annotate(f"{row['snr']:g}σ", (crossing, threshold), xytext=(0, 7),
                          textcoords='offset points', ha='center', va='bottom', color='#8f3217',
                          fontsize=8 if compact else None,
                          bbox={'facecolor': 'white', 'linewidth': 0, 'alpha': .9, 'pad': .7})

    # Keep the horizontal scale tied to the data or explain a field with no measurements in range.
    if len(shown):
        left, right = shown.min(), shown.max()
        margin = max(.25, .06 * (right - left))
        axis.set_xlim(left - margin, right + margin)
        axis.legend(loc='best', fontsize=8 if compact else None)
    else:
        message = 'No measurements\nin this uncertainty range' if compact else 'No measurements in this uncertainty range'
        axis.text(.5, .5, message, ha='center',
                  va='center', transform=axis.transAxes)
        axis.set_xticks([])
    xlabel = f"{label.replace('magnitude', 'mag')}\n(starting zeropoint)" if compact else f'{label} (starting zeropoint)'
    axis.set(title='Field depth', xlabel=xlabel,
             ylabel='Uncertainty (mag)' if compact else 'Magnitude uncertainty (mag)', ylim=(low, high))
    if compact:
        axis.tick_params(labelsize=8)
        axis.xaxis.label.set_size(9)
        axis.yaxis.label.set_size(9)
    axis.grid(alpha=.2)

    # Align calibrated magnitudes with the same sources and S/N crossings on the lower axis.
    if len(shown) and aperture_zp is not None and np.isfinite(aperture_zp):
        offset = aperture_zp - limits.meta['starting_zp']
        calibrated = axis.secondary_xaxis('top', functions=(
            lambda value: value + offset, lambda value: value - offset))
        calibrated.set_xlabel('Calibrated mag' if compact else 'Calibrated magnitude')
        if compact:
            calibrated.tick_params(labelsize=8)
            calibrated.xaxis.label.set_size(9)


# Measure independent blank apertures near the target on its final science image.
def blank_flux_scatter(data, mask, variance, labels, target, radius, annulus, fwhm):
    # Place a deterministic grid on local blank sky and reject apertures crossing detections.
    offsets = np.arange(-8, 9) * (2 * radius + 1)
    xx, yy = np.meshgrid(offsets + target[0], offsets + target[1])
    locations = np.column_stack((xx.ravel(), yy.ravel()))
    locations = locations[np.linalg.norm(locations - target, axis=1) > max(2 * radius, 2 * fwhm)]
    source_mask = labels != 0
    measurements = measure(data, mask | source_mask, variance, locations, [radius], annulus)
    flux = np.asarray(measurements['flux'])
    flux = flux[np.isfinite(flux)]
    if len(flux) >= 15:
        flux = sigma_clip(flux, sigma=3, maxiters=4, stdfunc=mad_std).compressed()
    scatter = float(mad_std(flux)) if len(flux) >= 15 else np.nan
    if not scatter > 0:
        scatter = np.nan

    return scatter, len(flux)


# Convert saved catalog measurements and optional blank-aperture noise into limits.
def depth_table(catalog_magnitude, catalog_error, zeropoint, divisor, correction, radius,
                scatter=np.nan, blank_count=0):
    # Apply the same aperture correction and zeropoint to both estimates.
    local, _ = magnitudes(LEVELS * scatter, np.nan, zeropoint, divisor)
    catalog = catalog_depth(catalog_magnitude, catalog_error)
    table = Table([LEVELS, MAG_FACTOR / LEVELS, catalog, catalog + correction,
                   local, local + correction, np.full(len(LEVELS), blank_count)],
                  names=('snr', 'mag_error', 'catalog_mag', 'catalog_mag_apcor',
                         'local_mag', 'local_mag_apcor', 'n_blank_apertures'))
    table.meta.update({'starting_zp': zeropoint, 'radius_px': radius, 'blank_flux_sigma': scatter,
                       'flux_divisor': divisor, 'aperture_correction': float(correction)})
    return table


# Measure local blank apertures and combine their noise with the field catalog depth.
def limits(data, mask, variance, labels, target, radius, annulus, fwhm,
           catalog_magnitude, catalog_error, zeropoint, divisor, correction):
    scatter, count = blank_flux_scatter(data, mask, variance, labels, target, radius, annulus, fwhm)
    return depth_table(catalog_magnitude, catalog_error, zeropoint, divisor, correction, radius, scatter, count)
