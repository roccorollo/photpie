"""Combined view of the target, field stars, calibration, and adopted PSF."""
from __future__ import annotations

import os
from pathlib import Path
from shutil import which
import subprocess
import sys
from textwrap import fill

import numpy as np
from astropy.visualization import AsinhStretch, ImageNormalize, ZScaleInterval
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from . import calibration, selection, upper_limits
from .reporting import measurement, quantity


# Use the same name when publishing and opening the combined figure.
FILENAME = 'diagnostic.png'


# Map sky and bright pixels to a common grayscale stretch, including constant cutouts.
def _stretch(image):
    values = image.compressed()
    if not values.size:
        return ImageNormalize(vmin=0., vmax=1., clip=True)
    low, high = ZScaleInterval().get_limits(values)
    if high <= low:
        high = low + max(1., abs(low) * .01)
    return ImageNormalize(vmin=low, vmax=high, stretch=AsinhStretch(a=.12), clip=True)


# Render equal 5-FWHM views with identical pixel boundaries and display scaling.
def _target_cutouts(axes, frame, after, residual, sky, xy, fwhm, subtracted):
    x, y = xy
    half_width = 2.5 * fwhm
    left, right = x - half_width, x + half_width
    bottom, top = y - half_width, y + half_width

    # Crop only the overlapping pixels and leave out-of-frame areas blank.
    ny, nx = frame.data.shape
    x0, x1 = max(0, int(np.floor(left))), min(nx, int(np.ceil(right)) + 1)
    y0, y1 = max(0, int(np.floor(bottom))), min(ny, int(np.ceil(top)) + 1)
    region = np.s_[y0:y1, x0:x1]
    original = np.ma.array(frame.data[region], mask=frame.mask[region])
    cleaned = (np.ma.array(after[region] + sky[region], mask=frame.mask[region]) if subtracted else original)
    target_subtracted = residual is not after
    final = np.ma.array(residual[region] + sky[region], mask=frame.mask[region]) if target_subtracted else cleaned
    norm = _stretch(original)
    extent = (x0 - .5, x1 - .5, y0 - .5, y1 - .5)

    # Mark the measured target position and retain the same axes in all three panels.
    titles = ('Before subtraction', 'After requested subtractions', 'After target subtraction')
    for axis, title, pixels in zip(axes, titles, (original, cleaned, final)):
        axis.imshow(pixels, origin='lower', cmap='gray_r', norm=norm, extent=extent, interpolation='nearest')
        axis.scatter(x, y, marker='+', s=100, linewidths=1, color='#de6b08')
        axis.set(title=title, xlim=(left, right), ylim=(bottom, top), xlabel='X (px)')
    axes[0].set_ylabel('Y (px)')
    if not subtracted:
        axes[1].text(.5, .03, 'No subtraction performed', transform=axes[1].transAxes, ha='center',
                     va='bottom', color='#272b30', bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .9})
    if not target_subtracted:
        axes[2].text(.5, .03, 'Target subtraction unavailable', transform=axes[2].transAxes, ha='center',
                     va='bottom', color='#272b30', bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .9})


# Show the two stellar selections against the same full-field preview.
def _field_maps(axes, frame, seeing_positions, standards):
    ny, nx = frame.data.shape
    stride = max(1, max(ny, nx) // 1100)
    sampled = np.s_[::stride, ::stride]
    image = np.ma.array(frame.data[sampled], mask=frame.mask[sampled])
    norm = _stretch(image)
    height, width = image.shape
    extent = (-stride / 2, (width - .5) * stride, -stride / 2, (height - .5) * stride)

    # Retain the native image coordinate grid when overlaying positions.
    for axis, title in zip(axes, ('FWHM stars', 'Calibration standards')):
        axis.imshow(image, origin='lower', cmap='gray_r', norm=norm, extent=extent, interpolation='nearest')
        axis.set(title=title, xlim=(-.5, nx - .5), ylim=(-.5, ny - .5), xlabel='X (px)')
    axes[0].set_ylabel('Y (px)')

    # Distinguish the two calibration fits and show when seeing was supplied or no fit selected standards.
    seeing_axis, calibration_axis = axes
    if len(seeing_positions):
        seeing_axis.scatter(*seeing_positions.T, facecolors='none', edgecolors='#007b87',
                            s=45, linewidths=1, label=f'{len(seeing_positions)} used')
        seeing_axis.legend(loc='upper right', fontsize=9)
    else:
        seeing_axis.text(.03, .04, 'FWHM supplied', transform=seeing_axis.transAxes, ha='left',
                         bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .9})
    for column, label, marker, color, size in (
            ('used', 'PSF', 'o', '#007b87', 37), ('aperture_used', 'Aperture', 's', '#ca4b00', 63)):
        used = standards[standards[column]]
        if len(used):
            calibration_axis.scatter(used['x'], used['y'], marker=marker, s=size, facecolors='none',
                                     edgecolors=color, linewidths=1, label=f'{label} ({len(used)})')
    if calibration_axis.collections:
        calibration_axis.legend(loc='upper right', fontsize=9)
    else:
        calibration_axis.text(.03, .04, 'No standards accepted', transform=calibration_axis.transAxes, ha='left',
                              bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .9})


# Format one calibrated magnitude with its measurement uncertainty.
def _magnitude_label(pair):
    value, error = pair
    if value is None or not np.isfinite(value):
        return 'unavailable'
    if error is None or not np.isfinite(error):
        return f'{quantity(value)} mag'
    return f'{measurement(value, error, "±")} mag'


# Report local blank-aperture limits on the starting and fitted aperture zeropoint scales.
def _local_limit_lines(limits, aperture_zp):
    corrected = np.isfinite(limits.meta['aperture_correction'])
    column = 'local_mag_apcor' if corrected else 'local_mag'
    scale = 'aperture-corrected' if corrected else 'finite aperture'
    lines = [f'Local upper limits · {scale}']

    # Use the same aperture correction for both values and shift only the zeropoint.
    offset = None if aperture_zp is None else aperture_zp - limits.meta['starting_zp']
    for row in limits[np.isin(limits['snr'], (3, 5))]:
        value = row[column]
        calibrated = None if offset is None else value + offset
        lines.append(f"  {row['snr']:g}σ  Input ZP {_magnitude_label((value, None))}"
                     f" · Calibrated {_magnitude_label((calibrated, None))}")
    return lines


# Summarize the image metadata, calibrated measurements, and local sensitivity.
def _summary(axis, name, frame, reference, fwhm, scatter, seeing_count, standards, measurements, limits):
    axis.set_axis_off()
    axis.set_title(fill(name, width=47), loc='left', fontweight='bold', fontsize=13)
    lines = []
    observatory = ' / '.join(value for value in (frame.telescope, frame.instrument) if value)
    if observatory:
        lines.append(fill(observatory, width=52))
    exposure = 'unavailable' if frame.exposure is None else f'{quantity(frame.exposure)} s'
    lines.append(f'EXPTIME  {exposure}')
    if reference:
        lines.append(f'Filter  {reference}')

    # Report measured seeing scatter on both scales when available.
    fwhm_text = f'{quantity(fwhm)} px · {quantity(fwhm * frame.scale)}″'
    if np.isfinite(scatter):
        fwhm_text = (f'{measurement(fwhm, scatter, "±")} px · '
                     f'{measurement(fwhm * frame.scale, scatter * frame.scale, "±")}″')
    seeing_label = f'{seeing_count} stars' if seeing_count else 'supplied'
    lines.append(f'FWHM  {fwhm_text} · {seeing_label}')

    # Show each fitted zeropoint with the count remaining after its own clipping.
    for label, prefix in (('PSF', ''), ('Aperture', 'aperture_')):
        value = standards.meta[f'{prefix}fitted_zp']
        error = standards.meta[f'{prefix}fitted_zp_err']
        used = int(standards[f'{prefix}used'].sum())
        lines.append(f'{label} zeropoint  {_magnitude_label((value, error))} · {used} standards')

    # Place the calibrated measurements below the observing and calibration information.
    lines.extend(('', 'Calibrated Photometry:'))
    for role, coordinates, aperture_mags, psf_mag in measurements:
        lines.append(f'{role}  {coordinates[0]}  {coordinates[1]}')
        for radius, aperture_mag in enumerate(aperture_mags, start=1):
            lines.append(f'  {radius} × FWHM aperture   {_magnitude_label(aperture_mag)}')
        lines.append(f'  PSF                        {_magnitude_label(psf_mag)}')
    # These are the mag_calibrated_aperture values, unlike the corrected mag_calibrated column.
    lines.append('Apertures: light within the radius, uncorrected')
    lines.extend(('', *_local_limit_lines(limits, standards.meta['aperture_fitted_zp'])))
    axis.text(0, .97, '\n'.join(lines), transform=axis.transAxes, va='top', fontsize=10, linespacing=1.22)


# Compose the field diagnostic from the images and measurements already in the pipeline.
def plot(output, *, name, frame, reference, after, residual, sky, target_xy, fwhm, scatter, seeing_positions,
         standards, measurements, model, depth, subtracted):
    figure = Figure(figsize=(16.5, 9.5), layout='constrained')
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(1, 2, width_ratios=(2, 1))
    field = grid[0, 0].subgridspec(2, 1, height_ratios=(.86, 1))
    cutouts = field[0].subgridspec(1, 3)
    maps = field[1].subgridspec(1, 2)
    # Give the fit and residuals the full height below the summary. Stack the smaller plots beside them.
    details = grid[0, 1].subgridspec(3, 2, height_ratios=(1.43, 1.4, .64), width_ratios=(1.38, 1))

    # Put the three target cutouts above the maps and reuse the fit and depth renderers.
    _target_cutouts([figure.add_subplot(cutouts[i]) for i in range(3)],
                     frame, after, residual, sky, target_xy, fwhm, subtracted)
    _field_maps([figure.add_subplot(maps[i]) for i in range(2)], frame, seeing_positions, standards)
    depth_mag, depth_error, limits = depth
    _summary(figure.add_subplot(details[0, :]), name, frame, reference, fwhm, scatter, len(seeing_positions),
             standards, measurements, limits)
    calibration.draw(figure.add_subfigure(details[1:, 0]), standards, standards.meta['starting_zp'],
                     standards.meta['fitted_zp'], prefixes=('',), compact=True)
    # Keep the narrow depth panel from stretching to the full height of its row.
    depth_axis = figure.add_subplot(details[1, 1], box_aspect=1.1)
    upper_limits.draw(depth_axis, depth_mag, depth_error, limits,
                      aperture_zp=standards.meta['aperture_fitted_zp'], compact=True)

    # Draw the oversampled PSF from above with coordinates relative to its fitted origin.
    psf_axis = figure.add_subplot(details[2, 1])
    sy, sx = model.oversampling
    x0, y0 = model.origin
    ny, nx = model.data.shape
    extent = ((-.5 - x0) / sx, (nx - .5 - x0) / sx,
              (-.5 - y0) / sy, (ny - .5 - y0) / sy)
    psf_axis.imshow(model.data, origin='lower', extent=extent, cmap='viridis', interpolation='nearest')
    psf_axis.set(title='Adopted PSF', xlabel='X offset (px)', ylabel='Y offset (px)')
    figure.savefig(output, format='png', dpi=180)


# Launch the saved PNG through the desktop's default handler without blocking photometry.
def open_viewer(path, report):
    name = str(Path(path).resolve())
    try:
        if sys.platform == 'win32' and hasattr(os, 'startfile'):
            os.startfile(name)
            return
        program = {'darwin': 'open', 'linux': 'xdg-open'}.get(sys.platform)
        command = which(program) if program else None
        if command is None:
            report(f'WARNING: No system viewer command found. Diagnostic saved at {name}')
            return
        subprocess.Popen([command, name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    except OSError as error:
        report(f'WARNING: Could not open {name}: {error}')


# Plot the measured candidates and identify the stars in the adopted PSF.
def plot_selection(output, analysis, name):
    from scipy.spatial import cKDTree
    from .sources import positions

    # Associate the final fitted positions with their original measurements.
    table = analysis.candidates
    distance, index = cKDTree(positions(table)).query(analysis.stars)
    adopted = np.zeros(len(table), bool)
    adopted[index[distance < analysis.fwhm]] = True
    fig = Figure(figsize=(11, 8), layout='constrained')
    FigureCanvasAgg(fig)
    fig.suptitle(name + '   |   PSF star selection')
    axes = fig.subplots(2, 2).flat
    labels = {'segment_mag': 'Instrumental segment magnitude', 'width': 'FWHM (px)',
              'elongation': 'Major / minor axis', 'snr': 'Integrated S/N', 'distance': 'Locus distance'}
    panels = [('segment_mag', 'width'), ('segment_mag', 'elongation'),
              ('elongation', 'width'), ('snr', 'distance')]
    groups = [(np.ones(len(table), bool), 'Measured', '#b7bdc6', 'o', 11),
              (table['selected'], 'Selected', '#3065b7', '.', 17),
              (table['eligible'], 'Isolated', '#129570', '+', 32),
              (adopted, 'PSF', '#cf4d16', 'o', 62)]

    # Hollow circles preserve the underlying markers shared between stages.
    for ax, (x, y) in zip(axes, panels):
        for take, label, color, marker, size in groups:
            style = dict(facecolors='none', edgecolors=color) if label == 'PSF' else dict(color=color)
            ax.scatter(table[x][take], table[y][take], marker=marker, s=size, linewidths=1,
                       label=f'{label} ({sum(take)})', **style)
        ax.set(xlabel=labels[x], ylabel=labels[y])
        ax.grid(alpha=.15)
        if x == 'snr':
            ax.set_xscale('log')
            ax.set_yscale('symlog', linthresh=selection.MAX_DISTANCE)
            ax.axhline(selection.MAX_DISTANCE, color='0.5', ls=':', lw=.8)
        if y == 'width':
            ax.axhline(analysis.fwhm, color='0.4', ls='--', lw=.8)
    axes[0].legend(fontsize=8, ncol=2)
    fig.savefig(output, dpi=150)
