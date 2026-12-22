"""Fixed-slope zeropoint fit and diagnostic plot."""
from __future__ import annotations

# Use Astropy's clipping and table facilities for auditable standard selection.
import numpy as np
from astropy.stats import mad_std, sigma_clip

from .reporting import quantity


# Require enough standards for the fit and its residual diagnostics.
MIN_STANDARDS = 3


# Estimate a sky match radius from reliable preliminary pair separations.
def match_radius(separations, seeing_arcsec, fixed=None):
    if fixed is not None:
        return fixed, 'fixed', 0

    # Limit the preliminary search by the seeing, with bounds in arcseconds.
    search_radius = np.clip(seeing_arcsec, 1., 3.)
    separations = np.asarray(separations, dtype=float)
    sample = separations[np.isfinite(separations) & (separations <= search_radius)]
    if len(sample) < 8:
        return 1., 'fallback', len(sample)

    # Use robust radial scatter and leave a minimum tolerance for good astrometry.
    radius = np.median(sample) + 3 * mad_std(sample)
    return float(np.clip(radius, .2, search_radius)), 'adaptive', len(sample)


# Combine each standard's catalog error with the corresponding measurement error.
def _standard_errors(table, prefix):
    return np.hypot(table['mag_catalog_err'], table[f'{prefix}mag_input_err'])


# Propagate both zeropoint errors and the known shared catalog uncertainty.
def _difference_error(table, psf_error, aperture_error, common):
    if psf_error is None or aperture_error is None:
        return np.nan
    # In a weighted mean, each catalog magnitude enters with its normalized fit weight.
    weights = []
    for prefix in ('', 'aperture_'):
        used = np.asarray(table[f'{prefix}used'])
        weight = np.zeros(len(table))
        weight[used] = 1 / _standard_errors(table, prefix)[used]**2
        weights.append(weight[common] / weight.sum())
    catalog_error = np.asarray(table['mag_catalog_err'])[common]
    shared_variance = np.sum(weights[0] * weights[1] * catalog_error**2)
    return float(np.sqrt(max(0., psf_error**2 + aperture_error**2 - 2 * shared_variance)))


# Fit the magnitude offset with uncertainty weights from independent measurements.
def fit_zeropoint(table, starting_zp, *, clip_sigma=3, prefix=''):
    delta = np.asarray(table['mag_catalog'] - table[f'{prefix}mag_input'])
    sigma = _standard_errors(table, prefix)
    valid = np.asarray(table[f'{prefix}eligible']) & np.isfinite(delta) & np.isfinite(sigma) & (sigma > 0)
    indices = np.flatnonzero(valid)
    used = np.zeros(len(table), dtype=bool)
    if len(indices) >= MIN_STANDARDS:
        keep = ~sigma_clip(delta[indices], sigma=clip_sigma, maxiters=4, stdfunc=mad_std).mask
        used[indices[keep]] = True
    table[f'{prefix}used'] = used
    table.meta.update({f'{prefix}residual_rms_mag': np.nan, f'{prefix}reduced_chi2': np.nan})
    if used.sum() < MIN_STANDARDS:
        table[f'{prefix}residual_mag'] = np.full(len(table), np.nan)
        return None, None
    # Report the formal weighted uncertainty scaled upward if the residuals demand it.
    weights = 1 / sigma[used]**2
    offset = np.average(delta[used], weights=weights)
    table[f'{prefix}residual_mag'] = -delta + offset
    residual = table[f'{prefix}residual_mag'][used]
    reduced = float(np.sum(weights * residual**2) / (used.sum() - 1))
    table.meta.update({f'{prefix}residual_rms_mag': float(np.sqrt(np.mean(residual**2))),
                       f'{prefix}reduced_chi2': reduced})
    return float(starting_zp + offset), float(np.sqrt(max(1., reduced) / weights.sum()))


# Fit both estimators independently and compare only standards used in both fits.
def fit_methods(table, starting_zp, *, clip_sigma=3):
    psf_zp, psf_error = fit_zeropoint(table, starting_zp, clip_sigma=clip_sigma)
    table.meta.update({'fitted_zp': psf_zp, 'fitted_zp_err': psf_error})
    if 'aperture_mag_input' not in table.colnames:
        return psf_zp, psf_error, None

    # Keep the older PSF-only calibration tables usable with the same command.
    aperture_zp, aperture_error = fit_zeropoint(table, starting_zp, clip_sigma=clip_sigma, prefix='aperture_')
    common = np.asarray(table['used'] & table['aperture_used'])
    difference = np.nan if psf_zp is None or aperture_zp is None else aperture_zp - psf_zp
    # Adding C to instrumental magnitudes subtracts C from the fitted zeropoint.
    # The aperture fit already uses corrected magnitudes. Convert only the PSF scale.
    correction = table.meta.get('psf_correction_mag')
    psf_reference = np.nan if psf_zp is None or correction is None else psf_zp - correction
    reference_difference = np.nan if aperture_zp is None else aperture_zp - psf_reference

    # Paired residuals are invariant under a common shift of magnitudes and zeropoint.
    residual = np.full(len(table), np.nan)
    residual[common] = table['aperture_residual_mag'][common] - table['residual_mag'][common]
    table['aperture_minus_psf_mag'] = residual
    scatter = float(np.std(residual[common], ddof=1)) if common.sum() > 1 else np.nan
    difference_error = _difference_error(table, psf_error, aperture_error, common)
    table.meta.update({'aperture_fitted_zp': aperture_zp, 'aperture_fitted_zp_err': aperture_error,
                       'aperture_minus_psf_zp': difference, 'aperture_minus_psf_zp_err': difference_error,
                       'psf_zp_10fwhm': psf_reference,
                       'aperture_minus_psf_zp_10fwhm': reference_difference,
                       'aperture_minus_psf_zp_10fwhm_err': difference_error if np.isfinite(reference_difference) else np.nan,
                       'paired_stars': int(common.sum()),
                       'paired_scatter_mag': scatter})
    return psf_zp, psf_error, aperture_zp


# Report the aperture fit and its comparison with the PSF-derived zeropoint.
def report_comparison(table, report):
    # Older saved calibrations have no measured wing profile.
    meta = table.meta
    if 'wing_status' in meta:
        report(f"Corrections to 10 FWHM (mag): C_growth={quantity(meta['growth_correction_mag'])}, "
               f"C_PSF={quantity(meta['psf_wing_correction_mag'])}, Delta_C={quantity(meta['delta_c_mag'])} "
               f"({meta['wing_stars']} wing profiles, {meta['wing_status']}).")

    # Report the original common-growth zeropoint comparison independently.
    if 'aperture_fitted_zp' not in table.meta:
        return
    zp = table.meta['aperture_fitted_zp']
    if zp is None:
        report('Aperture zeropoint unavailable.')
        return
    error = table.meta['aperture_fitted_zp_err']
    report(f'Aperture zeropoint: {quantity(zp, error)} +/- {quantity(error, error)} '
           f'using {int(table["aperture_used"].sum())} standards.')
    # Retain the raw fit in the table for calibration and injection, even without a conversion.
    if not np.isfinite(table.meta['aperture_minus_psf_zp']):
        return
    report(f'Calibrated scatter {quantity(table.meta["paired_scatter_mag"])} mag '
           f'across {table.meta["paired_stars"]} common standards.')
    difference = table.meta['aperture_minus_psf_zp_10fwhm']
    if not np.isfinite(difference):
        report('10 FWHM comparison unavailable: missing PSF growth correction.')
        return

    # A shared growth correction cancels in the difference. Formal errors condition on the curve.
    error = table.meta['aperture_minus_psf_zp_10fwhm_err']
    reference = quantity(table.meta['psf_zp_10fwhm'], table.meta['fitted_zp_err'])
    report(f'At 10 FWHM: PSF ZP {reference}, aperture ZP {quantity(zp, table.meta["aperture_fitted_zp_err"])}.')
    report(f'Aperture minus PSF zeropoint at 10 FWHM: {quantity(difference, error)} +/- {quantity(error, error)} mag.')
    if abs(difference) > 2 * error:
        report('WARNING: aperture and PSF zeropoints at 10 FWHM differ by more than twice the formal uncertainty (2σ).')


# Render the fit and residuals using exactly the rows reported by calibration.
def plot(table, starting_zp, derived_zp, output):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    prefixes = ('', 'aperture_') if 'aperture_used' in table.colnames else ('',)
    figure = Figure(figsize=(7 * len(prefixes), 7), layout='constrained')
    FigureCanvasAgg(figure)
    draw(figure, table, starting_zp, derived_zp, prefixes=prefixes)
    figure.savefig(output, format='png', dpi=150)


# Draw the requested fits into either a standalone figure or the combined diagnostic.
def draw(figure, table, starting_zp, derived_zp, *, prefixes, compact=False):
    axes = figure.subplots(2, len(prefixes), squeeze=False, sharex='col',
                           gridspec_kw={'height_ratios': [2, 1]})
    for column, prefix in enumerate(prefixes):
        fit_axis, residual_axis = axes[:, column]
        zp = table.meta['aperture_fitted_zp'] if prefix else derived_zp
        magnitude = f'{prefix}mag_input'
        # Show measurement and catalog errors as well as which standards survived clipping.
        for used, label in ((True, 'Used'), (False, 'Rejected')):
            rows = table[(table[f'{prefix}used'] == used) & np.isfinite(table[magnitude])]
            fit_axis.errorbar(rows['mag_catalog'], rows[magnitude], xerr=rows['mag_catalog_err'],
                              yerr=rows[f'{prefix}mag_input_err'], fmt='.', label=label, alpha=.7)
            residual_axis.plot(rows['mag_catalog'], rows[f'{prefix}residual_mag'], '.', alpha=.7)
        # Use shorter labels in the diagnostic inset and the full labels for the standalone plot.
        title = 'Aperture extrapolated to 10 FWHM' if prefix else 'PSF'
        fit_axis.set(title='PSF calibration' if compact else title,
                     ylabel='Image mag' if compact else 'Instrumental magnitude (starting zeropoint)')
        fit_axis.legend(fontsize=8 if compact else None)
        if zp is not None:
            span = np.asarray([np.min(table['mag_catalog']), np.max(table['mag_catalog'])])
            fit_axis.plot(span, span + starting_zp - zp, color='black', linewidth=1)
            rms = quantity(table.meta[f'{prefix}residual_rms_mag'])
            chi2 = quantity(table.meta[f'{prefix}reduced_chi2'])
            if compact:
                residual_axis.set_title(f'RMS {rms} · χ²ν {chi2}', loc='left', fontsize=8)
            else:
                residual_axis.set_title(f'Used standards   RMS {rms} mag   Reduced χ² {chi2}', loc='left')
        residual_axis.axhline(0, color='black', linewidth=1)
        residual_axis.set(xlabel='Catalog mag' if compact else 'Catalog magnitude', ylabel='Residual (mag)')
        if compact:
            for axis in (fit_axis, residual_axis):
                axis.tick_params(labelsize=8)
                axis.xaxis.label.set_size(9)
                axis.yaxis.label.set_size(9)
