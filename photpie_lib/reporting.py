"""Format science results for people while preserving the numerical tables."""
from __future__ import annotations

# Preserve exact integer counts and identifiers while rounding measured quantities.
from math import isfinite
from numbers import Integral, Real


# Use two significant digits for an uncertainty and the same place for its measurement.
def quantity(value, error=None):
    if isinstance(value, Integral) or not isinstance(value, Real):
        return str(value)
    if not isfinite(value) or error is None or not isfinite(error) or error <= 0:
        return format(value, '.3g')
    exponent = int(format(error, '.1e').split('e')[1])
    places = 1 - exponent
    if places >= 0:
        return format(value, f'.{places}f')
    return format(round(value, places), '.0f')


# Pair a measurement with its uncertainty, rounding both to the same decimal place.
def measurement(value, error, separator='+/-'):
    return f'{quantity(value, error)} {separator} {quantity(error, error)}'


# Build a display table whose paired columns can use a different rounding place per row.
def display_table(table, columns=None, errors=None):
    display = table.copy() if columns is None else table[columns]
    errors = {} if errors is None else errors
    for name in display.colnames:
        column = table[name]
        if column.dtype.kind != 'f':
            continue
        error_column = errors.get(name)
        paired = table[error_column] if error_column is not None else [None] * len(table)
        display[name] = [quantity(value, error) for value, error in zip(column, paired)]
    return display


# Pair the field seeing and fitted zeropoint with their reported uncertainties.
SUMMARY_ERRORS = {'fwhm_px': 'fwhm_scatter_px', 'fwhm_scatter_px': 'fwhm_scatter_px',
                  'fitted_zp': 'fitted_zp_err', 'fitted_zp_err': 'fitted_zp_err',
                  'aperture_fitted_zp': 'aperture_fitted_zp_err', 'aperture_fitted_zp_err': 'aperture_fitted_zp_err',
                  'aperture_minus_psf_zp': 'aperture_minus_psf_zp_err',
                  'aperture_minus_psf_zp_err': 'aperture_minus_psf_zp_err',
                  'psf_zp_10fwhm': 'fitted_zp_err',
                  'aperture_minus_psf_zp_10fwhm': 'aperture_minus_psf_zp_10fwhm_err',
                  'aperture_minus_psf_zp_10fwhm_err': 'aperture_minus_psf_zp_10fwhm_err'}

# Pair the displayed flux and the magnitude variants with their measurement errors.
TARGET_ERRORS = {'flux': 'flux_err', 'flux_err': 'flux_err', 'mag_input': 'mag_err', 'mag_err': 'mag_err',
                 'mag_apcor': 'mag_err', 'mag_calibrated': 'mag_err',
                 'mag_calibrated_aperture': 'mag_err',
                 'aperture_correction': 'apcor_scatter', 'apcor_scatter': 'apcor_scatter'}
