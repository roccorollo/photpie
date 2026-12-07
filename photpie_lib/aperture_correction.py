"""Empirical stellar growth curves extrapolated to a standard aperture radius."""
from __future__ import annotations

# Fit a monotone Moffat growth curve to measured relative aperture fluxes.
import numpy as np
from astropy.stats import mad_std, sigma_clip
from astropy.table import Table
from scipy.optimize import least_squares

from .aperture import measure
from . import PhotometryError
from .config import DEFAULTS

# Express the measured growth curve and reference radius in FWHM units.
GROWTH_RADII = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
REFERENCE_RADIUS = 10.


# Integrate the circular Moffat profile over radius, in units of its FWHM.
def encircled_energy(radius, inverse_beta):
    r2 = (2 * np.asarray(radius))**2
    if inverse_beta == 0:
        return -np.expm1(-r2 * np.log(2.))
    scale = np.expm1(inverse_beta * np.log(2.))
    return -np.expm1((1. - 1. / inverse_beta) * np.log1p(r2 * scale))


# Keep robust statistics for reference-flux ratios shared by at least three stars.
def _summary(science, reference):
    valid = np.isfinite(science) & np.isfinite(reference) & (science > 0) & (reference > 0)
    offsets = -2.5 * np.log10(reference[valid] / science[valid])
    if len(offsets) < 3:
        return np.nan, np.nan, len(offsets)
    offsets = sigma_clip(offsets, sigma=3, maxiters=3, stdfunc=mad_std).compressed()
    if len(offsets) < 3:
        return np.nan, np.nan, len(offsets)
    return float(np.median(offsets)), float(np.std(offsets)), len(offsets)


# Fit robust median growth ratios and return the extrapolated outer flux multiplier.
def fit_growth(relative_flux):
    # The outer aperture normalizes all curves, so its ratio is fixed at one.
    seen = np.isfinite(relative_flux) & (relative_flux > 0)
    usable = np.count_nonzero(seen, axis=0) >= 3
    usable[-1] = False
    if usable.sum() < 3:
        return np.nan, np.nan
    radius = GROWTH_RADII[usable]
    ratios = np.array([np.median(column[good])
                       for column, good in zip(relative_flux[:, usable].T, seen[:, usable].T)])

    # Scale the fit to the measured outer radius; beta > 1 ensures a finite asymptote.
    def residual(parameters):
        inverse_beta = parameters[0]
        anchor_energy = encircled_energy(GROWTH_RADII[-1], inverse_beta)
        return encircled_energy(radius, inverse_beta) / anchor_energy - ratios

    fit = least_squares(residual, [.25], bounds=(0., .98), loss='soft_l1', f_scale=.01)
    if not fit.success:
        return np.nan, np.nan
    inverse_beta = float(fit.x[0])
    tail = encircled_energy(REFERENCE_RADIUS, inverse_beta) / encircled_energy(GROWTH_RADII[-1], inverse_beta)
    return inverse_beta, float(tail)


# Map each measured stellar aperture to the extrapolated 10 FWHM reference.
def derive(data, mask, variance, xy, radii, fwhm, *, sky_mask=None, options=DEFAULTS.aperture):
    # Reuse the science aperture routine and leave the sky annulus outside all apertures.
    growth_radii = GROWTH_RADII * fwhm
    apertures = np.unique([*radii, *growth_radii])
    if options.annulus_inner_fwhm is None:
        inner = apertures[-1] + .5 * fwhm
    else:
        inner = options.annulus_inner_fwhm * fwhm
        if inner <= apertures[-1]:
            raise PhotometryError('aperture.annulus_inner_fwhm must place the annulus outside all apertures, '
                                  f'including the growth curve (largest radius {apertures[-1] / fwhm:g} FWHM)')
    annulus = (inner, inner + options.annulus_width_fwhm * fwhm)
    measured = measure(data, mask, variance, xy, apertures, annulus, sky_mask=sky_mask)
    fluxes = np.asarray(measured['flux']).reshape(len(xy), len(apertures))
    growth = fluxes[:, np.searchsorted(apertures, growth_radii)]
    anchor = growth[:, -1]
    # Require finite positive anchor flux before normalizing each stellar growth curve.
    relative = np.divide(growth, anchor[:, None], out=np.full_like(growth, np.nan),
                         where=(np.isfinite(anchor) & (anchor > 0))[:, None])
    inverse_beta, tail = fit_growth(relative)
    reference = anchor * tail
    reference_px = REFERENCE_RADIUS * fwhm

    # Preserve the measured-to-outer correction and apply only the fitted tail beyond it.
    rows = [('aperture', radius, reference_px, *_summary(fluxes[:, index], reference))
            for radius, index in zip(radii, np.searchsorted(apertures, radii))]
    rows.append(('psf', np.nan, np.nan, np.nan, np.nan, 0))
    table = Table(rows=rows, names=('method', 'radius_px', 'reference_px', 'correction', 'scatter', 'n_stars'))
    table.meta.update({'growth_outer_radius_px': float(growth_radii[-1]),
                       'growth_inverse_beta': inverse_beta, 'growth_flux_multiplier': tail})
    return table, annulus
