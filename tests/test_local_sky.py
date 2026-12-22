"""Synthetic local sky fits on images after subtraction of a background map."""

import unittest

import numpy as np
from photutils.psf import CircularGaussianPSF

from photpie_lib import psf


# Use zero-based pixel centers and the default 7 by 7 fit window at 3 px FWHM.
FWHM = 3.
VAR = FWHM**2 / (8 * np.log(2))
Y, X = np.indices((29, 42), dtype=float)
ERROR = 1. + .03 * X + .02 * Y
PAIR = np.array([[10., 12.], [13., 14.]])


# Evaluate a unit-integral Gaussian analytically without the production renderer.
def profile(x, y):
    return np.exp(-((X - x)**2 + (Y - y)**2) / (2 * VAR)) / (2 * np.pi * VAR)


# Assemble independent pixel equations for two stars and one residual plane.
def blend():
    # Include a deterministic mismatch in the overlap to expose repeated weights.
    a, b = [profile(*xy) for xy in PAIR]
    data = 1200 * a + 750 * b + 4 + .45 * (X - 10) - .7 * (Y - 12)
    data[13, 11] += 3.

    # Poison a masked core pixel and a corner inside only the bounding rectangle.
    mask = (X == 10) & (Y == 13)
    data[mask] = 1.e6
    data[9, 16] = -1.e6

    # Count window memberships before discarding duplicates and masked samples.
    count = sum((abs(X - x) <= 3) & (abs(Y - y) <= 3) for x, y in PAIR)
    valid = (count > 0) & ~mask
    design = np.stack([a, b, np.ones_like(X), X - 10, Y - 12], axis=-1)
    return data, mask, design[valid], data[valid], ERROR[valid], count[valid]


# Whiten by known pixel standard deviations and propagate unit noise through the inverse.
def reference(design, values, sigma):
    inverse = np.linalg.pinv(design / sigma[:, None])
    return inverse @ (values / sigma), np.linalg.norm(inverse, axis=1)


# Check that the fixture distinguishes specific incorrect estimators.
class ReferenceTests(unittest.TestCase):
    # Compare unique pixels against duplicated observations and a perfectly known sky.
    def test_overlap_and_sky_leverage(self):
        _, _, design, values, sigma, count = blend()
        self.assertEqual(len(values), 77)  # 49 + 49 - 20 - 1
        flux, err = reference(design, values, sigma)
        repeated, _ = reference(design, values, sigma / np.sqrt(count))
        _, known = reference(design[:, :2], values, sigma)
        self.assertGreater(abs(repeated[0] - flux[0]), .01)
        self.assertGreater(err[0], 1.05 * known[0])


# Verify local fits against the independent equations above.
class LocalSkyTests(unittest.TestCase):
    # Require usable rows for exactly the requested sources, in input ID order.
    def measure(self, data, xy, mode, *, fixed=True, mask=None, neighbors=None):
        # Supply independent pixel standard deviations in the same units as data.
        if mask is None:
            mask = np.zeros_like(data, dtype=bool)
        result = psf.fit(data, mask, ERROR.copy(), CircularGaussianPSF(fwhm=FWHM),
                         xy.copy(), FWHM, neighbors=neighbors, fixed_center=fixed,
                         background=mode)
        # Compare by ID even if the fitter reorders groups.
        result.sort('id')
        np.testing.assert_array_equal(result['id'], np.arange(1, len(xy) + 1))
        self.assertTrue(np.all(psf.usable(result)))
        return result

    # Distinct signed offsets require separate constants in disconnected groups.
    def test_fixed_constants(self):
        xy = np.array([[10., 12.], [31., 12.]])
        data = 900 * profile(*xy[0]) + 600 * profile(*xy[1]) + np.where(X < 21, -6., 8.)
        result = self.measure(data, xy, 'constant')
        np.testing.assert_allclose(result['flux_fit'], [900, 600], rtol=1.e-6)
        np.testing.assert_allclose(np.c_[result['x_fit'], result['y_fit']], xy, atol=1.e-9, rtol=0)

    # Fit a shared plane and marginalize over both the neighbor and all sky coefficients.
    def test_fixed_blend_and_hidden_neighbor(self):
        data, mask, design, values, sigma, _ = blend()
        flux, err = reference(design, values, sigma)
        # Check both explicit and automatically included companions against the same system.
        for n in (1, 2):
            with self.subTest(requested=n):
                result = self.measure(data.copy(), PAIR[:n], 'plane', mask=mask.copy(),
                                      neighbors=PAIR[n:].copy() if n == 1 else None)
                np.testing.assert_allclose(result['flux_fit'], flux[:n], rtol=1.e-6)
                np.testing.assert_allclose(result['flux_err'], err[:n], rtol=1.e-4)

    # Check free centroid recovery and the local linear covariance at the exact solution.
    def test_free_center(self):
        x, y = 10.32, 11.74
        p = profile(x, y)
        dx, dy = X - x, Y - y
        mask = (X == 11) & (Y >= 12)
        valid = (abs(X - 10) <= 3) & (abs(Y - 12) <= 3) & ~mask
        # Derivatives with respect to the center have the opposite sign to spatial gradients.
        columns = [p, 950 * p * dx / VAR, 950 * p * dy / VAR, np.ones_like(X)]
        for mode in ('constant', 'plane'):
            with self.subTest(mode=mode):
                # Keep the seed and true center within the same central pixel.
                data = 950 * p - 3.
                jac = columns.copy()
                if mode == 'plane':
                    data += .8 * dx - .6 * dy
                    jac.extend([dx, dy])
                _, err = reference(np.stack(jac, axis=-1)[valid], data[valid], ERROR[valid])
                result = self.measure(data, PAIR[:1], mode, fixed=False, mask=mask.copy())

                # Allow small nonlinear stopping and numerical differentiation errors.
                np.testing.assert_allclose([result['x_fit'][0], result['y_fit'][0]],
                                           [x, y], atol=1.e-4, rtol=0)
                np.testing.assert_allclose(result['flux_fit'], 950., rtol=1.e-5)
                np.testing.assert_allclose(result['flux_err'], err[0], rtol=1.e-3)

    # Reject unresolved duplicates and negative amplitudes without subtracting any sky.
    def test_unusable_fits(self):
        model = CircularGaussianPSF(fwhm=FWHM)
        data = 3. - 100 * profile(*PAIR[0])
        mask = np.zeros_like(data, dtype=bool)
        for seeds, flag in [(PAIR[:1], 4), (PAIR[[0, 0]], 8)]:
            result = psf.fit(data, mask, ERROR, model, seeds, FWHM, fixed_center=True,
                             background='constant')
            self.assertEqual(len(result), len(seeds))
            self.assertTrue(np.all(result['flags'] & flag))
            self.assertFalse(psf.usable(result).any())
            np.testing.assert_array_equal(psf.subtract(data, model, result, FWHM), data)
