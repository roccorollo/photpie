"""Regression checks for moving target windows and forced photometry."""
# Use analytic sources independent of the empirical PSF construction.
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from photutils.psf import CircularGaussianPSF

from photpie_lib import PhotometryError, config, pipeline, psf


# Measure a single target with optional neighbors and the standard constant-sky fit.
def measure(data, seed, neighbors=None, **options):
    settings = config.settings({'centering': options})
    frame = SimpleNamespace(mask=np.zeros_like(data, bool), is_rate=False, divisor=1.)
    errors = np.ones_like(data)
    corrections = dict(correction=np.zeros(2), scatter=np.zeros(2))
    return pipeline._measure_source(data, frame, errors, errors, CircularGaussianPSF(fwhm=3.),
                                    np.array([seed], float), neighbors, 3., [3.], (6., 9.), None,
                                    0., corrections, None, None, 'target', settings)[0]


# Test the public TOML conventions and the actual pipeline position used for both methods.
class TargetTests(unittest.TestCase):
    # A one-pixel diagonal is allowed, and a larger accumulated shift is retained.
    def test_shift(self):
        data = np.zeros((31, 31))
        data[15, 15] = 100
        for seed, warning in [((14, 14), False), ((13.99, 14), True), ((17, 15), True)]:
            table = measure(data, seed, refine_psf=False)
            np.testing.assert_equal(table['x'].data, 15.)
            self.assertEqual(table.meta['big_shift'], warning)
        # Multiple individually small steps exceed the threshold relative to the original seed.
        y, x = np.indices(data.shape)
        table = measure(np.exp(-((x-15)**2+(y-15)**2)/5), (12., 15.), refine_psf=False)
        self.assertGreater(table.meta['center_steps'], 2)
        self.assertTrue(table.meta['big_shift'])
        self.assertAlmostEqual(table['x'][-1], 15.)

    # An exhausted loop or unusable window must never silently become a successful centroid.
    def test_failure(self):
        data = np.zeros((31, 31))
        data[15, 15] = 100
        table = measure(data, (13, 15), max_iters=1, refine_psf=True)
        self.assertEqual(table.meta['center_status'], 'unconverged')
        self.assertFalse(table.meta['psf_free'])
        self.assertEqual(table['x'][-1], 13.)
        # Include a clipped empty corner, an entirely masked field and a blank image.
        for mask in (np.ones_like(data, bool), np.zeros_like(data, bool)):
            seed = np.array([0., 0.])
            pos, _, status = psf.target_center(data, mask, seed, 3., config.DEFAULTS.centering)
            self.assertEqual(status, 'invalid')
            np.testing.assert_equal(pos, seed)

    # Check the refinement switch, direct PSF fit and explicit forced measurement in a blend.
    def test_methods(self):
        y, x = np.indices((31, 31))
        data = 100*np.exp(-4*np.log(2)*((x-15.25)**2+(y-15)**2)/9)
        data += 30*np.exp(-4*np.log(2)*((x-19)**2+(y-15)**2)/9)
        for mode in ('fixed', 'psf', 'gaussian', 'com'):
            table = measure(data, (15., 15.), np.array([[19., 15.]]), target=mode, refine_psf=True)
            self.assertEqual(table.meta['psf_free'], mode != 'fixed')
            self.assertEqual(table['fit_flags'][-1], 0)
            np.testing.assert_allclose(table['x'], 15 if mode == 'fixed' else 15.25, atol=1e-6)
        self.assertTrue(measure(data, (15., 15.)).meta['psf_free'])

    # Only compact cycles straddling a pixel boundary represent a stable subpixel position.
    def test_pixel_boundary(self):
        data = np.zeros((31, 31))
        seed = np.array([15., 15.])
        for offset, status in ((.1, 'converged'), (.25, 'converged'), (.4, 'unconverged')):
            pair = [np.array([15.5 + sign*offset, 15.]) for sign in (1, -1)]
            with patch.object(psf, '_centroid', side_effect=pair):
                center, steps, result = psf.target_center(data, data == 1, seed, 3., config.DEFAULTS.centering)
            self.assertEqual((steps, result), (2, status))
            self.assertEqual(center[0], 15.5 if status == 'converged' else seed[0])

    # Different row lengths must not manufacture a peak through floating-point roundoff.
    def test_masked_flat_field(self):
        data = np.full((61, 61), .1)
        mask = np.zeros_like(data, bool)
        mask[27:29, 27:29] = True
        seed = np.array([30., 30.])
        pos, _, status = psf.target_center(data, mask, seed, 4., config.DEFAULTS.centering)
        self.assertEqual(status, 'invalid')
        np.testing.assert_equal(pos, seed)

    # Negative sky residuals must not send the centroid outside its cutout.
    def test_signed_sky(self):
        data = np.full((7, 7), -2.)
        data[5, 1] += 98.
        mask = np.zeros_like(data, bool)
        np.testing.assert_allclose(psf._target_com(data, mask), [1., 5.])
        # Drop a full column, including an artificial hot pixel, without shifting the indices.
        data[2, 0] = 10000.
        mask[:, 0] = True
        np.testing.assert_allclose(psf._target_com(data, mask), [1., 5.])

    # The radial guard is strict and applies to all roles, including diagonal displacements.
    def test_distance_limit(self):
        y, x = np.indices((41, 41))
        seed = np.array([[15., 15.]])
        data = np.exp(-((x-15)**2+(y-15)**2)/3)
        for name in ('target', 'contaminant', 'subtract_list'):
            for offset, rejected in [((9., 0.), False), ((9.001, 0.), True), ((-7., 7.), True)]:
                candidate = seed[0] + offset
                log = []
                settings = config.settings({'centering': {'refine_psf': False}})
                with patch.object(psf, 'target_center', return_value=(candidate, 3, 'converged')):
                    positions, fit, info = pipeline._centered_fit(
                        data, data < 0, np.ones_like(data), CircularGaussianPSF(fwhm=3.), seed,
                        None, 3., name, settings, log.append)
                np.testing.assert_equal(positions[0], seed[0] if rejected else candidate)
                self.assertEqual('max_distance_fwhm' in log[0], rejected)
                self.assertEqual(info[0]['center_status'] == 'distance_limit', rejected)
                self.assertEqual(info[0]['big_shift'], not rejected)
                self.assertEqual(fit['x_fit'][0], positions[0, 0])

    # A rejected free fit must be repeated, including flux uncertainties and aperture values.
    def test_forced_refit(self):
        y, x = np.indices((31, 31))
        data = 100*np.exp(-4*np.log(2)*((x-15.6)**2+(y-15.4)**2)/9)
        fixed = measure(data, (15., 15.), target='fixed')
        for mode in ('psf', 'com'):
            with patch.object(psf, 'target_center', return_value=(
                    np.array([15., 15.]), 1, 'psf' if mode == 'psf' else 'converged')):
                result = measure(data, (15., 15.), target=mode, max_distance_fwhm=.2)
            self.assertEqual(result.meta['center_status'], 'distance_limit')
            self.assertFalse(result.meta['psf_free'])
            np.testing.assert_allclose(result.meta['rejected_xy'], [15.6,15.4], atol=1e-6)
            for column in ('x', 'y', 'flux', 'flux_err', 'fit_flags'):
                np.testing.assert_array_equal(result[column], fixed[column])

    # Pixel overrides are per role. Listed sources keep their own default width.
    def test_independent_boxes(self):
        settings = config.settings({'centering': {'target_cbox_px': 11, 'target_cbox_fwhm': 3.,
                                                  'contaminant_cbox_fwhm': 2.}})
        data = np.ones((41, 41))
        seed = np.array([20., 20.])
        for role, side in [('target', 11), ('contaminant', 9), ('subtract_list', 7)]:
            with patch.object(psf, '_target_com', return_value=np.full(2, side//2)) as com:
                psf.target_center(data, data < 0, seed, 4., settings.centering, role)
                self.assertEqual(com.call_args.args[0].shape, (side, side))

    # Force coincident list entries back to distinct seeds and keep mixed blends simultaneous.
    def test_blended_list(self):
        y, x = np.indices((61, 61))
        seeds = np.array([[30., 30.], [33., 30.]])
        sigma2 = 4**2 / (8*np.log(2))
        data = sum(flux*np.exp(-((x-u)**2+(y-v)**2)/(2*sigma2))/(2*np.pi*sigma2)
                   for (u, v), flux in zip(seeds, [1000., 500.]))
        # Test both a shared centroid and a distance veto affecting only the second source.
        for background in ('map', 'constant', 'plane'):
            for limit, status in [(3., ['collision', 'collision']), (.35, ['converged', 'distance_limit'])]:
                settings = config.settings({'centering': {'max_distance_fwhm': limit},
                                            'psf': {'background_subtract_list': background}})
                log = []
                xy, fit, records = pipeline._centered_fit(
                    data, data < 0, np.ones_like(data), CircularGaussianPSF(fwhm=4.),
                    seeds, None, 4., 'subtract_list', settings, log.append)
                self.assertEqual([row['center_status'] for row in records], status)
                np.testing.assert_allclose(xy, seeds, atol=1e-6)
                np.testing.assert_allclose(fit['flux_fit'], [1000., 500.], rtol=1e-6)
                self.assertTrue(psf.usable(fit).all())

    # Reject ambiguous configuration types before reading science pixels.
    def test_settings(self):
        for key, value in [('max_iters', 0), ('maxshift_px', -1), ('refine_psf', 1)]:
            with self.assertRaises(PhotometryError):
                config.settings({'centering': {key: value}})
