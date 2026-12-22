"""Regression tests for stellar shape selection and PSF ranking."""
# Use small analytic populations and the existing synthetic photometry fixture.
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from astropy.table import Table
from astropy.nddata import NDData
from scipy.integrate import dblquad

from photpie_lib import PhotometryError, config, fits_io, pipeline, psf, selection
from test_photpie import fixture


# Stop immediately after selecting the PSF inputs so the test observes the actual cutouts.
class CutoutsSelected(Exception):
    pass


# Check the measured inputs, limits, and both CLI selection paths independently.
class SelectionTests(unittest.TestCase):
    # A per-pixel peak cannot substitute for the sum of segment variances.
    def test_segment_sn(self):
        labels = np.array([[0, 3], [3, 5]])
        variance = np.array([[np.nan, 9.], [16., 4.]])
        result = selection.segment_sn(np.array([105., 40.]), np.array([3, 5]), labels, variance)
        np.testing.assert_array_equal(result, [21., 20.])

    # Distinct populations with systematically elongated stars must survive in auto mode.
    def test_locus(self):
        widths = np.repeat([3., 4.], 40)
        ratios = np.repeat([1.5, 1.7], 40)
        ratios[0] = 2.
        widths[-1] = 7.
        distance = selection.locus_distance(np.arange(80), widths, ratios)
        np.testing.assert_allclose(distance[1:-1], 0.)
        self.assertTrue(np.all(distance[[0, -1]] > selection.MAX_DISTANCE))

    # The score cap saturates the input S/N without modifying measured fluxes.
    def test_ranking(self):
        sn = np.array([21., 80., 200.])
        distance = np.array([0., .5, 1.])
        for method in ('SN', 'R', 'E'):
            for cap in (20, 50, 100, 37.5):
                opt = config.settings({'psf': {'ranking': method, 'l_snr': cap}}).psf
                actual = selection.score(sn, distance, opt)
                weight = np.minimum(sn, cap)
                expected = {'SN': sn, 'R': weight/[1, 1.25, 2], 'E': weight*np.exp([0., -.125, -.5])}
                np.testing.assert_allclose(actual, expected[method])
        for bad in ({'ranking': 'invalid'}, {'l_snr': 0}, {'l_snr': True}, {'l_snr': np.nan}):
            with self.assertRaises(PhotometryError):
                config.settings({'psf': bad})

    # The highest peak has low score. A rejected stamp must not consume a slot.
    def test_rank_after_cuts(self):
        xy = np.array([[1., 1.], [20., 20.], [40., 20.], [60., 20.], [80., 20.], [100., 20.]])
        data = np.zeros((50, 120))
        data[20, 20::20] = [1000, 10, 20, 30, 50]
        with patch.object(psf, 'EPSFBuilder') as builder:
            builder.return_value.side_effect = CutoutsSelected
            with self.assertRaises(CutoutsSelected):
                psf.build(data, data < 0, xy, 3., 3, datamax=100, scores=[200, 150, 100, 90, 80, 20])
        stars = builder.return_value.call_args.args[0].all_stars
        np.testing.assert_array_equal([star.center[0] for star in stars], [80, 60, 40])

    # A positive peak with negative total flux after sky subtraction must lose its slot.
    def test_training_sky_veto_replenishes_rank(self):
        x = np.arange(25, 161, 45)
        xy = np.column_stack((x, np.full(len(x), 25)))
        data = np.full((51, 185), 10.)
        data[18:33, 18:33] = 9.
        data[25, x] = [50., 30., 40., 20.]
        mask = np.zeros_like(data, dtype=bool)
        messages = []
        with patch.object(psf, 'EPSFBuilder') as builder:
            builder.return_value.side_effect = CutoutsSelected
            with self.assertRaises(CutoutsSelected):
                psf.build(data, mask, xy, 3., 3, scores=[100, 90, 80, 70], report=messages.append)
        stars = builder.return_value.call_args.args[0].all_stars
        np.testing.assert_array_equal([star.center[0] for star in stars], x[[2, 1, 3]])
        np.testing.assert_array_equal([star.flux for star in stars], [30., 20., 10.])
        self.assertIn('5–7 FWHM', messages[0])
        self.assertIn('1 rejected for non-positive', messages[0])

    # A neighbour at three widths contributes its positive relative flux.
    def test_isolation(self):
        data = np.ones((60, 60))*10
        detections = Table([[10., 40.], [10., 10.], [100., 2.]], names=['x', 'y', 'flux'])
        risk = selection.isolation([[10., 10.], [50., 50.]], detections, data, data < 0, data/10, 10., 4.)
        np.testing.assert_allclose(risk, [.02, np.inf])

    # A companion on the diagonal contributes more light to a square than one on the axis.
    def test_isolation_moffat(self):
        x, y = 41.5, 40.
        center = [(x, y)]
        width = 8.
        delta = 3*width/np.sqrt(2)
        axis = Table([[x, x + 3*width], [y, y], [100., 2.]], names=['x', 'y', 'flux'])
        corner = Table([[x, x + delta], [y, y + delta], [100., 2.]], names=['x', 'y', 'flux'])
        data = np.ones((100, 100))
        arguments = (data, data < 0, data/10, width, 4.)
        along_axis = selection.isolation(center, axis, *arguments, stamp_radius=16)[0]
        diagonal = selection.isolation(center, corner, *arguments, stamp_radius=16)[0]
        self.assertLess(along_axis, diagonal)
        np.testing.assert_allclose(selection.isolation(center, corner, *arguments), [.02])

        # Compare an independent quadrature of the two analytic profiles over a square.
        edge = 16.5
        alpha2 = width**2/(4*(2**.4-1))
        star = psf.extract_stars(NDData(data), Table([[x], [y]], names=('x', 'y')), size=33).all_stars[0]
        u, v = np.array(center[0]) - (star.origin + 16)
        integrals = [dblquad(lambda v, u: (1+((u-du)**2+(v-dv)**2)/alpha2)**-2.5,
                            -edge, edge, -edge, edge)[0] for du, dv in ((u, v), (u+delta, v+delta))]
        self.assertAlmostEqual(diagonal, .02*integrals[1]/integrals[0], places=9)

        # Exercise the actual screening path with the optional weight.
        pool = Table([[x], [y], [True], [40.], [0.]], names=['x', 'y', 'selected', 'snr', 'distance'])
        for weight, expected in [('cubic', 0), ('moffat', 1)]:
            settings = config.settings({'isolation': {'weight': weight}})
            kept = selection.screen(pool.copy(), axis, *arguments[:-1], settings, lambda _: None)
            self.assertEqual(len(kept), expected)
        with self.assertRaises(PhotometryError):
            config.settings({'isolation': {'weight': 'auto'}})

    # Several detections near one original candidate must not duplicate a PSF training star.
    def test_refined_pool(self):
        image = np.full((120, 120), 100.)
        stars = np.array([[15., 15.], [15., 45.], [45., 15.]])
        pool = Table([[15., 15., 45., 85.], [15., 45., 15., 85.], [10., 9., 8., 7.]],
                     names=['x', 'y', 'score'])
        extra = Table([[85., 85.2, 55.], [85., 85., 85.], [3.]*3, [1.1]*3],
                      names=['x', 'y', 'width', 'elongation'])
        # Force ambiguous residual positions past the separate geometric isolation check.
        with patch.object(psf, 'detect', return_value=(extra, None)), \
                patch.object(psf, 'fit', return_value=psf.empty_fits()), \
                patch.object(psf, 'nearest_neighbor_distance', return_value=np.full(3, 30.)), \
                patch.object(psf, 'build', return_value=(None, stars, np.ones(3))) as build:
            psf.refine(image, image < 0, np.ones_like(image), None, stars, stars, 3., pool=pool)
        np.testing.assert_array_equal(build.call_args.kwargs['scores'], pool['score'])
        self.assertEqual(len(build.call_args.args[2]), 4)

    # Both morphology paths must preserve the supplied width and respect the requested limits.
    def test_supplied_width(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            fixture(folder)
            frame = fits_io.read_image(folder/'image.fits')
            for shape in (1.3, 'auto'):
                settings = config.settings({'seeing': {'elongation': shape, 'min_stars': 100},
                                            'psf': {'ranking': 'E', 'initial_max_stars': 8, 'refined_max_stars': 8}})
                args = SimpleNamespace(settings=settings, gain=None, ron=None, fwhm=4.5, deblend=True)
                analysis = pipeline.prepare_image(frame, args, report=lambda message: None)
                self.assertEqual(analysis.fwhm, 4.5)
                self.assertEqual(analysis.seeing_stars, 0)
                self.assertEqual(analysis.initial_psf_stars, 8)
                self.assertLessEqual(len(analysis.stars), 8)
