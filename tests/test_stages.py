"""Regression checks for reusable photometry artifacts."""
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from astropy.io import fits
from astropy.table import Table
from photutils.aperture import CircularAperture
from photutils.psf import ImagePSF

from photpie_lib import PhotometryError, aperture_correction, calibration, config, diagnostic, fits_io, fwhm, psf, sources, upper_limits
from photpie_lib.pipeline import _read_noise, _variance
from photpie_lib.reporting import quantity
from test_photpie import fixture


# Exercise the published CLI with real file inputs and outputs.
class StageTests(unittest.TestCase):
    # A faint star requiring a larger cutout should retain the selected peak threshold.
    def test_peak_sigma_on_refit(self):
        # Underestimate the initial width to trigger a second fit of the noisy Gaussian.
        y, x = np.indices((61, 61))
        image = 100 + 8.5 * np.exp(-((x - 30)**2 + (y - 30)**2) / (2 * 1.8**2))
        image += np.random.default_rng(0).normal(size=image.shape)
        args = (image, np.zeros_like(x), 1, np.array([30., 30.]), 3., 14, 1.)

        # Exercise distinct thresholds so a fixed value cannot pass the refit check.
        for threshold in (5.5, 6., 7.25):
            with self.subTest(threshold=threshold), patch.object(
                    fwhm, 'stellar_profile_fwhm', wraps=fwhm.stellar_profile_fwhm) as fit:
                result = fit(*args, peak_sigma=threshold)
                self.assertEqual([call.kwargs['peak_sigma'] for call in fit.call_args_list], [threshold] * 2)
                self.assertIsNotNone(result)

        # The default threshold still rejects this star.
        self.assertIsNone(fwhm.stellar_profile_fwhm(*args))

    # Verify the automatic cutout and the full-width override for both centroid methods.
    def test_centering_box(self):
        data = np.ones((21, 21))
        mask = np.zeros_like(data, dtype=bool)
        seed = np.array([[10., 10.]])
        for mode, estimator in (('com', 'centroid_com'), ('gaussian', 'centroid_2dg')):
            with self.subTest(mode=mode), patch.object(psf, estimator) as centroid:
                # Return the cutout center so the measurement must reproduce the input position.
                centroid.side_effect = lambda cutout, mask: np.asarray(cutout.shape[::-1]) // 2
                np.testing.assert_array_equal(psf.centers(data, mask, seed, 3.2, mode), seed)
                self.assertEqual(centroid.call_args.args[0].shape, (9, 9))
                np.testing.assert_array_equal(psf.centers(data, mask, seed, 3.2, mode, cbox_px=5), seed)
                self.assertEqual(centroid.call_args.args[0].shape, (5, 5))

                # Test fractional widths, exact odd sizes, even sizes and the minimum.
                for width, factor, size in [(3.2, 1.5, 5), (5, 1, 5), (4, 1.5, 7), (2, 1, 3)]:
                    psf.centers(data, mask, seed, width, mode, cbox_fwhm=factor)
                    self.assertEqual(centroid.call_args.args[0].shape, (size, size))

    # Show the effective exposure and independent star counts in the approved summary order.
    def test_diagnostic_summary(self):
        from matplotlib.figure import Figure

        frame = SimpleNamespace(exposure=120., scale=.2, instrument='Camera', telescope='Observatory')
        standards = Table({'used': [True, True, True, False], 'aperture_used': [True, True, True, True]})
        standards.meta.update(fitted_zp=25.1, fitted_zp_err=.02,
                              aperture_fitted_zp=25.2, aperture_fitted_zp_err=.03)
        source = ('Target', ('RA', 'DEC'), ((22.3, .04), (22.1, .02)), (22.2, .03))
        limits = upper_limits.depth_table(np.empty(0), np.empty(0), 20., 1., .2, 5., scatter=1.)
        axis = Figure().subplots()
        diagnostic._summary(axis, 'image.fits', frame, 'r · Pan-STARRS1', 4., .1, 21, standards, [source], limits)
        lines = axis.texts[0].get_text().splitlines()
        self.assertEqual(lines[:3], ['Observatory / Camera', 'EXPTIME  120 s', 'Filter  r · Pan-STARRS1'])
        self.assertTrue(lines[3].startswith('FWHM'))
        self.assertTrue(lines[3].endswith('21 stars'))
        self.assertTrue(lines[4].endswith('3 standards'))
        self.assertTrue(lines[5].endswith('4 standards'))
        self.assertEqual(lines[7:9], ['Calibrated Photometry:', 'Target  RA  DEC'])
        self.assertIn('1 × FWHM aperture   22.300 ± 0.040 mag', lines[9])
        self.assertIn('2 × FWHM aperture   22.100 ± 0.020 mag', lines[10])
        self.assertEqual(lines[12], 'Apertures: light within the radius, uncorrected')
        self.assertEqual(lines[-3:], ['Local upper limits · aperture-corrected',
                                      '  3σ  Input ZP 19 mag · Calibrated 24.2 mag',
                                      '  5σ  Input ZP 18.5 mag · Calibrated 23.7 mag'])
        standards.meta.update(fitted_zp=None, fitted_zp_err=None, aperture_fitted_zp=None, aperture_fitted_zp_err=None)
        frame.exposure = None
        axis = Figure().subplots()
        diagnostic._summary(axis, 'image.fits', frame, None, 4., np.nan, 0, standards, [source], limits)
        summary = axis.texts[0].get_text()
        self.assertIn('EXPTIME  unavailable', summary)
        self.assertIn('· supplied', summary)
        self.assertIn('PSF zeropoint  unavailable', summary)
        self.assertIn('3σ  Input ZP 19 mag · Calibrated unavailable', summary)

        # Report finite-aperture limits when no growth correction is available.
        uncorrected = upper_limits.depth_table(np.empty(0), np.empty(0), 20., 1., np.nan, 5., scatter=1.)
        self.assertEqual(diagnostic._local_limit_lines(uncorrected, 25.2)[:2],
                         ['Local upper limits · finite aperture', '  3σ  Input ZP 18.8 mag · Calibrated 24 mag'])

    # Keep every target view on the same crop and stretch, including the target-subtracted pixels.
    def test_diagnostic_target_cutouts(self):
        from matplotlib.figure import Figure

        shape = (36, 36)
        sky = np.full(shape, 7.)
        frame = SimpleNamespace(data=np.arange(36**2, dtype=float).reshape(shape), mask=np.zeros(shape, dtype=bool))
        after = frame.data - sky
        after[14, 12] -= 50.
        residual = after.copy()
        residual[14, 12] -= 40.
        axes = Figure().subplots(1, 3)
        diagnostic._target_cutouts(axes, frame, after, residual, sky, (12.3, 14.4), 3., True)
        images = [axis.images[0] for axis in axes]
        self.assertEqual(len({id(image.norm) for image in images}), 1)
        for axis in axes:
            self.assertAlmostEqual(np.diff(axis.get_xlim())[0], 15.)
            self.assertAlmostEqual(np.diff(axis.get_ylim())[0], 15.)
        self.assertAlmostEqual(np.sum(images[0].get_array() - images[1].get_array()), 50.)
        self.assertAlmostEqual(np.sum(images[1].get_array() - images[2].get_array()), 40.)

    # Pass a single resolved path to the desktop viewer, including spaces in the filename.
    def test_diagnostic_viewer(self):
        messages = []
        with patch.object(diagnostic.sys, 'platform', 'linux'), patch.object(diagnostic, 'which', return_value='/usr/bin/xdg-open'), \
                patch.object(diagnostic.subprocess, 'Popen') as launch:
            path = Path('result folder') / diagnostic.FILENAME
            diagnostic.open_viewer(path, messages.append)
        self.assertEqual(launch.call_args.args[0], ['/usr/bin/xdg-open', str(path.resolve())])
        self.assertEqual(messages, [])

    # Plot only supported field crossings on the same magnitude scale as the depth table.
    def test_depth_plot_crossings(self):
        magnitude = np.linspace(20., 25., 50)
        error = np.linspace(.08, .30, 50)
        table = upper_limits.depth_table(magnitude, error, 25., 1., .2, 5.)
        with patch('matplotlib.figure.Figure.savefig', autospec=True) as saved:
            upper_limits.plot(magnitude, error, table, 'depth.png', aperture_zp=25.4)
        figure = saved.call_args.args[0]
        figure.canvas.draw()
        axis = figure.axes[0]
        self.assertEqual(axis.get_ylim(), (.10, .50))
        self.assertEqual(axis.child_axes[0].get_xlabel(), 'Calibrated magnitude')
        np.testing.assert_allclose(axis.child_axes[0].get_xlim(), np.asarray(axis.get_xlim()) + .4)
        markers = {text.get_text(): text.xy for text in axis.texts}
        self.assertEqual(markers.keys(), {'5σ', '10σ'})
        for row in table[np.isfinite(table['catalog_mag_apcor'])]:
            self.assertEqual(markers[f"{row['snr']:g}σ"], (row['catalog_mag_apcor'], row['mag_error']))

        # A sparse field still produces a plot and reports the empty zoom range.
        empty = upper_limits.depth_table(magnitude[:2], error[:2], 25., 1., np.nan, 5.)
        with patch('matplotlib.figure.Figure.savefig', autospec=True) as saved:
            upper_limits.plot(magnitude[:2], error[:2], empty, 'depth.png')
        axis = saved.call_args.args[0].axes[0]
        self.assertEqual(axis.get_xlabel(), 'Aperture magnitude (starting zeropoint)')
        self.assertEqual(axis.texts[0].get_text(), 'No measurements in this uncertainty range')
        self.assertEqual(axis.child_axes, [])

    # Check each stage through the same command invoked by the user.
    def run_stage(self, *args):
        script = Path(__file__).resolve().parents[1] / 'photpie.py'
        result = subprocess.run([sys.executable, '-B', str(script), *map(str, args)],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    # Recover the original limiting fluxes and zeropoint using only saved measurements.
    def test_refit_saved_tables(self):
        with tempfile.TemporaryDirectory(prefix='photpie-tables-') as name:
            folder = Path(name)
            # Create an old-style run with reference metadata in a sibling summary.
            magnitudes = np.linspace(17., 25., 50)
            errors = np.linspace(.035, .65, 50)
            detections = Table([magnitudes, errors, np.full(50, 5.)],
                               names=('mag_input', 'mag_err', 'radius_px'))
            detections.write(folder / 'detections.ecsv')
            Table([[24.7], [20.]], names=('starting_zp', 'flux_divisor')).write(folder / 'summary.ecsv')
            standards = Table([[1, 2, 3, 4], [18., 19., 20., 21.], [.02] * 4,
                               [17.6, 18.6, 19.6, 20.6], [.03] * 4, [True] * 4],
                              names=('id', 'mag_catalog', 'mag_catalog_err',
                                     'mag_input', 'mag_input_err', 'eligible'))
            standards.write(folder / 'calibration.ecsv')
            local = Table({'n_blank_apertures': [35, 35, 35]})
            local.meta.update({'radius_px': 5., 'blank_flux_sigma': 4.})
            local.write(folder / 'upper_limits.ecsv')

            # Check the absolute zeropoint after changing the reference and dropping an ID.
            self.run_stage('calibrate', '--table', folder / 'calibration.ecsv',
                           '-z', '25', '--exclude', '2', '--plot', folder / 'refit.png',
                           '-o', folder / 'refit.ecsv')
            refit = Table.read(folder / 'refit.ecsv')
            self.assertAlmostEqual(refit.meta['fitted_zp'], 25.1)
            np.testing.assert_array_equal(refit['used'], [True, False, True, True])
            self.assertTrue((folder / 'refit.png').read_bytes().startswith(b'\x89PNG'))

            # The catalog and local limits must both shift by the supplied zeropoint difference.
            opts = ('--detections', folder / 'detections.ecsv',
                    '--local-results', folder / 'upper_limits.ecsv')
            self.run_stage('limits', *opts, '-o', folder / 'depth.ecsv')
            self.run_stage('limits', *opts, '-z', '25.2', '-o', folder / 'shifted.ecsv')
            original = Table.read(folder / 'depth.ecsv')
            shifted = Table.read(folder / 'shifted.ecsv')
            for column in ('catalog_mag', 'local_mag'):
                self.assertTrue(np.isfinite(original[column]).all())
                np.testing.assert_allclose(shifted[column] - original[column], .5)
            np.testing.assert_array_equal(shifted['n_blank_apertures'], 35)

    # Verify a finite circular normalization independent of training stamp size and sampling.
    def test_psf_normalization(self):
        # Give the training stars extended wings and different subpixel phases.
        y, x = np.indices((100, 100))
        xy = np.array([(i + j / 100, j + i / 100) for i in (20, 50, 80) for j in (20, 50, 80)])
        data = sum(1000 * (1 + ((x - u)**2 + (y - v)**2) / 16)**-3 for u, v in xy)
        mask = np.zeros_like(data, dtype=bool)

        # Integrate the saved grid using fractional pixel overlap and the detector pixel area.
        for sampling in (1, 2):
            with self.subTest(sampling=sampling), tempfile.TemporaryDirectory() as folder:
                options = config.settings({'psf': {'oversampling': sampling, 'normalization_fwhm': 1.25}}).psf
                model, _, _ = psf.build(data, mask, xy, 4., 9, options=options)
                model, _ = psf.normalize(model, 4. * options.normalization_fwhm)
                path = Path(folder) / 'psf.fits'
                psf.write_model(path, model, 4.)
                saved, _ = psf.read_model(path)
                self.assertEqual(saved.meta['normalization_radius_px'], 5.)
                weights = CircularAperture(saved.origin, 5 * sampling).to_mask(method='exact')
                self.assertAlmostEqual(weights.multiply(saved.data).sum() / sampling**2, 1., places=12)
                self.assertGreater(saved.data.sum() / sampling**2, 1.)

                # An oversized aperture must never be silently truncated.
                with self.assertRaisesRegex(PhotometryError, 'exceeds the stamp'):
                    psf.normalize(saved, 12.)

    # Check custom PSF sampling and origin when serializing a Photutils model.
    def test_psf_roundtrip(self):
        with tempfile.TemporaryDirectory(prefix='photpie-model-') as name:
            path = Path(name) / 'psf.fits'
            y, x = np.indices((21, 21), dtype=float)
            model = ImagePSF(np.exp(-((x - 9.5)**2 + (y - 10.1)**2) / 9),
                             oversampling=(2, 3), origin=(9.5, 10.1))
            psf.write_model(path, model, 2.7)
            saved, width = psf.read_model(path)
            args = ((50, 50), [25.2], [23.8], [500.])
            np.testing.assert_array_equal(psf.render(args[0], saved, *args[1:], width),
                                          psf.render(args[0], model, *args[1:], 2.7))

    # Verify detector metadata, explicit exposure normalization, and the noise floor.
    def test_detector_metadata_and_exposure(self):
        with tempfile.TemporaryDirectory(prefix='photpie-noise-') as name:
            folder = Path(name)
            fixture(folder)
            data, header = fits.getdata(folder / 'image.fits', header=True)
            header['GAIN'], header['RON'] = 2., 8.
            path = folder / 'metadata.fits'
            fits.writeto(path, data, header)
            frame = fits_io.read_image(path, exptime=30.)
            self.assertEqual((frame.gain, frame.ron, frame.divisor), (2., 8., 30.))
            self.assertEqual(_read_noise(frame, None), (8., 'header'))
            self.assertEqual(_read_noise(frame, 2.), (2., 'override'))
            self.assertEqual(_read_noise(fits_io.read_image(folder / 'image.fits'), None), (1., 'default'))
            self.assertEqual(frame.header['EXPTIME'], 30.)
            self.assertEqual(fits.getheader(path)['EXPTIME'], 1.)
            self.assertEqual(fits_io.read_image(path, flux_units='rate', exptime=30.).divisor, 1.)

            # Use empirical sky or read noise once and add the source Poisson term.
            model = np.array([[-2., 4.]])
            np.testing.assert_array_equal(_variance(frame, model, 2., frame.gain, frame.ron)[0], [[16., 18.]])
            np.testing.assert_array_equal(_variance(frame, model, 5., frame.gain, frame.ron)[0], [[25., 27.]])
            frame.variance = np.full(model.shape, 7.)
            np.testing.assert_array_equal(_variance(frame, model, 2., 1., 15.)[0], [[7., 7.]])

    # Verify optional data bounds and the precision rule with simple examples.
    def test_psf_training_bounds_and_precision(self):
        image = np.zeros((70, 70))
        centers = np.array([[14., 14.], [29., 29.], [45., 45.]])
        for x, y in centers.astype(int):
            image[y, x] = 100.
        mask = np.zeros(image.shape, dtype=bool)
        with self.assertRaisesRegex(PhotometryError, 'Fewer than three candidate'):
            psf.build(image, mask, centers, 3., 25, datamax=99.)
        with self.assertRaisesRegex(PhotometryError, 'Fewer than three candidate'):
            psf.build(image, mask, centers, 3., 25, datamin=1.)
        self.assertEqual(quantity(.007823, .007823), '0.0078')
        self.assertEqual(quantity(21.7465, .007823), '21.7465')
        self.assertEqual(quantity(8.3684), '8.37')

    # Verify automatic, explicit, and disabled PSF-only upper thresholds.
    def test_psf_training_datamax(self):
        self.assertAlmostEqual(psf.training_datamax('20%', 49966.46404637), 9993.292809274)
        self.assertAlmostEqual(psf.training_datamax('3%', 50000.), 1500.)
        self.assertAlmostEqual(psf.training_datamax('3.5%', 50000.), 1750.)
        self.assertIsNone(psf.training_datamax('3%', None))
        self.assertIsNone(psf.training_datamax('20%', 0.))
        self.assertIsNone(psf.training_datamax('off', 50000.))
        self.assertEqual(psf.training_datamax(12000., None), 12000.)

    # Apply both the fixed and learned elongation bounds to residual PSF candidates.
    def test_refined_psf_elongation(self):
        image = np.full((150, 150), 100.)
        mask = np.zeros_like(image, dtype=bool)
        error = np.ones_like(image)
        stars = np.array([[15., 15.], [15., 45.], [45., 15.]])
        extra = Table([[80., 110., 80.], [80., 80., 115.], [3., 3., 3.], [1.01, 1.08, 1.2]],
                      names=('x', 'y', 'width', 'elongation'))
        fixed = fwhm.ElongationSelection(maximum=1.11)
        learned = fwhm.automatic_elongation(np.full(12, 1.10))
        for selection, expected in ((fixed, [0, 1]), (learned, [1])):
            with self.subTest(selection=selection), patch.object(psf, 'detect', return_value=(extra, None)), \
                    patch.object(psf, 'fit', return_value=psf.empty_fits()), \
                    patch.object(psf, 'build', return_value=(None, stars, np.ones(len(stars)))) as build:
                psf.refine(image, mask, error, None, stars, stars, 3., elongation=selection)
                np.testing.assert_array_equal(build.call_args.args[2],
                                              np.vstack((stars, sources.positions(extra)[expected])))

    # Ignore placeholder saturation cards without masking the image, and keep valid ones.
    def test_unusable_saturation_card(self):
        pixels = np.full((8, 8), 100., dtype=np.float32)
        pixels[2, 3] = 900.
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'image.fits'
            for card, masked in ((0, 0), (-1., 0), ('', 0), (500., 1)):
                with self.subTest(card=card), warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    fits.writeto(path, pixels, fits.Header({'SATURATE': card}), overwrite=True)
                    frame = fits_io.read_image(path, require_wcs=False, require_exposure=False)
                    self.assertEqual(int(frame.mask.sum()), masked)
                    self.assertEqual(frame.saturation, 500. if masked else None)
                    self.assertEqual(sum('SATURATE' in str(item.message) for item in caught), 1 - masked)

            # Never replace a science card with the primary threshold, even when it has no value.
            for card, warned in ((None, 0), (0, 1)):
                with self.subTest(extension=card), warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    primary = fits.PrimaryHDU(header=fits.Header({'SATURATE': 500.}))
                    science = fits.ImageHDU(pixels, fits.Header({'SATURATE': card}), name='SCI')
                    fits.HDUList([primary, science]).writeto(path, overwrite=True)
                    frame = fits_io.read_image(path, require_wcs=False, require_exposure=False)
                    self.assertFalse(frame.mask.any())
                    self.assertIsNone(frame.saturation)
                    self.assertEqual(sum('SATURATE' in str(item.message) for item in caught), warned)

    # Preserve the different masking rules for image statistics and photometry.
    def test_quality_and_variance_planes(self):
        with tempfile.TemporaryDirectory(prefix='photpie-quality-') as name:
            path = Path(name) / 'planes.fits'
            pixels = np.arange(16, dtype=float).reshape(4, 4)
            dq = np.zeros_like(pixels, dtype=int)
            mask = dq.copy()
            other_version = dq.copy()
            variance = np.ones_like(pixels)
            dq[0, 0] = mask[0, 1] = other_version[0, 3] = 1
            variance[0, 2] = 0

            # Pair auxiliary images by EXTVER. A table with an ancillary name is not an image.
            planes = [fits.PrimaryHDU(), fits.ImageHDU(pixels, name='SCI', ver=2),
                      fits.ImageHDU(dq, name='DQ', ver=2), fits.ImageHDU(mask, name='MASK', ver=2),
                      fits.ImageHDU(other_version, name='MASK', ver=1),
                      fits.ImageHDU(variance, name='VAR', ver=2),
                      fits.BinTableHDU(Table({'row': [1]}), name='ERR', ver=2)]
            fits.HDUList(planes).writeto(path)
            stats = fits_io.read_quality_image(path, 'SCI')
            frame = fits_io.read_image(path, 'SCI', require_wcs=False, require_exposure=False)
            np.testing.assert_array_equal(stats.data, frame.data)
            np.testing.assert_array_equal(stats.valid[0], [False, False, True, True])
            np.testing.assert_array_equal(frame.mask[0], [True, False, True, False])
            self.assertEqual(frame.noise_type, 'VAR')

    # Verify a finite Moffat asymptote and recovery of a measurable wing correction.
    def test_growth_extrapolation(self):
        radius = aperture_correction.GROWTH_RADII
        np.testing.assert_array_equal(radius, np.arange(1., 5.1, .5))
        energy = aperture_correction.encircled_energy
        inverse_beta = .45
        expected = energy(radius, inverse_beta)
        curves = np.tile(expected / expected[-1], (8, 1))
        fitted, multiplier = aperture_correction.fit_growth(curves)
        self.assertAlmostEqual(fitted, inverse_beta, places=5)
        self.assertAlmostEqual(multiplier, energy(10, inverse_beta) / expected[-1], places=5)
        large = energy(np.array([10, 100, 1.e6]), inverse_beta)
        self.assertTrue(np.all(np.diff(large) > 0))
        self.assertAlmostEqual(large[-1], 1.)
        self.assertTrue(np.isnan(aperture_correction.fit_growth(curves[:2])[1]))

    # Recover the missing flux of an analytic PSF at two core normalizations.
    def test_wing_integral(self):
        edges = np.linspace(1.5, 5., 15)
        energy = aperture_correction.encircled_energy
        for radius in (1.75, 2.):
            # The annular surface brightness is expressed per unit core flux.
            ring = np.diff(energy(edges, .4)) / (np.pi * np.diff(edges**2) * energy(radius, .4))
            wing, beta, status = aperture_correction._wing_fit([ring] * 4, edges, radius)
            expected = -2.5 * np.log10(energy(10., .4) / energy(radius, .4))
            self.assertEqual(status, 'ok')
            self.assertAlmostEqual(beta, 2.5, places=5)
            self.assertAlmostEqual(wing, expected, places=6)

        # Insufficient or negative wings must never force a positive extrapolated flux.
        for profiles in ([ring] * 2, [-ring] * 5):
            self.assertTrue(np.isnan(aperture_correction._wing_fit(profiles, edges, 2.)[0]))

    # Compare pixel measurements to an analytic Moffat and check the diagnostic sign.
    def test_wing_photometry(self):
        y, x = np.indices((240, 240))
        xy = [(60., 60.), (60., 180.), (180., 60.), (180., 180.)]
        scale = 6 / (2 * np.sqrt(2**(1 / 3) - 1))
        image = sum(1000 * (1 + ((x-i)**2 + (y-j)**2) / scale**2)**-3 for i, j in xy)
        mask = np.zeros_like(image, dtype=bool)

        # A labeled companion should not affect the fitted wings.
        labels = np.zeros_like(x)
        labels[:, 75:77] = 2
        image[:, 75:77] += 5000
        table, _ = aperture_correction.derive(image, mask, None, xy, [12.], 6.,
                                              sky_mask=labels != 0, labels=labels, norm_radius=12.)
        meta = table.meta
        self.assertEqual(meta['wing_stars'], 4)
        self.assertAlmostEqual(meta['psf_wing_correction_mag'], -.04149, delta=.004)
        self.assertEqual(meta['growth_correction_mag'], table['correction'][0])
        self.assertAlmostEqual(meta['delta_c_mag'], meta['psf_wing_correction_mag'] - table['correction'][0])

    # Compare independently calibrated standards with a known raw normalization difference.
    def test_independent_zeropoints(self):
        mag = np.arange(16., 21.)
        # Scatter shared by both methods must cancel in their difference, unlike aperture scatter.
        shared = np.array([.02, -.01, 0., .01, -.02])
        separate = np.array([.01, -.02, .02, -.02, .01])
        table = Table({'mag_catalog': mag + shared, 'mag_catalog_err': [.02] * 5,
                       'mag_input': mag - .25, 'mag_input_err': [.02] * 5, 'eligible': [True] * 5,
                       'aperture_mag_input': mag - .3125 + separate, 'aperture_mag_input_err': [.02] * 5,
                       'aperture_eligible': [True] * 5})
        # A known correction converts the PSF zeropoint to the same reference.
        table.meta.update(aperture_correction_mag=-.0625, psf_correction_mag=-.0625)
        psf_zp, psf_error, aperture_zp = calibration.fit_methods(table, 25.)
        self.assertAlmostEqual(psf_zp, 25.25)
        self.assertAlmostEqual(aperture_zp, 25.3125)
        self.assertAlmostEqual(table.meta['aperture_minus_psf_zp'], .0625)
        # Removing one of five equal weights moves the mean by a quarter of its residual.
        self.assertAlmostEqual(psf_error, np.linalg.norm(shared) / 4)
        self.assertAlmostEqual(table.meta['effective_standards'], 5.)
        self.assertAlmostEqual(table.meta['paired_scatter_mag'], np.std(separate, ddof=1))
        np.testing.assert_allclose(table['aperture_minus_psf_mag'], separate, atol=1e-12)
        messages = []
        calibration.report_comparison(table, messages.append)
        self.assertAlmostEqual(table.meta['psf_zp_10fwhm'], aperture_zp)
        self.assertAlmostEqual(table.meta['aperture_minus_psf_zp_10fwhm'], 0.)
        self.assertFalse(any(line.startswith('WARNING:') for line in messages))

        # Unidentified legacy PSF scales cannot support a comparison.
        del table.meta['psf_correction_mag']
        calibration.fit_methods(table, 25.)
        self.assertTrue(np.isnan(table.meta['aperture_minus_psf_zp_10fwhm']))
        table.meta['psf_correction_mag'] = 0.
        calibration.fit_methods(table, 25.)
        self.assertAlmostEqual(table.meta['aperture_minus_psf_zp_err'], np.linalg.norm(separate) / 4)
        # Check both signs and the strict boundary independently of fit rounding.
        table.meta['aperture_minus_psf_zp_10fwhm_err'] = .0625
        for significance in (-2.5, -2., -1.5, 1.5, 2., 2.5):
            with self.subTest(significance=significance):
                table.meta['aperture_minus_psf_zp_10fwhm'] = significance * .0625
                messages.clear()
                calibration.report_comparison(table, messages.append)
                self.assertEqual(any(message.startswith('WARNING:') for message in messages),
                                 abs(significance) > 2.)
        # Compare the same offset with larger scatter and a smaller offset with less scatter.
        table['aperture_mag_input'] = mag - .3125 + 5 * separate
        calibration.fit_methods(table, 25.)
        messages.clear()
        calibration.report_comparison(table, messages.append)
        self.assertFalse(any(message.startswith('WARNING:') for message in messages))
        table['aperture_mag_input'] = mag - .25 - .0078125 + .1 * separate
        psf_zp, psf_error, _ = calibration.fit_methods(table, 25.)
        messages.clear()
        calibration.report_comparison(table, messages.append)
        self.assertTrue(messages[-1].startswith('WARNING:'))
        table['aperture_mag_input'] = np.full(len(table), np.nan)
        self.assertEqual(calibration.fit_methods(table, 25.), (psf_zp, psf_error, None))

    # Compare saved shifts and both errors with explicit refits that leave out one standard.
    def test_zeropoint_leave_one_out(self):
        psf_delta = np.array([.04, -.05, .06, -.03, .02])
        aperture_delta = np.array([.05, -.03, .01, -.06, .04])
        sigma = np.array([.001, .01, .01, .02, .02])
        table = Table({'mag_catalog': np.full(5, 18.), 'mag_catalog_err': np.zeros(5),
                       'mag_input': 18. - psf_delta, 'mag_input_err': sigma, 'eligible': [True] * 5,
                       'aperture_mag_input': 18. - aperture_delta, 'aperture_mag_input_err': sigma[::-1],
                       'aperture_eligible': [False, True, True, True, True]})
        calibration.fit_methods(table, 25., clip_sigma=100)

        # The first star dominates only the PSF fit, so its shift must remain in the difference.
        # Refit without each used star. An unused standard cannot move the aperture zeropoint.
        def shifts(delta, error, used):
            mean = np.average(delta[used], weights=error[used]**-2)
            return np.array([np.average(delta[keep], weights=error[keep]**-2) - mean
                             for keep in (used & (np.arange(5) != i) for i in range(5))])

        psf_shift = shifts(psf_delta, sigma, np.ones(5, bool))
        aperture_shift = shifts(aperture_delta, sigma[::-1], np.arange(5) > 0)
        np.testing.assert_allclose(table['zp_shift_mag'], psf_shift, atol=1e-12)
        np.testing.assert_allclose(table['aperture_zp_shift_mag'], aperture_shift, atol=1e-12)
        self.assertAlmostEqual(table.meta['fitted_zp_err'], np.linalg.norm(psf_shift))
        self.assertAlmostEqual(table.meta['aperture_minus_psf_zp_err'], np.linalg.norm(aperture_shift - psf_shift))

    # Ignore subthreshold neighbors while keeping real close pairs and single-star fields.
    def test_nearest_significant_neighbor(self):
        xy = np.array([[0., 0.], [1., 0.], [8., 0.], [10., 0.]])
        np.testing.assert_array_equal(sources.nearest_neighbor_distance(xy), [1, 1, 2, 2])
        selected = np.array([True, False, True, True])
        np.testing.assert_array_equal(sources.nearest_neighbor_distance(xy, selected), [8, 1, 2, 2])
        np.testing.assert_array_equal(sources.nearest_neighbor_distance(xy[:1]), [np.inf])
        self.assertEqual(len(sources.nearest_neighbor_distance(xy[:0])), 0)

    # Train a PSF without standards or a target, then recover the requested injected amplitude.
    def test_psf_and_inject(self):
        with tempfile.TemporaryDirectory(prefix='photpie-inject-') as name:
            folder = Path(name)
            fixture(folder)
            pixels, header = fits.getdata(folder / 'image.fits', header=True)
            image = folder / 'model_input.fits'
            fits.writeto(image, pixels)
            model_path = folder / 'psf.fits'
            output = folder / 'injected.fits'
            self.run_stage('psf', '-i', image, '-o', model_path, '--stars', folder / 'training.ecsv')
            self.assertGreaterEqual(len(Table.read(folder / 'training.ecsv')), 3)

            # Use a science extension with its own mask to exercise FITS copy and exposure handling.
            quality = np.zeros_like(pixels, dtype=np.int16)
            quality[129, 130] = 1
            header['EXPTIME'] = 20.
            source = folder / 'multi.fits'
            fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(pixels, header, name='SCI'),
                          fits.ImageHDU(quality, name='DQ')]).writeto(source)
            xy = np.array([[131.2, 128.7]])
            amplitude = 1000.
            magnitude = 25. - 2.5 * np.log10(amplitude / 20.)
            stars = folder / 'artificial.txt'
            np.savetxt(stars, np.column_stack((xy + 1, [magnitude])))
            self.run_stage('inject', '-i', source, '--hdu', 'SCI', '--psf', model_path,
                           '--stars', stars, '-z', '25', '-o', output)
            np.testing.assert_array_equal(fits.getdata(output, 'DQ'), quality)
            signal = fits.getdata(output, 'SCI') - fits.getdata(source, 'SCI')
            self.assertEqual(signal[129, 130], 0.)

            # Fit the injected difference image using the same model amplitude convention.
            model, width = psf.read_model(model_path)
            fitted = psf.fit(signal, quality != 0, np.ones_like(signal), model, xy, width)
            self.assertTrue(psf.usable(fitted)[0])
            self.assertAlmostEqual(fitted['flux_fit'][0], amplitude, places=5)

            # Exercise the pixel branch with the real fitter and inspect its input shape.
            options = config.settings({'psf': {'fit_half_width_px': 3.5, 'fit_transition_px': width}}).psf
            with patch.object(psf, 'PSFPhotometry', wraps=psf.PSFPhotometry) as fitter:
                fitted = psf.fit(signal, quality != 0, np.ones_like(signal), model, xy, width, options=options)
                self.assertEqual(fitter.call_args.args[1], 9)
                self.assertTrue(psf.usable(fitted)[0])
