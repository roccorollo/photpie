"""Deterministic regression checks for photometry and calibration."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from photpie_lib import calibration as zeropoint_fit, catalog, config, fits_io


# Generate stars of known flux, plus an optional contaminant and removal-list source.
def fixture(folder):
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = [30., -20.]
    wcs.wcs.crpix = [230., 230.]
    wcs.wcs.cdelt = np.array([-.24, .24]) / 3600.
    yy, xx = np.mgrid[:460, :460]
    pixels = np.random.default_rng(42).normal(100., 1.5, xx.shape)
    sigma = 1.8

    # Integrate each analytic model to its supplied total flux.
    def add(x, y, flux):
        pixels[:] += flux / (2 * np.pi * sigma**2) * np.exp(-((xx-x)**2 + (yy-y)**2) / (2*sigma**2))
        return wcs.pixel_to_world(x, y).icrs

    rows = []
    for y in range(55, 406, 80):
        for x in range(55, 406, 80):
            flux = 16000 + 900 * len(rows)
            sky = add(x + .2, y + .3, flux)
            rows.append(f'{sky.ra.deg} {sky.dec.deg} {25 - 2.5 * np.log10(flux)} .025')
    target = add(214.25, 176.1, 1800)
    contaminant = add(202.5, 177.1, 4000)
    removed = add(223.4, 190.6, 6000)
    header = wcs.to_header()
    header['EXPTIME'] = 1.
    fits.writeto(folder / 'image.fits', pixels, header)
    (folder / 'standards.txt').write_text('\n'.join(rows) + '\n')
    (folder / 'remove.txt').write_text(f'{removed.ra.deg}\t{removed.dec.deg}\n')
    return target, contaminant


# Exercise the public CLI and read its published products.
class PhotometryTests(unittest.TestCase):
    # Verify a generated template, path resolution, CLI precedence, and applied science settings.
    def test_config_workflow(self):
        with tempfile.TemporaryDirectory(prefix='photpie-config-test-') as name:
            folder = Path(name)
            target, _ = fixture(folder)
            fits.setval(folder / 'image.fits', 'SATURATE', value=50000.)
            script = Path(__file__).resolve().parents[1] / 'photpie.py'
            command = [sys.executable, '-B', str(script), '--config']
            subprocess.run(command, cwd=folder, capture_output=True, check=True)
            generated = folder / 'photpie.toml'
            tokens, settings = config.load(generated)
            self.assertEqual(tokens, [])
            self.assertEqual(settings.psf.flux_aperture_fwhm, 2.)
            self.assertEqual(settings.psf.normalization_fwhm, 2.)
            self.assertEqual(settings.psf.datamax, '20%')
            # Keep standard calibration on the map while fitting local sky for other roles.
            for role in ('target', 'contaminant', 'standards', 'subtract_list'):
                key = 'background_' + role
                self.assertIn(key + ' = ', generated.read_text())
                self.assertEqual(getattr(settings.psf, key), 'map' if role == 'standards' else 'constant')
            self.assertIn('datamax = "20%"', generated.read_text())
            self.assertEqual(settings.seeing.min_area, 9)
            self.assertEqual(settings.seeing.peak_sigma, 10.)
            self.assertEqual(settings.seeing.min_stars, 10)
            self.assertEqual(settings.psf.refined_max_stars, 25)
            self.assertEqual(settings.psf.oversampling, 1)
            self.assertNotIn('oversampling', generated.read_text())
            self.assertEqual(settings.centering.target, 'com')
            self.assertEqual(settings.centering.contaminant, 'com')
            self.assertEqual(settings.centering.max_distance_fwhm, 3.)
            self.assertNotIn('cbox_px', generated.read_text())
            self.assertEqual(settings.aperture.depth_fwhm, 1.5)
            self.assertNotEqual(subprocess.run(command, cwd=folder, capture_output=True).returncode, 0)
            full_folder = folder / 'full'
            full_folder.mkdir()
            subprocess.run([*command, 'full'], cwd=full_folder, capture_output=True, check=True)
            full_template = full_folder / 'photpie.toml'
            full_tokens, full_settings = config.load(full_template)
            self.assertEqual(full_tokens, tokens)
            self.assertEqual(full_settings, settings)
            self.assertIn('oversampling = 1', full_template.read_text())
            self.assertEqual(settings.isolation.weight, 'cubic')
            self.assertIn('weight = "cubic"', full_template.read_text())
            self.assertIn('# aperture_isolation_fwhm = 4.0', full_template.read_text())
            self.assertNotIn('aperture_isolation_fwhm', generated.read_text())
            for section, keys in config.FULL_TEMPLATE_FIELDS.items():
                compact = generated.read_text().split(f'[{section}]\n', 1)[1].split('\n[', 1)[0]
                complete = full_template.read_text().split(f'[{section}]\n', 1)[1].split('\n[', 1)[0]
                for key in keys:
                    self.assertNotIn(f'{key} =', compact)
                    self.assertIn(f'{key} =', complete)
            self.assertIn('min_area =', generated.read_text().split('[detection]\n', 1)[1])

            # Run from outside the config directory and override the file's target and zeropoint.
            file = folder / 'run.toml'
            file.write_text(
                '[run]\nimage = "image.fits"\nstandards = "standards.txt"\nzeropoint = 20.0\n'
                'coordinates = [1.0, 0.0]\noutput = "measurements"\nfull = true\nplot = true\n'
                '[detection]\nthreshold_sigma = 1.7\nmin_area = 5\n'
                '[isolation]\nweight = "moffat"\n'
                '[psf]\nstamp_fwhm = 2.3\nnormalization_fwhm = 1.75\noversampling = 1\ndatamax = "3%"\n'
                '[centering]\ntarget = "fixed"\ncontaminant = "gaussian"\ntarget_cbox_fwhm = 2.0\n'
                '[aperture]\nradii_fwhm = []\nradii_arcsec = []\nradii_px = [5.0, 4.0]\n'
                'annulus_inner_fwhm = 5.5\nannulus_width_fwhm = 2.5\ndepth_fwhm = 1.4\n'
                '[calibration]\nmatch_arcsec = 0.8\nclip_sigma = 4.0\n')
            position = [str(target.ra.deg), str(target.dec.deg)]
            result = subprocess.run([*command, str(file), '-z', '24.7', '-c', *position, '-e', '1.29'],
                                    capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stderr)
            output = folder / 'measurements'
            self.assertEqual(Table.read(output / 'summary.ecsv').meta['psf_isolation_weight'], 'moffat')
            target = Table.read(output / 'target.ecsv')
            calibration = Table.read(output / 'calibration.ecsv')
            limits = Table.read(output / 'upper_limits.ecsv')
            model_header = fits.getheader(output / 'psf.fits')
            fwhm = model_header['FWHMPIX']
            np.testing.assert_array_equal(target['radius_px'][:-1], [4., 5.])
            self.assertTrue((output / 'diagnostic.png').read_bytes().startswith(b'\x89PNG'))
            self.assertAlmostEqual(target['x'][-1], 214.25)
            self.assertAlmostEqual(target['y'][-1], 176.1)
            # Reconstruct corrected aperture magnitudes directly from the measured counts.
            selected = calibration[calibration['aperture_used']]
            meta = calibration.meta
            self.assertAlmostEqual(meta['aperture_radius_px'], 2 * fwhm)
            raw = 24.7 - 2.5 * np.log10(selected['aperture_flux'] / fits.getval(folder / 'image.fits', 'EXPTIME'))
            corrected = raw + meta['aperture_correction_mag']
            np.testing.assert_allclose(selected['aperture_mag_input'], corrected, rtol=0, atol=1e-10)

            # Compare the two independent fits after applying the correction exactly once.
            weights = 1 / (selected['aperture_mag_input_err']**2 + selected['mag_catalog_err']**2)
            offset = np.average(selected['mag_catalog'] - corrected, weights=weights)
            self.assertAlmostEqual(meta['aperture_minus_psf_zp'], 24.7 + offset - meta['fitted_zp'])

            # Convert from the custom PSF radius, independently of the calibration aperture.
            corrections = Table.read(output / 'aperture_corrections.ecsv')
            match = np.isclose(corrections['radius_px'], 1.75 * fwhm)
            self.assertEqual(match.sum(), 1)
            self.assertAlmostEqual(meta['growth_correction_mag'], corrections['correction'][match][0])
            self.assertIn('delta_c_mag', meta)
            expected = meta['fitted_zp'] - corrections['correction'][match][0]
            self.assertAlmostEqual(meta['psf_zp_10fwhm'], expected)
            self.assertAlmostEqual(meta['aperture_minus_psf_zp_10fwhm'], 24.7 + offset - expected)
            self.assertAlmostEqual(calibration.meta['starting_zp'], 24.7)
            self.assertAlmostEqual(calibration.meta['match_radius_arcsec'], .8)
            self.assertEqual(calibration.meta['match_radius_mode'], 'fixed')
            self.assertAlmostEqual(calibration.meta['clip_sigma'], 4.)
            self.assertAlmostEqual(limits.meta['radius_px'], 1.4 * fwhm)
            for name in ('psf_initial.fits', 'psf.fits'):
                self.assertAlmostEqual(fits.getval(output / name, 'PSFNORM'), 1.75 * fwhm)
            self.assertEqual(model_header['PSFHWID'], int(np.ceil(2.3 * fwhm + 1)))
            self.assertIn('threshold 1.7x filtered RMS', result.stderr)
            self.assertIn('major/minor < 1.29', result.stderr)
            self.assertIn('New stars require 1 <= major/minor < 1.29.', result.stderr)
            self.assertIn('PSF training datamax: 1.5e+03 input units above the sky (3% of saturation)', result.stderr)

    # Verify whole floats become integers without silently rounding fractional counts.
    def test_integer_settings(self):
        for section, keys in [('seeing', ('min_area', 'min_stars')), ('detection', ('min_area',)),
                              ('psf', ('max_iters', 'oversampling', 'initial_max_stars', 'refined_max_stars')),
                              ('centering', ('target_cbox_px', 'contaminant_cbox_px', 'max_iters'))]:
            for key in keys:
                with self.subTest(section=section, key=key):
                    settings = config.settings({section: {key: 3.0}})
                    self.assertIs(type(getattr(getattr(settings, section), key)), int)
                    with self.assertRaises(ValueError):
                        config.settings({section: {key: 3.5}})

        # HDU indices reach the CLI as integer strings, while names stay intact.
        for value, expected in [(3.0, '3'), ('SCI', 'SCI')]:
            self.assertEqual(config._run_arguments({'hdu': value}, Path()), ['--hdu', expected])
        with self.assertRaises(ValueError):
            config._run_arguments({'hdu': 3.5}, Path())

    # Reject misspellings and unsupported numeric values rather than silently ignoring them.
    def test_invalid_config(self):
        for data, error in (
                ({'seeing': {'isolation_width': 2.}}, 'Unknown setting seeing.isolation_width'),
                ({'detection': {'min_area': True}}, 'Invalid value'),
                ({'psf': {'datamin': 1., 'datamax': 0.}}, 'must be less than'),
                ({'psf': {'datamax': '-3%'}}, 'Invalid value'),
                ({'psf': {'datamax': '101%'}}, 'Invalid value'),
                ({'psf': {'datamax': 'nan%'}}, 'Invalid value'),
                ({'psf': {'datamax': 'three%'}}, 'Invalid value'),
                ({'centering': {'cbox_px': 4}}, 'Invalid value'),
                ({'centering': {'cbox_px': 7.5}}, 'Invalid value'),
                ({'centering': {'standards': 'fixed'}}, 'Unknown setting'),
                ({'centering': {'subtract_list': 'fixed'}}, 'Unknown setting'),
                ({'centering': {'max_distance_fwhm': 0}}, 'Invalid value'),
                ({'centering': {'cbox_fwhm': 0}}, 'Invalid value'),
                ({'psf': {'background_target': 'unknown'}}, 'Invalid value'),
                ({'psf': {'fit_half_width_px': 0}}, 'Invalid value'),
                ({'seeing': {'isolation_widths': 0}}, 'Invalid value'),
                ({'isolation': {'training_fwhm': 0.0}}, 'Invalid value'),
                ({'centering': {'cbox_px': 1}}, 'Invalid value'),
                ({'centering': {'target': 'invalid'}}, 'Invalid value')):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, error):
                config.settings(data)

    # Protect negative coordinates in every accepted notation without touching option flags.
    def test_negative_coordinates(self):
        from photpie_lib.cli import coordinate_arguments

        for value in ('-1e-05', '-2.5E-5', '-.5e-5', '-5:00:00', '-5d00m00s', '-5 00 00'):
            self.assertEqual(coordinate_arguments([value]), [' ' + value])
        unchanged = ['-12.5', '-5', '-e', '-gc', '--exptime', '10']
        self.assertEqual(coordinate_arguments(unchanged), unchanged)
        coordinate = fits_io.sky_pair('1e-05', ' -1e-05')
        self.assertAlmostEqual(coordinate.ra.deg, 1e-5, places=12)
        self.assertAlmostEqual(coordinate.dec.deg, -1e-5, places=12)
        self.assertAlmostEqual(fits_io.sky_pair('10deg', '-5deg').dec.deg, -5.)
        with self.assertRaises(ValueError):
            fits_io.sky_pair('1e400', '10')

    # Check that the inferred radius follows the scatter and preserves explicit and sparse-field modes.
    def test_adaptive_match_radius(self):
        precise = np.linspace(.08, .20, 12)
        scattered = np.linspace(.3, .7, 12)
        tight, mode, count = zeropoint_fit.match_radius(precise, .7)
        loose, _, _ = zeropoint_fit.match_radius(np.r_[scattered, 2.8], 1.5)
        self.assertEqual((mode, count), ('adaptive', 12))
        self.assertLess(tight, loose)
        self.assertLess(loose, 1.5)
        self.assertEqual(zeropoint_fit.match_radius(precise[:5], .7), (1., 'fallback', 5))
        self.assertEqual(zeropoint_fit.match_radius(precise, .7, fixed=.6), (.6, 'fixed', 0))

    # Exercise the external command, optical fallback, and provenance through the public CLI.
    def test_downloaded_standards(self):
        with tempfile.TemporaryDirectory(prefix='photpie-catalog-test-') as name:
            folder = Path(name)
            target, _ = fixture(folder)
            image = folder / 'image.fits'
            fits.setval(image, 'FILTER', value='r-SLOAN')
            downloader = folder / 'get_cat.py'
            # Simulate one failed survey, one without coverage, and a usable final catalog.
            downloader.write_text(
                '#!/usr/bin/env python3\n'
                'from pathlib import Path\n'
                'import sys\n'
                'args = sys.argv\n'
                'if "--help" in args:\n'
                '    print("  -s SURVEY, --survey SURVEY  ps/panstarrs, ls/legacy, sm/skymapper")\n'
                '    raise SystemExit(0)\n'
                'survey = args[args.index("-s") + 1]\n'
                'assert args[args.index("-b") + 1] == "r"\n'
                'assert 1.30 < float(args[args.index("-r") + 1]) < 1.31\n'
                'ra, dec = map(float, args[args.index("-c") + 1:args.index("-c") + 3])\n'
                'assert abs(ra - 30.) < .001 and abs(dec + 20.) < .001\n'
                'if survey == "ps":\n'
                '    raise SystemExit("test service failure")\n'
                'path = Path(args[args.index("-o") + 1])\n'
                'rows = Path(__file__).with_name("standards.txt").read_text()\n'
                'path.write_text(rows if survey == "sm" else "31 -21 16 .025\\n")\n')
            downloader.chmod(0o755)
            script = Path(__file__).resolve().parents[1] / 'photpie.py'
            output = folder / 'result'
            result = subprocess.run(
                [sys.executable, '-B', str(script), '-i', str(image), '-gc',
                 '-c', str(target.ra.deg), str(target.dec.deg), '-o', str(output)],
                env={**os.environ, 'PATH': str(folder) + os.pathsep + os.environ.get('PATH', '')},
                capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stderr)
            attempts = [line.rsplit('trying ', 1)[1] for line in result.stderr.splitlines() if 'trying ' in line]
            self.assertEqual(attempts, ['ps r.', 'ls r.', 'sm r.'])
            calibration = Table.read(output / 'calibration.ecsv')
            self.assertEqual(calibration.meta['catalog_survey'], 'sm')
            self.assertEqual(calibration.meta['catalog_band'], 'r')
            self.assertEqual(calibration.meta['starting_zp'], 0.0)
            self.assertAlmostEqual(calibration.meta['fitted_zp'], 25., delta=.04)

    # Keep similarly named filters in distinct systems and honor advertised Rubin support.
    def test_download_filter_and_priority(self):
        self.assertIsNone(catalog._normalize_filter('R'))
        self.assertIsNone(catalog._normalize_filter('I'))
        self.assertEqual(catalog._normalize_filter('i_sdss'), 'i')
        self.assertEqual(catalog._normalize_filter('Ks'), 'K')
        self.assertEqual(catalog._survey_order('K', []), ('uhs', 'vhs', '2m'))
        self.assertEqual(catalog._survey_order('y', []), ('ps',))
        self.assertEqual(catalog._survey_order('Y', []), ('vhs', 'ukidss'))
        command = [sys.executable, '-c', 'print("  -s SURVEY, --survey SURVEY  ps/panstarrs,\\n'
                   '                        rubin/lsst\\n  -b BAND, --band BAND  photometric band")']
        self.assertEqual(catalog._survey_order('r', command), ('rubin', 'ps', 'ls', 'sm'))

    # Display a verified reference system or an unambiguous single-band FITS label.
    def test_diagnostic_reference(self):
        from types import SimpleNamespace

        frame = SimpleNamespace(header=fits.Header({'FILTER': 'r-SLOAN'}), hdu_index=0)
        self.assertEqual(catalog.diagnostic_reference(frame, None, {}), 'r')
        self.assertEqual(catalog.diagnostic_reference(frame, None, {'catalog_band': 'r', 'catalog_survey': 'ps'}),
                         'r · Pan-STARRS1')
        frame.header['FILTER'] = 'F606W'
        self.assertEqual(catalog.diagnostic_reference(frame, None, {}), 'F606W')
        del frame.header['FILTER']
        frame.header['FILTERS'] = 'u,g,r,i,z'
        self.assertIsNone(catalog.diagnostic_reference(frame, None, {}))

    # Check target-only and contaminant-plus-list flows against known fluxes.
    def test_synthetic_workflow(self):
        with tempfile.TemporaryDirectory(prefix='photpie-synthetic-') as name:
            folder = Path(name)
            target, contaminant = fixture(folder)
            script = Path(__file__).resolve().parents[1] / 'photpie.py'
            common = [sys.executable, '-B', str(script), '-i', str(folder / 'image.fits'), '-z', '24.7']
            standards = str(folder / 'standards.txt')
            position = [target.ra.to_string(unit='hourangle', sep=':'),
                        target.dec.to_string(unit='deg', sep=':', alwayssign=True)]
            clean_options = ['--standards', standards, '--flux-units', 'rate',
                             '--subtract-list', str(folder / 'remove.txt'),
                             '--coordinates', str(contaminant.ra.deg), str(contaminant.dec.deg),
                             '--source', *position]
            configs = {'plain': ['-s', standards, '-c', *position],
                       'clean': [*clean_options, '-p'], 'full': [*clean_options, '--full']}
            for run, options in configs.items():
                with self.subTest(run=run):
                    clean = run != 'plain'
                    full = run == 'full'
                    # Check the default folder for the plain run and explicit paths for the others.
                    out = folder / (run if clean else 'photpie_image')
                    output_options = ['-o', str(out)] if clean else []
                    result = subprocess.run([*common, *output_options, *options], cwd=folder,
                                            text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    calibration = Table.read(out / 'calibration.ecsv')
                    psf_header = fits.getheader(out / 'psf.fits')
                    self.assertIn('stars used for FWHM', result.stderr)
                    self.assertIn('\n\nSeeing selection:', result.stderr)
                    self.assertRegex(result.stderr, r'Sky RMS:[^\n]+\n\nDetection:')
                    self.assertRegex(result.stderr, r'Initial source catalog:[^\n]+\n\nInitial PSF:')
                    self.assertRegex(result.stderr, r'PSF adopted \([^\n]+\n\nStandards match radius:')
                    self.assertRegex(result.stderr, r'Calibration residual RMS:[^\n]+\n\n(Target|Subtraction list):')
                    self.assertRegex(result.stdout, r'\n\n\s*method\b')
                    self.assertRegex(result.stdout, r'\n\n\s*snr\b')
                    self.assertIn('Elongation (fixed):', result.stderr)
                    self.assertIn('Seeing constraints:', result.stderr)
                    self.assertIn('PSF adopted (', result.stderr)
                    self.assertIn('stellar peaks', result.stderr)
                    self.assertIn('Standards match radius: 0.2 arcsec (adaptive', result.stderr)
                    self.assertEqual(calibration.meta['match_radius_mode'], 'adaptive')
                    self.assertIn(f'{calibration["used"].sum()} used in the zeropoint fit', result.stderr)
                    self.assertEqual('Contaminant: fitted and subtracted.' in result.stderr, clean)
                    self.assertAlmostEqual(psf_header['FWHMPIX'], 2.35482 * 1.8, delta=.15)
                    self.assertAlmostEqual(calibration.meta['fitted_zp'], 25.0, delta=.12, msg=result.stderr)
                    self.assertGreaterEqual(calibration['used'].sum(), 16)
                    self.assertGreaterEqual(calibration['aperture_used'].sum(), 16)
                    self.assertAlmostEqual(calibration.meta['aperture_fitted_zp'], 25.0, delta=.04)
                    self.assertAlmostEqual(calibration.meta['aperture_reference_px'], 10. * psf_header['FWHMPIX'])
                    report = Table.read(out / 'target.ecsv')
                    self.assertIn('mag_apcor', report.colnames)
                    self.assertAlmostEqual(report['area_px2'][0], np.pi * report['radius_px'][0]**2)
                    self.assertTrue(np.isnan(report['area_px2'][-1]))
                    self.assertTrue(np.isnan(report['aperture_sum'][-1]))
                    self.assertEqual(report['method'][-1], 'psf')
                    self.assertTrue(np.isnan(report['mag_apcor'][-1]))
                    apos = np.asarray(report['method'] == 'aperture')
                    np.testing.assert_allclose(report['mag_calibrated'][apos],
                                               report['mag_apcor'][apos] + calibration.meta['aperture_fitted_zp'] - 24.7)
                    np.testing.assert_allclose(report['mag_calibrated_aperture'][apos],
                                               report['mag_input'][apos] + calibration.meta['aperture_fitted_zp'] - 24.7)
                    self.assertTrue(np.all(np.diff(report['radius_px'][:-1]) >= 0))
                    np.testing.assert_allclose(report['flux'][:-1],
                                               report['aperture_sum'][:-1] - report['area_px2'][:-1] * report['sky'][:-1])
                    self.assertAlmostEqual(report['flux'][-1], 1800., delta=180.)
                    expected_label = 'flux_rate' if clean else 'flux_counts'
                    header = next(line.split() for line in result.stdout.splitlines()
                                  if expected_label in line)
                    self.assertEqual(header[2:6], ['area_px2', 'sky', 'aperture_sum', expected_label])
                    row = next(line.split() for line in result.stdout.splitlines()
                               if line.lstrip().startswith('aperture '))
                    self.assertEqual(float(row[1]), float(format(report['radius_px'][0], '.3g')))
                    self.assertEqual(float(row[2]), float(format(report['area_px2'][0], '.3g')))
                    places = 1 - int(format(report['mag_err'][0], '.1e').split('e')[1])
                    self.assertEqual(row[6], f"{report['mag_input'][0]:.{places}f}")
                    self.assertEqual(row[7], f"{report['mag_err'][0]:.{places}f}")
                    self.assertAlmostEqual(report['mag_calibrated'][-1], 25. - 2.5 * np.log10(1800.), delta=.12)
                    self.assertEqual((out / 'contaminant.ecsv').is_file(), clean)
                    self.assertEqual((out / 'target_image.fits').is_file(), clean)
                    footer = (out / 'target.ecsv').read_text()
                    self.assertIn('\n\n\n\n# Run summary\n', footer)
                    self.assertEqual(len(report), 9)
                    self.assertIn('Calibration residual RMS:', result.stderr)
                    self.assertIn('# version ', footer)
                    self.assertTrue(np.all(calibration['nearest_neighbor_px'][calibration['eligible']]
                                           > calibration.meta['psf_isolation_px']))
                    self.assertTrue(np.all(calibration['nearest_neighbor_px'][calibration['aperture_eligible']]
                                           > calibration.meta['aperture_isolation_px']))
                    self.assertGreater(calibration.meta['aperture_minus_psf_zp_err'], 0.)
                    used = calibration[calibration['used']]
                    weights = 1 / (used['mag_catalog_err']**2 + used['mag_input_err']**2)
                    residual = used['residual_mag']
                    self.assertAlmostEqual(calibration.meta['residual_rms_mag'], np.sqrt(np.mean(residual**2)))
                    self.assertAlmostEqual(calibration.meta['reduced_chi2'],
                                           np.sum(weights * residual**2) / (len(used) - 1))
                    expected_files = {'psf.fits', 'target.ecsv', 'calibration.ecsv', 'calibration.png', 'depth.png'}
                    if clean:
                        expected_files.update({'target_image.fits', 'contaminant.ecsv', 'subtraction_list.ecsv'})
                    if '-p' in options:
                        expected_files.update({'diagnostic.png', 'selection.png'})
                        self.assertTrue((out / 'diagnostic.png').read_bytes().startswith(b'\x89PNG'))
                    if full:
                        summary = Table.read(out / 'summary.ecsv')[0]
                        self.assertEqual(summary['fitted_zp'], calibration.meta['fitted_zp'])
                        self.assertIn(f'{summary["seeing_stars"]} stars used for FWHM', result.stderr)
                        self.assertIn(f'PSF adopted ({summary["psf_pass"]}): {summary["psf_stars"]} stars used', result.stderr)
                        expected_files.update({'summary.ecsv', 'detections.ecsv', 'psf_initial.fits', 'target_residual.fits', 'after_subtraction_list.fits',
                                               'aperture_corrections.ecsv', 'upper_limits.ecsv', 'psf_stars.ecsv'})
                        if summary['psf_pass'] == 'refined':
                            expected_files.update({'psf_first_residual.fits', 'psf_training_image.fits'})
                    self.assertEqual({path.name for path in out.iterdir()}, expected_files)
                    if clean:
                        removed = Table.read(out / 'subtraction_list.ecsv')
                        self.assertAlmostEqual(removed['flux_fit'][0], 6000., delta=600.)
                        with fits.open(folder / 'image.fits') as original, fits.open(out / 'target_image.fits') as final:
                            self.assertAlmostEqual(original[0].data[55, 55], final[0].data[55, 55], delta=.01)
                    if full:
                        detections = Table.read(out / 'detections.ecsv')
                        np.testing.assert_allclose(detections['aperture_flux'],
                                                   detections['aperture_sum'] - detections['area_px2'] * detections['sky'],
                                                   atol=1e-10)
                        corrections = Table.read(out / 'aperture_corrections.ecsv')
                        self.assertAlmostEqual(corrections.meta['growth_outer_radius_px'], 5. * summary['fwhm_px'])
                        np.testing.assert_allclose(corrections['reference_px'][:-1], 10. * summary['fwhm_px'])
                        depths = Table.read(out / 'upper_limits.ecsv')
                        np.testing.assert_allclose(depths['mag_error'], (2.5 / np.log(10.)) / np.array([3, 5, 10]))
                        self.assertTrue(np.isfinite(depths['local_mag']).all())
                    self.assertTrue((out / 'calibration.png').read_bytes().startswith(b'\x89PNG'))
                    self.assertTrue((out / 'depth.png').read_bytes().startswith(b'\x89PNG'))
