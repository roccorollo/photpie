"""Download photometric standards for a FITS image with get_cat.py."""
from __future__ import annotations

from pathlib import Path
import re
from shutil import which
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits

from . import PhotometryError, fits_io
from .calibration import MIN_STANDARDS
from .reporting import quantity


# Use get_cat survey codes and distinguish optical y from near-infrared Y.
OPTICAL_SURVEYS = ('ps', 'ls', 'sm')
NIR_SURVEYS = ('uhs', 'vhs', '2m')
OTHER_SURVEYS = {'u': ('sdss', 'sm'), 'y': ('ps',), 'Y': ('vhs', 'ukidss')}
SURVEY_NAMES = {'ps': 'Pan-STARRS1', 'ls': 'Legacy Surveys', 'sm': 'SkyMapper',
                'uhs': 'UHS', 'vhs': 'VHS', '2m': '2MASS', 'sdss': 'SDSS', 'ukidss': 'UKIDSS',
                'rubin': 'Rubin', 'lsst': 'Rubin'}
FILTER_KEYS = ('FILTER', 'BAND', 'BANDPASS', 'FILTER1', 'FILTER2',
               'ESO INS FILT1 NAME', 'ESO INS FILT2 NAME')
INACTIVE_FILTERS = {'clear', 'open', 'none', 'empty', 'blank', 'unknown', 'undefined'}


# Interpret common broadband labels without folding Johnson-Cousins R/I into Sloan r/i.
def _normalize_filter(value):
    label = value.strip()
    if label in ('u', 'g', 'r', 'i', 'z', 'y', 'Y'):
        return label
    label = re.sub(r'[\s_-]+', '', label.lower())
    if label in ('j', 'h', 'k', 'ks', 'kshort'):
        return {'ks': 'K', 'kshort': 'K'}.get(label, label.upper())
    match = re.fullmatch(r"(?:sloan|sdss)([ugriz])|([ugriz])(?:sloan|sdss|['′])", label)
    if match:
        return match.group(1) or match.group(2)
    if label in ('ps1y', 'yps1'):
        return 'y'
    return None


# Read active filter labels from the selected science HDU or its primary-header fallback.
def _filter_labels(frame, image):
    header = frame.header
    # Read a primary header only if the science extension lacks an active filter card.
    for index in dict.fromkeys((frame.hdu_index, 0)):
        if index != frame.hdu_index:
            header = fits.getheader(image, 0)
        values = [str(header[key]).strip() for key in FILTER_KEYS if key in header and header[key] is not None]
        active = [value for value in values if value and value.lower() not in INACTIVE_FILTERS]
        if not active and header.get('FILTERS'):
            active = [str(header['FILTERS']).strip()]
        if active:
            return active
    return []


# Recognize a single supported band even when several FITS cards express it.
def _single_band(labels):
    bands = {_normalize_filter(value) for value in labels}
    return bands.pop() if len(bands) == 1 and None not in bands else None


# Enforce a supported and unambiguous band only for automated downloads.
def _image_filter(frame, image, override):
    if override is not None:
        band = _normalize_filter(override)
        if band is None:
            raise PhotometryError(f'Unsupported --catalog-filter {override!r}; use --standards')
        return band
    labels = _filter_labels(frame, image)
    if labels:
        band = _single_band(labels)
        if band is not None:
            return band
        raise PhotometryError(f'Unsupported or ambiguous FITS filter ({", ".join(labels)}); '
                              'use --catalog-filter BAND or --standards')
    raise PhotometryError('No single-band FITS filter found; use --catalog-filter BAND or --standards')


# Display the known reference system or a single FITS filter for manually supplied standards.
def diagnostic_reference(frame, image, metadata):
    survey, band = metadata.get('catalog_survey'), metadata.get('catalog_band')
    if survey is not None and band is not None:
        return f'{band} · {SURVEY_NAMES.get(survey, survey)}'
    labels = _filter_labels(frame, image)
    band = _single_band(labels)
    if band is not None:
        return band
    if len(set(labels)) == 1 and re.fullmatch(r"[\w.′'-]+", labels[0]):
        return labels[0]
    return None


# Use the geometric image center and a cone enclosing the sampled WCS perimeter.
def _image_cone(frame):
    ny, nx = frame.data.shape
    center = frame.wcs.pixel_to_world((nx - 1) / 2, (ny - 1) / 2).icrs
    x, y = np.linspace(-.5, nx - .5, 9), np.linspace(-.5, ny - .5, 9)
    border = frame.wcs.pixel_to_world(
        np.r_[x, x, np.full_like(y, x[0]), np.full_like(y, x[-1])],
        np.r_[np.full_like(x, y[0]), np.full_like(x, y[-1]), y, y])
    radius = float(center.separation(border).arcmin.max())
    if not np.isfinite([center.ra.deg, center.dec.deg, radius]).all() or radius <= 0:
        raise PhotometryError('Could not determine a finite catalog search cone from the image WCS')
    return center, radius


# Include Rubin when the downloader lists it as a supported survey.
def _survey_order(band, command):
    if band in 'JHK':
        return NIR_SURVEYS
    if band in OTHER_SURVEYS:
        return OTHER_SURVEYS[band]
    help_result = subprocess.run([*command, '--help'], capture_output=True, text=True, timeout=15)
    # Match the survey option's help block and pass the advertised Rubin alias unchanged.
    survey_help = re.search(r'--survey SURVEY([^\n]*(?:\n +[^\s-][^\n]*)*)', help_result.stdout)
    rubin = re.search(r'\b(rubin|lsst)\b', survey_help[1], re.I) if survey_help else None
    return (rubin[1].lower(), *OPTICAL_SURVEYS) if rubin else OPTICAL_SURVEYS


# Query catalogs in priority order and return the first with enough standards on the detector.
def download(frame, image, override, report):
    executable = which('get_cat.py')
    if executable is None:
        raise PhotometryError('--getcat requires get_cat.py on PATH; install get_cat.py or use --standards')
    band = _image_filter(frame, image, override)
    center, radius = _image_cone(frame)
    command = [sys.executable, executable]
    try:
        surveys = _survey_order(band, command)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise PhotometryError(f'Could not inspect get_cat.py: {error}') from error
    report(f'Catalog download: filter {band}, search radius {quantity(radius)} arcmin.')

    # Keep incomplete downloads out of the results and reuse the normal standards parser.
    ny, nx = frame.data.shape
    with TemporaryDirectory(prefix='photpie-catalog-') as name:
        for survey in surveys:
            catalog_band = 'Ks' if band == 'K' and survey in ('vhs', '2m') else band
            path = Path(name) / f'{survey}.txt'
            report(f'Catalog download: trying {survey} {catalog_band}.')
            try:
                result = subprocess.run(
                    [*command, '-c', format(center.ra.deg, '.10f'), format(center.dec.deg, '.10f'),
                     '-r', repr(radius), '-s', survey, '-b', catalog_band, '-o', str(path)],
                    capture_output=True, text=True, timeout=180)
                if result.returncode:
                    detail = (result.stderr or result.stdout).strip()
                    raise PhotometryError(detail or f'get_cat.py exited with status {result.returncode}')
                rows = fits_io.read_sky_list(path, 4)
                x, y = frame.pixels(SkyCoord([row[0] for row in rows])).T
                in_field = np.count_nonzero((0 <= x) & (x < nx) & (0 <= y) & (y < ny))
                if in_field < MIN_STANDARDS:
                    raise PhotometryError(f'{in_field} standards in the image; need at least {MIN_STANDARDS}')
            except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                report(f'Catalog download: {survey} unavailable for this image ({error}).')
                continue
            # Keep the query provenance alongside the standards used to derive the zeropoints.
            report(f'Catalog download: using {survey} {catalog_band}, {in_field} standards in the image.')
            return rows, {'catalog_survey': survey, 'catalog_band': catalog_band,
                          'catalog_ra_deg': float(center.ra.deg), 'catalog_dec_deg': float(center.dec.deg),
                          'catalog_radius_arcmin': radius}
    raise PhotometryError(f'No usable catalog for filter {band} from {", ".join(surveys)}; use --standards')
