"""FITS image, coordinate list, and uncertainty input."""
from __future__ import annotations

# Keep FITS/WCS interpretation independent of the photometry stages.
from dataclasses import dataclass
import warnings

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from . import PhotometryError


# Keep the raw image, valid-pixel mask, and supplied variance in input-image units.
@dataclass
class Image:
    data: np.ndarray
    header: fits.Header
    wcs: WCS | None
    mask: np.ndarray
    variance: np.ndarray | None
    scale: float
    divisor: float
    is_rate: bool
    saturation: float | None
    exposure: float | None
    scale_source: str
    hdu_index: int
    noise_type: str | None
    gain: float | None
    ron: float | None
    instrument: str | None = None
    telescope: str | None = None

    # Convert supplied coordinates to zero-based image positions.
    def pixels(self, coordinates):
        return np.column_stack(self.wcs.world_to_pixel(coordinates))


# Select a single 2-D FITS HDU by index/name, excluding known auxiliary extensions.
def _science_index(hdus, selector):
    if selector is not None:
        index = hdus.index_of(int(selector) if selector.isdecimal() else selector)
        if not hdus[index].is_image or len(hdus[index].shape) != 2:
            raise PhotometryError('The selected science HDU must be a 2-D image')
        return index
    auxiliary = {'VAR', 'VARIANCE', 'IVAR', 'ERR', 'ERROR', 'STDDEV', 'DQ', 'MASK', 'WEIGHT', 'WHT'}
    candidates = [i for i, hdu in enumerate(hdus)
                  if hdu.is_image and len(hdu.shape) == 2 and hdu.name not in auxiliary]
    if len(candidates) != 1:
        raise PhotometryError('Select the science image with --hdu INDEX_OR_NAME')
    return candidates[0]


# Load the selected science plane and copy its header after FITS pixel scaling.
def _science_pixels(hdus, selector):
    index = _science_index(hdus, selector)
    science = hdus[index]
    data = np.array(science.data, dtype=float, copy=True)
    return index, data, science.header.copy()


# Find image planes aligned with the selected science HDU.
def _matching_planes(hdus, names, shape, version):
    return [hdu for hdu in hdus if hdu.is_image and hdu.name in names and hdu.shape == shape
            and (version is None or hdu.ver == version)]


# Read a single shape-matched ancillary image without guessing the units of generic weights.
def _plane(hdus, names, shape, version=None):
    planes = _matching_planes(hdus, names, shape, version)
    for name in names:
        matching = [hdu for hdu in planes if hdu.name == name]
        if len(matching) > 1:
            raise PhotometryError(f'Multiple matching {name} extensions')
        if matching:
            return name, np.array(matching[0].data, dtype=float, copy=True)
    return None, None


# Keep the raw pixels and quality mask used for descriptive statistics and detection.
@dataclass
class QualityImage:
    data: np.ndarray
    valid: np.ndarray
    header: fits.Header
    primary_header: fits.Header


# Use finite pixels and all matching quality flags for image-level statistics.
def read_quality_image(path, hdu=None):
    with fits.open(path, mode='readonly', memmap=False) as hdus:
        index, data, header = _science_pixels(hdus, hdu)
        version = hdus[index].ver if index else None
        valid = np.isfinite(data)
        for mask in _matching_planes(hdus, ('DQ', 'MASK'), data.shape, version):
            valid &= mask.data == 0
        return QualityImage(data, valid, header, hdus[0].header.copy())


# Set the standalone tools' fallback scale when no angular metadata is available.
DEFAULT_SCALE = .2


# Read a celestial WCS while suppressing only routine FITS keyword repairs.
def celestial_wcs(header, hdus=None, *, required=False):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=r'^RADECSYS=', category=FITSFixedWarning)
        warnings.filterwarnings('ignore', message=r"^'datfix' made the change 'Set ", category=FITSFixedWarning)
        try:
            wcs = WCS(header, fobj=hdus).celestial
        except ValueError:
            if required:
                raise
            return None
    if wcs.has_celestial:
        return wcs
    if required:
        raise PhotometryError('A celestial WCS is required for sky coordinates')
    return None


# Find a finite positive header value, optionally accepting zero for read noise.
def positive_header(headers, *keys, allow_zero=False):
    for header in headers:
        for key in keys:
            try:
                value = float(header[key])
            except (KeyError, ValueError, TypeError):
                continue
            if np.isfinite(value) and (value > 0 or allow_zero and value == 0):
                return value
    return None


# Derive a projected angular scale or use the standalone tools' header fallback.
def pixel_geometry(wcs, headers, override=None, *, require_wcs_scale=False):
    if override is not None:
        if not np.isfinite(override) or override <= 0:
            raise PhotometryError('Pixel scale must be finite and positive')
        return float(override), 'supplied'
    if wcs is not None:
        scales = [(value * unit).to_value(u.arcsec)
                  for value, unit in zip(proj_plane_pixel_scales(wcs), wcs.wcs.cunit)]
        if len(scales) == 2 and np.isfinite(scales).all() and min(scales) > 0:
            return float(np.sqrt(np.prod(scales))), 'WCS'
    if require_wcs_scale:
        raise PhotometryError('Pixel scale must be finite and positive')
    value = positive_header(headers, 'PIXSCALE', 'PIXSCAL', 'SECPIX')
    return (value, 'header') if value is not None else (DEFAULT_SCALE, 'assumed')


# Load FITS pixels, celestial mapping, and noise information without altering the input file.
def read_image(path, hdu=None, *, pixel_scale=None, flux_units='auto', saturation=None,
               require_wcs=True, require_exposure=True, exptime=None):
    with fits.open(path, mode='readonly', memmap=False) as hdus:
        index, data, header = _science_pixels(hdus, hdu)
        primary = hdus[0].header
        wcs = celestial_wcs(header, hdus, required=require_wcs)

        # Use the actual pixel scale and apply exposure normalization only to counts.
        scale, scale_source = pixel_geometry(wcs, (header, primary), pixel_scale, require_wcs_scale=require_wcs)
        unit_text = str(header.get('BUNIT', primary.get('BUNIT', ''))).lower().replace(' ', '')
        is_rate = any(token in unit_text for token in ('/s', 's-1', 's**-1', '/sec', 's^-1'))
        is_rate = is_rate if flux_units == 'auto' else flux_units == 'rate'
        exposure = positive_header((header, primary), 'EXPTIME') if exptime is None else exptime
        if exptime is not None:
            if not np.isfinite(exptime) or exptime <= 0:
                raise PhotometryError('--exptime must be finite and positive')
            header['EXPTIME'] = (exptime, 'Exposure time in seconds used by photpie')
        if require_exposure and not is_rate and exposure is None:
            raise PhotometryError('Counts require a positive EXPTIME or --exptime. Use --flux-units rate for rates.')
        divisor = 1.0 if is_rate or exposure is None else exposure

        # Convert ERR and IVAR explicitly and reject invalid ancillary pixels.
        version = hdus[index].ver if index else None
        name, noise = _plane(hdus, ('VAR', 'VARIANCE', 'ERR', 'ERROR', 'STDDEV', 'IVAR'), data.shape, version)
        _, quality = _plane(hdus, ('DQ', 'MASK'), data.shape, version)
        mask = ~np.isfinite(data)
        variance = None
        if noise is not None:
            mask |= ~np.isfinite(noise) | (noise <= 0)
            if name in ('ERR', 'ERROR', 'STDDEV'):
                variance = noise**2
            elif name == 'IVAR':
                variance = np.divide(1, noise, where=~mask, out=np.zeros_like(noise))
            else:
                variance = noise
            mask |= ~np.isfinite(variance)
        if quality is not None:
            mask |= quality != 0
        if saturation is None:
            # Zero and negative placeholders would mask valid pixels. Keep the science card's precedence.
            card = header.get('SATURATE', primary.get('SATURATE'))
            saturation = positive_header(({'SATURATE': card},), 'SATURATE')
            if card is not None and saturation is None:
                warnings.warn(f'Ignoring unusable FITS SATURATE value {card!r}. '
                              'Use --saturation to mask saturated pixels.', stacklevel=2)
        if saturation is not None:
            saturation = float(saturation)
            if not np.isfinite(saturation):
                raise PhotometryError('Saturation must be finite')
            mask |= data >= saturation
        # Detector gain and read-noise cards describe counts rather than processed rate units.
        gain = None if is_rate else positive_header((header, primary), 'GAIN', 'CCDGAIN', 'ESO DET OUT1 CONAD')
        ron = None if is_rate else positive_header((header, primary), 'RON', 'CCDRON', 'RDNOISE', 'READNOIS',
                                                    'ESO DET OUT1 RON', allow_zero=True)
        # Preserve the observing labels even when a science extension inherits them from the primary HDU.
        instrument, telescope = (str(header.get(key) or '').strip() or str(primary.get(key) or '').strip() or None
                                 for key in ('INSTRUME', 'TELESCOP'))
        return Image(data, header, wcs, mask, variance, scale, divisor, is_rate, saturation,
                     exposure, scale_source, index, name, gain, ron, instrument, telescope)


# Convert exponent notation, which Astropy angle strings do not accept.
def _decimal(value):
    try:
        number = float(value) if 'e' in str(value).lower() else np.nan
    except ValueError:
        return value
    return number if np.isfinite(number) else value


# Parse decimal degrees or colon-separated RA hours and Dec degrees.
def sky_pair(ra, dec):
    ra, dec = _decimal(ra), _decimal(dec)
    ra_text = str(ra).strip().lower()
    is_hour = ':' in ra_text or 'h' in ra_text or len(ra_text.split()) > 1
    return SkyCoord(ra, dec, unit=(u.hourangle if is_hour else u.deg, u.deg), frame='icrs')


# Parse comments and whitespace while preserving one stable row per supplied target or standard.
def read_sky_list(path, columns):
    rows = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        row = line.split('#', 1)[0].split()
        if row:
            if len(row) != columns:
                raise PhotometryError(f'{path}, line {line_no}: expected {columns} columns')
            try:
                coordinate = sky_pair(*row[:2])
                values = tuple(map(float, row[2:]))
            except ValueError as error:
                raise PhotometryError(f'{path}, line {line_no}: {error}') from error
            if columns == 4 and (not np.isfinite(values).all() or values[1] < 0):
                raise PhotometryError(f'{path}, line {line_no}: invalid magnitude or uncertainty')
            rows.append((coordinate, *values))
    if not rows:
        raise PhotometryError(f'No coordinates in {path}')
    return rows


# Strip stale FITS image scaling and checksum cards before writing new pixels.
def clean_image_header(header):
    header = header.copy()
    for key in ('BSCALE', 'BZERO', 'BLANK', 'CHECKSUM', 'DATASUM'):
        header.remove(key, ignore_missing=True)
    return header


# Write an image on the original FITS pixel grid with fresh checksums.
def write_map(path, data, header):
    fits.writeto(path, data, clean_image_header(header), checksum=True)


# Keep the science WCS and mark unusable pixels in a residual image.
def write_image(path, data, frame):
    pixels = np.where(frame.mask, np.nan, data).astype(np.float32)
    write_map(path, pixels, frame.header)


# Copy the input FITS HDUs with updated science pixels and unchanged ancillary data.
def write_injected(path, original, frame, signal):
    with fits.open(original, memmap=False) as hdus:
        science = hdus[frame.hdu_index]
        science.header = clean_image_header(frame.header)
        science.data = np.where(frame.mask, frame.data, frame.data + signal)
        science.header.add_history('photpie inject added noiseless PSF models. Ancillary planes are unchanged.')
        hdus.writeto(path, checksum=True)
