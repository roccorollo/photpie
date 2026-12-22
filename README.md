# photpie

**Version 4.3.2** · **Author Andrea Rossi** · [MIT License](LICENSE)

PSF and aperture photometry, photometric calibration, source subtraction, and
3, 5, and 10σ limiting magnitudes for FITS images.

## Install

Use Python 3.10. From the unpacked release directory, run:

```sh
python -m pip install .
photpie --help
```

The package installs `photpie`, `dostat`, `dodetect`, `getfwhm`, and `domag`.
With the dependencies already installed, `python photpie.py` accepts the
same arguments. When switching from an installed `dophot` release, run
`python -m pip uninstall dophot` before installing `photpie`. The two
packages install the same four image-tool commands. Existing TOML files
can still be passed to `--config`, and the stage commands can read earlier
saved measurements and PSF models.

Run the synthetic tests with
`python -m unittest discover -s tests -v`.

## Measure an image

Set `ZP` to the starting zeropoint for flux per second, or omit `-z` to
start at 0.0. Supply target
coordinates in decimal degrees or sexagesimal RA hours and Dec degrees.

```sh
photpie -i image.fits -z "$ZP" -s standards.txt \
  -c "$TARGET_RA" "$TARGET_DEC" -o photometry
```

- When no output path is supplied, results go to `photpie_IMAGE` in the
  current directory. `IMAGE` is the filename without its FITS or compression extension.
- Standards contain `RA DEC mag mag_err`, one star per row. Use a catalog in
  the desired band and magnitude system. Comments start with `#`.
- To subtract a contaminant, give its `-c RA DEC` pair before the target
  pair. `--subtract-list remove.txt` accepts additional `RA DEC` rows.
- Use `--hdu` for multi-extension FITS and `--pixel-scale` to override
  the celestial WCS scale. `--fwhm` accepts a measured width in pixels.
  Otherwise the seeing estimator requires at least 10 acceptable stars.
- Count images use `EXPTIME` or `--exptime` to convert to flux per second.
  Per-second images use their input fluxes directly. `--flux-units`
  overrides the interpretation of `BUNIT`.
- The variance image takes precedence when available. Coverage masks and
  `SATURATE` or `--saturation` exclude unusable pixels. A zero, negative or
  nonnumeric `SATURATE` is ignored with a warning. Without a variance
  image, `--gain` and `--ron` override count-image detector metadata.
  Readout noise defaults to 1 electron when the header has no value. With
  effective gain `g`, readout RMS `r`, measured sky RMS `s`, and sky-subtracted
  pixel `D`, the fallback variance is `max(s², (r/g)²) + max(D, 0)/g`.
  Without gain, it uses `s²`. Supply effective values for rate images and
  coadds. Use `--no-deblend` to skip watershed splitting.

### Download standards

Use `-gc` or `--getcat` in place of `-s` with an executable `get_cat.py`
on your PATH and its dependencies installed in the same Python environment.
The query uses the image WCS to center a cone on the science image.
Use `--catalog-filter BAND` if the FITS filter is missing or ambiguous.

| Image band | Survey priority |
| --- | --- |
| `g r i z` | Rubin when supported by `get_cat.py`, then Pan-STARRS1, Legacy Surveys, SkyMapper |
| `J H K/Ks` | UHS, VHS, 2MASS. Queries use UHS `K` and VHS/2MASS `Ks` |
| `u` | SDSS, SkyMapper |
| `y` (optical) | Pan-STARRS1 |
| `Y` (near-infrared) | VHS, UKIDSS LAS |

Failed queries and catalogs with fewer than three stars in the image
advance to the next survey. The usual calibration cuts then apply.
`calibration.ecsv` records the downloaded rows, survey, band, and cone.
Calibration uses each survey's native magnitudes with no color or
magnitude-system conversion. Use `-s` for a specific photometric system
or a filter outside the table.

## Outputs and calibration

The default run saves `target.ecsv`, `calibration.ecsv`, `calibration.png`,
`depth.png`, and the adopted `psf.fits`. A summary follows the target rows as ECSV
comments. Requested subtraction adds the associated tables and
`target_image.fits`. Use `--full` to save `summary.ecsv`, `detections.ecsv`,
`upper_limits.ecsv`, `aperture_corrections.ecsv`, PSF training products, and
diagnostic FITS images.

Use `-p/--plot` for `diagnostic.png` and `selection.png`. With `-g/--graphics`
the system viewer also opens `diagnostic.png`. The selection plot shows
width and elongation versus instrumental segment magnitude, width versus
elongation and locus distance versus integrated S/N. Circles identify the
adopted PSF stars. The three 5 × 5 FWHM cutouts show the original field,
the image after the requested subtractions, and the residual after
subtracting the fitted target PSF. The full-field panels mark the seeing
stars and standards used by each zeropoint fit. The right column shows the
effective exposure time, filter and reference catalog when known, FWHM,
and both zeropoints with their star counts. It also shows PSF calibration,
field depth, the adopted PSF from above, and calibrated PSF and finite-aperture
(1 and 2 FWHM radii) magnitudes for the target and any contaminant. The 3σ and 5σ
local limits use blank apertures near the target and are shown at both the
starting and fitted aperture zeropoints, with the aperture correction when available.

- `mag_input` uses the supplied starting zeropoint. `mag_apcor` maps
  aperture measurements to the stellar 10-FWHM reference. `mag_calibrated`
  uses the fitted zeropoint for the measurement's method.
  `mag_calibrated_aperture` reports the calibrated light within the stated
  aperture and is useful for extended targets. The diagnostic figure lists
  this finite-aperture value, normally fainter than `mag_calibrated`, which
  adds `aperture_correction` to it. ECSV data retain numerical
  precision. The terminal pairs measured values with uncertainties rounded
  to two significant digits.
- Standards must match a detection within the estimated sky radius and pass
  the shape cuts of major/minor < 1.3 and width > 1 pixel. The match radius
  uses the median separation plus three MAD-based standard deviations
  of at least eight isolated preliminary pairs. The preliminary search
  uses the FWHM in arcsec bounded to 1–3 arcsec. The final radius has a
  0.2-arcsec floor and uses the same upper bound. With fewer pairs it
  falls back to 1 arcsec. Set `[calibration].match_arcsec` for a fixed radius.
  The nearest significant neighbor
  must be farther away than 2.7 FWHM for PSF calibration or 4 FWHM for aperture
  calibration. A significant neighbor has a peak at least four times the
  local pixel uncertainty.
- The PSF zeropoint fits raw PSF magnitudes. The aperture zeropoint uses
  standards measured at 2 FWHM and corrected to 10 FWHM. Both fits combine
  catalog and measurement errors in the weights. The zeropoint error is the
  quadrature sum of the shifts caused by removing one standard at a time
  (`zp_shift_mag`), with the clipped selection held fixed. It excludes
  systematic errors common to all standards. It can be too small when
  `effective_standards`, the number implied by the weights, is about 10 or
  lower, especially below 5. The 2σ warning compares both scales at
  10 FWHM. For a stellar growth correction `C = m(10 FWHM) − m(PSFNORM)`,
  the comparison uses `ZP_PSF,10 = fitted_zp − C`. The aperture fit already
  uses corrected magnitudes. Use the original `fitted_zp` for injection.
- The summary retains the raw difference and adds `psf_zp_10fwhm`,
  `aperture_minus_psf_zp_10fwhm` and its error. This error removes each
  star from both fits together, so scatter common to both methods
  largely cancels when the weights are similar.
  The common growth correction cancels for matching radii. For different
  radii the growth curve is treated as fixed.
- New calibration tables save the PSF correction. For older tables keep
  the matching `psf.fits` and, for custom radii, `aperture_corrections.ecsv`
  alongside the table. If the required correction is unavailable, the
  comparison is skipped. Custom PSF radii beyond 5 FWHM require an existing
  aperture at that radius, except at 10 FWHM where the correction is zero.
- Both PSF passes default to native sampling (`[psf].oversampling = 1`).
  The generated template shows this setting with `photpie --config full`.
  Set `oversampling = 2` for two samples per pixel on each axis or
  `oversampling = "auto"` to choose separately for each pass. Auto uses 2×
  when each of the four subpixel quadrants contains at least two training
  centers and 1× otherwise.
- The empirical PSF uses square training and rendering stamps of half-width
  `ceil(2 × FWHM + 1)` pixels. The fit half-width is 3 pixels for FWHM up
  to 3 pixels and `ceil(0.9 × FWHM)` otherwise. The PSF is constant across the field.
- In both training passes, each stamp has its residual sky subtracted using
  the sigma-clipped median in a 5–7 FWHM annulus with bad pixels and detected
  sources masked. The next ranked candidate can replace a stamp with fewer
  than 20 clean sky pixels or a non-positive starting flux.
- Under `[psf]`, `background_target`, `background_contaminant` and
  `background_subtract_list` default to `"constant"`. Calibration uses
  `background_standards = "map"`. Use `"map"` for all four to reproduce
  the previous fits on the sky-subtracted image.
- `"constant"` fits a residual offset and `"plane"` also fits two slopes.
  Each group shares one sky model over its combined pixels. Only fitted
  stars are subtracted. Flux errors include the fitted sky covariance,
  assuming independent pixel errors. Extended light can be absorbed into
  the sky. Check sensitivity to `fit_half_width_fwhm` in crowded fields.
  A center at its displacement limit (flag 32) prevents subtraction.
- Both PSF training passes normalize the model to unit flux inside a circular
  radius of `[psf].normalization_fwhm` × FWHM (default 2). The aperture must
  fit within the stamp half-width. The separate `flux_aperture_fwhm` sets
  the starting aperture for `"map"`. Local fits initialize flux and sky
  by weighted linear regression. `PSFNORM` records the normalization
  radius in image pixels in the PSF FITS header. The integral is defined on
  the model grid with oversampling accounted for. Pixel sampling and masking
  can change the aperture sum measured on an injected image.
  Use the PSF zeropoint derived with the same model. Older models retain
  their original flux scale.
- Limits report catalog depth at bracketed magnitude errors and empirical
  local depth from blank apertures. The propagated error at a given S/N is
  `(2.5 / ln(10)) / SNR`.
- `depth.png` shows field-source magnitude uncertainties from 0.10 to 0.50 mag.
  The plot shows the binned median trend and the supported 10σ, 5σ, and 3σ
  field crossings. Magnitudes use the starting zeropoint and the aperture
  correction when available. Both depth plots show a calibrated top axis
  when the fitted aperture zeropoint and plotted data are available.

### Stellar growth curve

The code measures stars in 0.5-FWHM steps from 1 to 5 FWHM, normalizes at
5 FWHM, and fits an integrated Moffat profile. The sky annulus starts half
a FWHM outside the largest measured aperture and is 3 FWHM wide.

```text
E(r) = 1 - [1 + (r/α)²]^(1−β)
α = FWHM / (2 sqrt(2^(1/β) − 1)),  β > 1
```

The extrapolation multiplier is `E(10 FWHM)/E(5 FWHM)`. [Moffat profile
reference](https://articles.adsabs.harvard.edu/pdf/2001MNRAS.328..977T#page=2)

### PSF wing diagnostic

Photpie compares two corrections from the PSF normalization radius (default
2 FWHM) to 10 FWHM. `C_growth` uses the growth curve above. For `C_PSF`,
Photpie measures the PSF stars in 0.25-FWHM rings from 1.5 to 5 FWHM on
the training image, masking other segments and reusing each star's local
sky and core flux. A Moffat fit to the median surface brightness fixes
the measured FWHM and varies amplitude A and β. With unit core flux,
`C_PSF = −2.5 log10(1 + A [E(10) − E(r_norm)])` in FWHM units.

`delta_c_mag = psf_wing_correction_mag − growth_correction_mag` is saved
in the calibration metadata and run summary. Positive values mean the
wing model adds less flux than the growth curve. The methods share stars
and sky estimates. This diagnostic has no independent uncertainty and
does not change photometry or zeropoint warnings. Check `wing_status`
and `wing_stars` for failures, including fewer than three usable profiles,
nonpositive wing signal or normalization outside 1.5–5 FWHM.

## Configure a run

```sh
photpie --config
photpie --config photpie.toml
```

Bare `--config` creates a compact `photpie.toml`. Use `photpie --config full`
to generate the advanced template instead. Both write to the current
directory and protect an existing file. Both use the same runtime defaults.
Fill in the required `[run]` inputs before running the edited file. Paths are
relative to the file's directory. Explicit CLI values override file values.
Repeating `-c` on the CLI replaces the file's entire coordinate list.
Choose either `standards` or `getcat = true`. One coordinate pair identifies
the target. With two pairs, put the contaminant first.

| Section | Controls |
| --- | --- |
| `[seeing]` | Elongation cutoff or `"auto"`, detection and peak thresholds in sky RMS, minimum segmented area and accepted star count, and isolation in units of each star's width. CLI `-e/--elongation` overrides the file. |
| `[detection]` | Detection threshold in filtered-image RMS and minimum area in pixels for the science and residual images. |
| `[isolation]` | PSF training neighbor weight, minimum spacing for fixed-FWHM seeds and new refinement stars, and minimum peak S/N for neighbors. |
| `[psf]` | Training-stamp pixel limits above the sky (`datamin` and `datamax`), cutout and fit widths, normalization and starting-flux apertures, sampling, iterations, and training star counts. |
| `[centering]` | Target and contaminant methods and box widths, shared refinement and displacement limits. |
| `[aperture]` | Science radii in FWHM units, arcsec, and pixels, plus calibration and depth radii and the sky annulus in FWHM units. To replace the default science radii, set unused radius lists to `[]`. An explicit inner sky radius must be outside every measured aperture, including the growth curve through 5 FWHM. |
| `[calibration]` | Sky match tolerance, detection shape and minimum width, PSF and aperture isolation, optional catalog magnitude and error cuts, and clipping threshold. |

### PSF star selection

The default `elongation = 1.3` retains the fixed major/minor limit on
segmentation and Gaussian profiles. To learn the stellar locus, set
`elongation = "auto"` in `[seeing]` or use `-e auto`. Photpie fits isolated
Gaussian profiles with integrated segment S/N > 20. In groups of roughly
40–79 stars sorted by magnitude, it estimates the mode of log FWHM and
measures robust width and axis-ratio dispersions near that mode. With
fewer than 80 profiles it uses one group. Auto requires
`D = sqrt(z_width² + z_ratio²) < 2.5` relative to the local medians,
without a fixed axis-ratio ceiling. Compact galaxies can pass these cuts.
Calibration standards retain their separate shape limit.

`-f` fixes the geometry. With a numeric elongation limit, supplied-width
runs use detection moments for ranking. With auto, they still fit profiles
for shape selection and require at least three. Both training passes require
integrated S/N > 20 (segment flux divided by the square root of the summed
pixel variances) and a positive detection within 0.5 FWHM. Significant
neighbors within 4 FWHM contribute their positive segment flux ratios times
`(3/max(1, separation_in_FWHM))³` by default. Set `weight = "moffat"` in
`[isolation]` to integrate a circular Moffat with β = 2.5 over the square
training stamp. This option appears in the full TOML template. The same
neighbor search and threshold of 0.01 apply to both weights. The index
estimates contamination from detected neighbors. Refinement checks
new residual candidates against the original screened list. Each
pass uses up to 25 stars by default.
Older files with an explicit `refined_max_stars` override that default.

```toml
[psf]
ranking = "SN"  # Alternatives are "R" and "E"
l_snr = 50.0    # Only affects R and E
```

SN ranks by integrated S/N. For more weight on similar profiles, try E
with `l_snr` of 50 or 100. For `W = min(S/N, l_snr)`, R uses `W/(1+D²)`
and E uses `W exp(−D²/2)`. Any positive finite cap is accepted. At or
below 20, both order solely by increasing D. Peak and saturation checks
remain active independently of ranking.

`[psf].datamax` defaults to `"20%"`. A quoted percentage from `"0%"` to
`"100%"` caps PSF training pixels above the sky at that fraction of the
FITS `SATURATE` value or the supplied `--saturation` value. A percentage
requires positive saturation metadata or a positive override to take effect.
Set a numeric `datamax` for an absolute PSF-only limit or use `"off"` to
disable it.

### Centering

```toml
[centering]
target = "com"
contaminant = "com"

# Additional defaults shown only by --config full
target_cbox_fwhm = 1.5
contaminant_cbox_fwhm = 1.5
refine_psf = true
max_distance_fwhm = 3.0
```

- Choose each method independently. `"fixed"` forces apertures and PSF
  fitting at the supplied position, including contaminant subtraction.
  Use it for nondetections. `"psf"` starts a free fit at the input position.
- `"com"` uses the positive excess above the mean of each marginal profile,
  following [IRAF centerpars](https://iraf.readthedocs.io/en/latest/tasks/noao/digiphot/daophot/centerpars.html).
  `"gaussian"` uses a 2-D Gaussian. Both move the window until stable.
  A repeating cycle is averaged only when its range is at most 0.5 pixel
  per axis. Set `refine_psf = false` to keep the centroid during the fit.
- Listed sources always use `"com"` with a 1.5 FWHM box. The radial guard,
  refinement switch and warnings apply to them too. If listed positions
  converge within one pixel of one another, moved entries return to their
  input coordinates with a warning. Forced and free neighbors are fitted
  together. Standards use a free
  PSF fit and detection positions for apertures, independently of these settings.
- If the centroid or a usable PSF refinement exceeds `max_distance_fwhm`
  **radially from the input**, Photpie warns and fits the flux again at
  the fixed input position. Only usable fits are subtracted. An invalid or
  unconverged centroid also forces the input position. Inspect large shifts
  before increasing the limit. Noise and nearby sources can attract a fit.

The full template adds `target_cbox_px` and `contaminant_cbox_px`.
Each overrides only its own full width in FWHM. Use an odd integer of at
least 3 pixels. FWHM widths round up to odd pixels, minimum 3. The full
template also exposes `max_iters = 10` and `maxshift_px = 1.0`. The latter
triggers a warning only when the adopted shift exceeds it on either axis.

Target and contaminant ECSV metadata record zero-based input, centroid,
adopted shift and rejected position when applicable. Diagnostic cutouts
follow the measured position. Local depth refers to the requested position.

Older configurations may still specify shared widths or the previous
automatic standard and list settings. Replace other standard or list
centering choices. An explicit `contaminant = "psf"` keeps direct PSF fitting.

Integer TOML settings including the HDU index accept whole values such as
`3.0`. The PSF fit uses a separate half-width. At or below `fit_transition_px`,
`[psf].fit_half_width_px` accepts positive fractions and rounds up to whole
pixels before fitting. For example, 3.5 gives a 9 × 9 fit.

## Reuse measurements

```sh
photpie limits --detections photometry/detections.ecsv \
  --local-results photometry/upper_limits.ecsv -o limits.ecsv
photpie calibrate --table photometry/calibration.ecsv -o refit.ecsv --plot refit.png
photpie psf -i image.fits -o model.fits --stars training-stars.ecsv
photpie inject -i image.fits --psf model.fits --stars artificial-stars.txt -o injected.fits
```

Run with `--full` to save inputs for `limits`. The `--local-results` file is
optional. `calibrate` uses the saved eligibility selection and supports
`--exclude` and `--clip-sigma`. For older ECSV tables without zeropoint or
exposure metadata, the tools can read an adjacent `summary.ecsv`.

`inject` uses whitespace-separated `X Y FLUX` rows with one-based FITS
coordinates and positive PSF amplitudes in image flux units. Use `-p wcs`
for sky coordinates or `-z` to read magnitudes in the PSF zeropoint
system. Use `-f` for older PSF models without a saved width. Injection adds
noiseless models and preserves masked pixels and ancillary planes.

## Image tools

| Command | Purpose |
| --- | --- |
| `dostat -i image.fits` | Pixel statistics and sky RMS, with an optional background FITS map. |
| `dodetect -i image.fits` | Source catalog in one-based FITS coordinates, with optional segmentation and background maps. |
| `getfwhm -i image.fits -p` | Stellar widths in pixels and arcseconds, with an optional diagnostic plot. |
| `domag -i image.fits -c "$TARGET_RA" "$TARGET_DEC"` | Aperture fluxes and magnitudes. Use `-p xy` for one-based FITS coordinates. |
