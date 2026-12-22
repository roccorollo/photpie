# Changelog

## Unreleased

## 4.3.2

- Estimate zeropoint errors, and the error of the aperture-PSF difference, from
  the shifts caused by leaving out one standard at a time. Save the shifts and
  the effective number of standards. Zeropoints are unchanged, but their errors
  and some 2σ comparison warnings change.

## 4.3.1

- Ignore zero, negative or nonnumeric FITS `SATURATE` cards with a warning
  instead of masking valid pixels or failing. Use `--saturation` for a
  genuinely negative threshold.
- Show `mag_calibrated_aperture` in the terminal and state in the diagnostic
  figure that its aperture magnitudes are uncorrected.
- Accept coordinates in exponent notation, such as `-1e-05`.
- Share option parsing across `dostat`, `dodetect`, `domag` and `getfwhm`.
  Some help and error messages change.

## 4.3.0

- Learn the stellar locus in FWHM, magnitude and elongation with
  `-e auto`. Keep numeric elongation limits and the standalone seeing tool.
- Rank PSF candidates by integrated S/N after shape and isolation screening.
  Keep optional ranking methods `R` and `E`, and limit both PSF passes to
  25 training stars by default. Report sparse selections and save a selection
  figure with `-p` or `-g`.
- Default to native ePSF sampling. The full TOML template exposes the
  sampling control and the optional Moffat isolation weight (beta 2.5).
  The default isolation weight remains cubic, normalized at 3 FWHM.
- Subtract the masked, sigma-clipped residual sky at 5–7 FWHM from every
  training stamp. Skip stamps with insufficient sky pixels or non-positive
  starting flux and consider the next ranked star.
- Use iterative centroiding and optional PSF refinement for targets,
  contaminants and listed sources. Give the target and contaminant
  independent centering controls. Warn and fit at the input position above
  a displacement of 3 FWHM by default.
- Fit a constant residual sky by default for targets, contaminants and
  subtraction lists. Calibration uses the background map by default.
  Record fit modes and include shared sky covariance in grouped flux errors.
- Report stellar growth and PSF wing corrections and their difference.
  Compare PSF and aperture zeropoints at 10 FWHM for the 2σ warning,
  preserving each method's calibrated magnitudes and raw zeropoint.

## 4.2.0

- Normalize new PSFs to unit flux within `[psf].normalization_fwhm` × FWHM
  (default 2). Save the radius in `PSFNORM`. Raw PSF fluxes and zeropoints
  can change together. Previously saved models retain their original scale.

## 4.1.0

- Preserve `[seeing].peak_sigma` when refitting a star in a larger cutout.
- Accept whole-valued floats for integer TOML settings and fractional
  `[psf].fit_half_width_px` with upward rounding.
- Add optional `[centering].cbox_fwhm` for a centroid width scaled to seeing.
- Accept custom saturation percentages such as `"3%"` for the PSF training
  cutoff `[psf].datamax`.

## 4.0.0

- Use `photpie_IMAGE` as the default output directory. Set `-o` or `[run].output`
  to keep a specific path in scripts.
- Add `[centering].cbox_px` to set the centroid box width for `com` and `gaussian`.
- Show effective defaults in square brackets in the main CLI help for options
  with a value or automatic fallback.

## 3.0.0

- Rename the package and main command to `photpie`, with `photpie.py` as
  the script and `photpie_lib` as its Python library.
- Generate `photpie.toml` and use `IMAGE_photpie` as the default output
  directory. Existing configurations and saved results remain readable.

## 2.1.0

- Expand the combined diagnostic summary with exposure time, filter and catalog
  information, both zeropoints, and seeing and calibration star counts.
- Show 3σ and 5σ local upper limits at the starting and fitted aperture
  zeropoints in the combined diagnostic.
- Add a calibrated top axis to both field-depth plots and report the 1-FWHM
  aperture magnitude before the 2-FWHM measurement in the diagnostic summary.
- Enlarge the diagnostic PSF calibration fit and residuals, and stack the
  smaller field-depth plot and adopted PSF beside them.

## 2.0.0

- Add the combined `diagnostic.png` on request with `-p`, or save and open it
  with `-g`. Show three target views through target subtraction, full-field
  stellar selections, photometry, PSF calibration, field depth, and the PSF.

## 1.10.0

- Save `depth.png` by default with the field magnitude-error trend and
  supported 10σ, 5σ, and 3σ crossings.

## 1.9.2

- Warn when aperture and PSF zeropoints differ by more than twice the
  propagated uncertainty of their difference.

## 1.9.1

- Reuse the initial PSF elongation selection for newly added refinement stars,
  including both bounds when the range is learned automatically.

## 1.9.0

- Cap PSF training pixels at 20% of the image saturation level by default
  and show the setting in the compact TOML template. Accept a numeric
  override or `"off"`. Images without a positive saturation value use no
  automatic training cutoff.
- Add the MIT SPDX header and author credit to the main script, and show
  the package version, author, and license at the top of the README.

## 1.8.0

- Read run and science settings from a TOML file with `--config FILE`.
  Generate a compact template with `--config` or include advanced options with
  `--config full`.
- Estimate the standards match radius from isolated preliminary matches,
  retaining a configurable fixed radius.
- Update the starting zeropoint, read-noise fallback, seeing, PSF training,
  centering, science aperture, and depth defaults.

## 1.7.0

- Download band-matched standards with `-gc`/`--getcat`, using the science
  image WCS, survey fallback, and saved catalog provenance.
- Reorder the main command's help to list the image, coordinates, and
  calibration inputs before the measurement and detector options.
- Estimate the starting flux for PSF fits in a circular aperture with a
  radius of 2 FWHM.

## Development release numbering

The development releases were renumbered into one 1.x series. Each row
maps the original release label to its new label. The scientific code in
older snapshots is preserved.

| Original | Current |
| --- | --- |
| 1.0.0 | 1.0.0 |
| 2.0.0 | 1.1.0 |
| 2.1.0 | 1.2.0 |
| 2.2.0 | 1.2.1 |
| 2.3.0 | 1.2.2 |
| 2.4.0 | 1.3.0 |
| 3.0.0 | 1.3.1 |
| 4.0.0 | 1.3.2 |
| 4.1.0 | 1.4.0 |
| 5.0.0 | 1.5.0 |
| 6.0.0 | 1.6.0 |
| 6.1.0 | 1.6.1 |
| 7.0.0 | 1.6.2 |
| 7.1.0 | 1.6.3 |
| 7.1.1 | 1.6.4 |
| 7.1.2 | 1.6.5 |

## 1.6.5

- Reuse FITS science-plane and ancillary-plane selection in the image
  tools while retaining their respective quality and variance policies.
- Share seeing summaries, compressed FITS output naming, and output path
  checks between commands.

## 1.6.4

- Separate major terminal stages and result tables with blank lines.

## 1.6.3

- Measure the stellar growth curve from 1.0 to 5.0 FWHM in steps of
  0.5 FWHM, normalize at 5 FWHM, and extrapolate to 10 FWHM.
- Place the sky annulus at least half a FWHM beyond the outer growth
  aperture.

## 1.6.2

- Save standalone `summary.ecsv` and `detections.ecsv` only with `--full`.
  Keep the summary in the `target.ecsv` footer and report limits during
  default runs. Use a full run to save the catalog for `dophot limits`.

## 1.6.1

- Warn when the difference between the aperture and PSF zeropoints exceeds
  its propagated 1σ uncertainty, accounting for shared catalog errors.
- Apply nearest-neighbor isolation to PSF calibration standards and reuse
  distance calculations across seeing, PSF training, and both calibrations.
- Document the integrated Moffat growth curve and its extrapolation.

## 1.6.0

- Separate the zeropoint for raw PSF magnitudes from the aperture zeropoint.
  The aperture calibration uses a stellar curve of growth extrapolated
  to 10 FWHM. Report the finite-aperture calibrated magnitude separately.
- Save and refit both calibrations with independent standard selection.
  Report calibrated scatter for common stars and warn above a 0.01 mag
  zeropoint difference. Keep each method on its own fitted zeropoint.

## 1.5.0

- Save extended aperture, depth, and PSF diagnostics with `--full`. Save
  the target image when a contaminant or a subtraction list was supplied.
- Append the run summary as comments in `target.ecsv`. Report calibration
  residual RMS and reduced chi-squared and use uncertainty-based display
  precision.
- Make optional PSF training pixel bounds available to Python callers.

## 1.4.0

- Add `--exptime` to override the FITS exposure time in commands that
  normalize fluxes. Record the adopted exposure in the full-run summary.
- Read gain and readout noise from count-image FITS headers. Add `--ron`
  alongside `--gain` for explicit overrides, and use read noise as a floor
  for empirical sky variance when a variance plane is unavailable.

## 1.3.2

- Remove `-e`/`--elongation` from the full workflow, PSF stage, and bundled
  `getfwhm` command. The default stellar axis-ratio cutoff stays at 1.3.

## 1.3.1

- Remove `-b`/`--binning` from the full workflow, PSF stage, and bundled
  `getfwhm` command. The shared seeing estimator uses the input pixel
  grid directly. Bin FITS images separately when needed.

## 1.3.0

- Install five standalone commands from a single package with shared background,
  segmentation, seeing, FITS, and aperture measurement functions.
- Add `dophot limits` and `dophot calibrate` to reuse saved measurements.
- Add `dophot psf` to train and save an empirical PSF and `dophot inject` to
  add artificial stars with that model.
- Record the PSF rendering geometry, calibration zeropoint, and depth
  normalization in the saved products.

## 1.2.2

- Report local sky and weighted aperture sums alongside area and flux.
- Order aperture measurements by increasing radius.
- Reuse detections between subtraction stages when pixels are unchanged.
- Remove unused Gaussian flux work and consolidate shared error handling.

## 1.2.1

- Report seeing constraints, fitted width and elongation statistics,
  PSF training counts and intensity ranges, stages of standards
  matching, zeropoint results, and subtraction outcomes.

## 1.2.0

- Show aperture area and measured flux in the terminal results, and
  include aperture area in saved photometry tables.
- Display magnitudes and magnitude errors to three decimal places,
  and aperture radii and areas to two decimal places. Preserve
  the computed precision in saved tables.

## 1.1.0

- Assign `-s` to `--standards` and `-c` to `--coordinates`. Update
  existing short-form commands to use the new assignments. The
  long-form `--source` and `--standards` options still work.

## 1.0.0

- Release the initial standalone photometry and calibration pipeline.
- Reuse the getfwhm stellar-width estimator and build a two-pass
  empirical PSF with grouped fitting and a native-sampling fallback
  when the stars lack subpixel phase coverage.
- Measure standards independently of optional source subtraction.
- Report aperture and PSF photometry, reference-aperture corrections,
  fixed-slope calibration with a diagnostic PNG, and 3, 5, and 10
  sigma depth estimates.
