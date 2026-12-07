"""Software for PSF photometry and photometric calibration."""

# Expose the release version to the command and packaged modules.
__version__ = '3.0.0'


# Describe expected input or measurement errors to command-line users.
class PhotometryError(ValueError):
    """A photometry input or measurement could not be used."""
