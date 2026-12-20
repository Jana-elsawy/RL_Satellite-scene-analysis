"""Spectral indices from Sentinel-2 L2A reflectance.

Band order used everywhere in this project (matches scripts/download_data.py):
B02 blue, B03 green, B04 red, B08 NIR (10 m), B11 SWIR1 (20 m, resampled to 10 m).
Digital numbers are converted to reflectance with DN / 10000.

Pixels where the denominator is zero get index value 0. Mask nodata separately.
"""
from __future__ import annotations

import numpy as np

BAND_ORDER = ("B02", "B03", "B04", "B08", "B11")
INDEX_NAMES = ("ndvi", "ndbi", "ndwi", "bsi", "mndwi")
DN_SCALE = 10000.0


def to_reflectance(dn: np.ndarray) -> np.ndarray:
    return np.asarray(dn, dtype=np.float32) / DN_SCALE


def _norm_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    num, den = a - b, a + b
    out = np.zeros(num.shape, dtype=np.float32)
    np.divide(num, den, out=out, where=den != 0)
    return out


def ndvi(b4, b8):
    """(B8 - B4) / (B8 + B4): vegetation."""
    return _norm_diff(b8, b4)


def ndbi(b8, b11):
    """(B11 - B8) / (B11 + B8): built-up (ambiguous with bare soil)."""
    return _norm_diff(b11, b8)


def ndwi(b3, b8):
    """(B3 - B8) / (B3 + B8): open water (McFeeters)."""
    return _norm_diff(b3, b8)


def mndwi(b3, b11):
    """(B3 - B11) / (B3 + B11): water, suppresses built-up better than NDWI."""
    return _norm_diff(b3, b11)


def bsi(b2, b4, b8, b11):
    """((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2)): bare soil."""
    b2, b4, b8, b11 = (np.asarray(x, dtype=np.float32) for x in (b2, b4, b8, b11))
    return _norm_diff(b11 + b4, b8 + b2)


def compute_indices(bands: np.ndarray) -> np.ndarray:
    """bands: (5, ...) reflectance in BAND_ORDER -> (5, ...) indices in INDEX_NAMES order."""
    b2, b3, b4, b8, b11 = bands
    return np.stack([ndvi(b4, b8), ndbi(b8, b11), ndwi(b3, b8), bsi(b2, b4, b8, b11), mndwi(b3, b11)])
