"""Numpy-only data handling for the coarse and fine segmentation models (no torch here)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .indices import compute_indices, to_reflectance
from .splits import TEST, TRAIN, VAL, tiles_to_pixels
from .tiling import block_mean

BUILT_UP = (50,)  # ESA WorldCover class codes of the target ("built-up first", as in the methodology)


def load_arrays(data_dir: str | Path) -> dict:
    """Read the rasters written by scripts/download_data.py and the split from scripts/make_splits.py."""
    import rasterio

    d = Path(data_dir)
    with rasterio.open(d / "s2" / "s2_2021_median_10m.tif") as s:
        bands = s.read()
    with rasterio.open(d / "labels" / "worldcover_2021_10m.tif") as s:
        wc = s.read(1)
    with rasterio.open(d / "aoi" / "aoi_mask_10m.tif") as s:
        aoi = s.read(1) == 1
    sp = np.load(d / "splits" / "tile_splits.npz")
    return dict(bands=bands, wc=wc, aoi=aoi, tile_splits=sp["tile_splits"], tile_px=int(sp["tile_px"]))


def split_masks(tile_splits: np.ndarray, tile_px: int, aoi: np.ndarray, valid: np.ndarray) -> dict[str, np.ndarray]:
    """Pixel masks of train / val / test: inside the polygon, with usable imagery, in that split's tiles
    (buffer tiles belong to none of them)."""
    px = tiles_to_pixels(tile_splits, tile_px)
    h, w = px.shape
    base = np.zeros(aoi.shape, dtype=bool)
    base[:h, :w] = True
    base &= aoi & valid
    out = {}
    for name, code in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        m = np.zeros(aoi.shape, dtype=bool)
        m[:h, :w] = px == code
        out[name] = m & base
    return out


def target_mask(wc: np.ndarray, classes=BUILT_UP) -> np.ndarray:
    return np.isin(wc, classes)


def coarsen(refl: np.ndarray, valid: np.ndarray, k: int = 4):
    """Validity-weighted k x k block mean of the bands (reflectance); returns (bands_c, valid_c)."""
    w = valid.astype(np.float32)
    bands_c = np.stack([block_mean(b, k, w) for b in refl]).astype(np.float32)
    valid_c = block_mean(w, k) >= 0.5
    bands_c[:, ~valid_c] = 0.0
    return bands_c, valid_c


def make_inputs(refl: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """5 reflectance bands + 5 spectral indices -> (10, H, W) float32; invalid pixels are zeroed."""
    x = np.concatenate([refl, compute_indices(refl)]).astype(np.float32)
    x[:, ~valid] = 0.0
    return x


def soft_target(label: np.ndarray, valid: np.ndarray, k: int) -> np.ndarray:
    """Fraction of target pixels inside each k x k block, over its valid pixels."""
    return block_mean(label.astype(np.float32), k, valid.astype(np.float32)).astype(np.float32)


def fit_norm(x: np.ndarray, mask: np.ndarray):
    """Per-channel mean/std over the masked (training) pixels only."""
    v = x[:, mask]
    return v.mean(axis=1).astype(np.float32), (v.std(axis=1) + 1e-6).astype(np.float32)


def apply_norm(x: np.ndarray, mean: np.ndarray, std: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = (x - mean[:, None, None]) / std[:, None, None]
    out[:, ~valid] = 0.0
    return out.astype(np.float32)


def sample_origins(allowed: np.ndarray, size: int, n: int, rng: np.random.Generator, min_frac: float = 0.3):
    """n top-left corners of size x size patches whose allowed share is at least min_frac."""
    h, w = allowed.shape
    ii = np.pad(allowed.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    stride = max(size // 4, 1)
    rs, cs = np.arange(0, h - size + 1, stride), np.arange(0, w - size + 1, stride)
    s = (ii[np.ix_(rs + size, cs + size)] - ii[np.ix_(rs, cs + size)]
         - ii[np.ix_(rs + size, cs)] + ii[np.ix_(rs, cs)])
    ok = np.argwhere(s >= min_frac * size * size)
    if len(ok) == 0:
        raise ValueError("no patch position satisfies min_frac; lower it or use a smaller patch")
    pick = ok[rng.integers(0, len(ok), size=n)]
    jit = rng.integers(0, stride, size=(n, 2))
    r = np.minimum(rs[pick[:, 0]] + jit[:, 0], h - size)
    c = np.minimum(cs[pick[:, 1]] + jit[:, 1], w - size)
    return np.stack([r, c], 1)


def augment(arrs: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """Same random rotation/flip on every (..., H, W) array."""
    k = int(rng.integers(0, 4))
    flip = bool(rng.integers(0, 2))
    out = []
    for a in arrs:
        a = np.rot90(a, k, axes=(-2, -1))
        out.append(np.ascontiguousarray(a[..., ::-1] if flip else a))
    return out
