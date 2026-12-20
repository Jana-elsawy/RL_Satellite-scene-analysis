"""Tile grid helpers and the cheap per-tile observations given to the RL agent.

Everything the agent sees is computed from 4x downsampled data (40 m), as in the methodology.
Ground-truth labels never enter this module.
"""
from __future__ import annotations

import numpy as np

from .indices import INDEX_NAMES, compute_indices


def crop_to_multiple(arr: np.ndarray, k: int) -> np.ndarray:
    h, w = arr.shape[-2:]
    return arr[..., : h // k * k, : w // k * k]


def block_mean(arr: np.ndarray, k: int, weights: np.ndarray | None = None) -> np.ndarray:
    """Mean over k x k blocks of the last two axes; optional (H, W) weights (e.g. validity)."""
    arr = crop_to_multiple(np.asarray(arr, dtype=np.float32), k)
    lead, (h, w) = arr.shape[:-2], arr.shape[-2:]
    a = arr.reshape(*lead, h // k, k, w // k, k)
    if weights is None:
        return a.mean(axis=(-3, -1))
    wt = crop_to_multiple(np.asarray(weights, dtype=np.float32), k).reshape(h // k, k, w // k, k)
    return (a * wt).sum(axis=(-3, -1)) / np.maximum(wt.sum(axis=(1, 3)), 1e-6)


def _tile_stats(x: np.ndarray, w: np.ndarray, t: int):
    """Weighted mean and std of x over t x t tiles. x, w: (H, W). Returns two (nty, ntx) arrays."""
    nty, ntx = x.shape[0] // t, x.shape[1] // t
    x = x[: nty * t, : ntx * t].reshape(nty, t, ntx, t)
    w = w[: nty * t, : ntx * t].reshape(nty, t, ntx, t)
    ws = np.maximum(w.sum(axis=(1, 3)), 1e-6)
    mean = (x * w).sum(axis=(1, 3)) / ws
    var = (((x - mean[:, None, :, None]) ** 2) * w).sum(axis=(1, 3)) / ws
    return mean, np.sqrt(var)


def tile_grid_shape(h: int, w: int, tile_px: int) -> tuple[int, int]:
    return h // tile_px, w // tile_px


def tile_features(
    bands_refl: np.ndarray,
    valid: np.ndarray,
    coarse_prob: np.ndarray | None = None,
    tile_px: int = 64,
    down: int = 4,
    aoi: np.ndarray | None = None,
    min_tile_valid: float = 0.5,
):
    """Per-tile feature table.

    bands_refl: (5, H, W) reflectance (BAND_ORDER). valid: (H, W) bool, False where nodata.
    coarse_prob: optional (H // down, W // down) probability map from the coarse model.
    aoi: optional (H, W) 0/1 polygon mask. Tiles below `min_tile_valid` coverage are invalid.
    Returns (features (N, d) float32, names, tile_valid (N,) bool, grid (nty, ntx)).
    Columns: row, col (normalised), mean/std of each spectral index, coarse mean prob and confidence.
    """
    if tile_px % down:
        raise ValueError("tile_px must be a multiple of down")
    bands = crop_to_multiple(np.asarray(bands_refl, dtype=np.float32), tile_px)
    valid = crop_to_multiple(np.asarray(valid), tile_px)
    h, w = valid.shape
    nty, ntx = tile_grid_shape(h, w, tile_px)
    t = tile_px // down

    wt = valid.astype(np.float32)
    lr = block_mean(bands, down, wt)  # (5, h/down, w/down)
    valid_lr = (block_mean(wt[None], down)[0] >= 0.5).astype(np.float32)
    idx = compute_indices(lr)

    rr, cc = np.meshgrid(np.arange(nty), np.arange(ntx), indexing="ij")
    cols = [rr.ravel() / max(nty - 1, 1), cc.ravel() / max(ntx - 1, 1)]
    names = ["row", "col"]
    for k, name in enumerate(INDEX_NAMES):
        mean, std = _tile_stats(idx[k], valid_lr, t)
        cols += [mean.ravel(), std.ravel()]
        names += [f"{name}_mean", f"{name}_std"]

    if coarse_prob is None:
        p = np.zeros(lr.shape[1:], dtype=np.float32)
    else:
        p = crop_to_multiple(np.asarray(coarse_prob, dtype=np.float32), t)[: lr.shape[1], : lr.shape[2]]
        if p.shape != lr.shape[1:]:
            raise ValueError(f"coarse_prob shape {p.shape} does not match low-res grid {lr.shape[1:]}")
    ones = np.ones_like(p)
    p_mean, _ = _tile_stats(p, ones, t)
    conf_mean, _ = _tile_stats(np.abs(2 * p - 1), ones, t)
    cols += [p_mean.ravel(), conf_mean.ravel()]
    names += ["coarse_prob_mean", "coarse_conf_mean"]

    if aoi is not None:
        cover = block_mean(crop_to_multiple(np.asarray(aoi, dtype=np.float32), tile_px)[None], tile_px)[0]
    else:
        cover = block_mean(wt[None], tile_px)[0]
    tile_valid = (cover >= min_tile_valid).ravel()
    feats = np.stack(cols, axis=1).astype(np.float32)
    feats[~tile_valid] = 0.0
    return feats, tuple(names), tile_valid, (nty, ntx)
