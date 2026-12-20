"""Per-tile accuracy gain from replacing the coarse result with the fine result.

For tile i: dTP_i and dFP_i are the changes in correctly / falsely detected target pixels.
The normalised gain is g_i = (dTP_i - alpha * dFP_i) / G, where G is the number of target
pixels in the scene (with a minimum, so scenes with few or no targets do not blow up).
These terms need labels, so they are used only to compute rewards and to evaluate.
"""
from __future__ import annotations

import numpy as np

from .tiling import crop_to_multiple


def per_tile_sum(mask: np.ndarray, tile: int) -> np.ndarray:
    m = crop_to_multiple(np.asarray(mask), tile)
    h, w = m.shape
    return m.reshape(h // tile, tile, w // tile, tile).sum(axis=(1, 3)).ravel()


def tile_gain_terms(coarse: np.ndarray, fine: np.ndarray, label: np.ndarray, tile: int) -> dict:
    """coarse, fine, label: boolean (H, W) target masks at 10 m. Returns flat per-tile arrays."""
    coarse, fine, label = (np.asarray(x, dtype=bool) for x in (coarse, fine, label))
    if not (coarse.shape == fine.shape == label.shape):
        raise ValueError("coarse, fine and label must have the same shape")
    tp_c, fp_c = per_tile_sum(coarse & label, tile), per_tile_sum(coarse & ~label, tile)
    tp_f, fp_f = per_tile_sum(fine & label, tile), per_tile_sum(fine & ~label, tile)
    return {
        "dtp": (tp_f - tp_c).astype(np.float32),
        "dfp": (fp_f - fp_c).astype(np.float32),
        "target_px": per_tile_sum(label, tile).astype(np.float32),
        "fine_frac": (per_tile_sum(fine, tile) / float(tile * tile)).astype(np.float32),
    }


def normalised_gain(dtp, dfp, target_total, alpha: float = 1.0, g_min_px: float = 1024.0):
    """g = (dTP - alpha * dFP) / max(G, g_min_px)."""
    denom = max(float(target_total), float(g_min_px))
    return (np.asarray(dtp, dtype=np.float32) - alpha * np.asarray(dfp, dtype=np.float32)) / denom
