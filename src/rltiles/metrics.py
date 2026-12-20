"""Segmentation scores for the merged map (fine where selected, coarse elsewhere)."""
from __future__ import annotations

import numpy as np

from .tiling import crop_to_multiple


def selected_pixel_mask(selected: np.ndarray, grid: tuple[int, int], tile: int) -> np.ndarray:
    """selected: (N,) bool over row-major tiles -> (H, W) bool pixel mask."""
    sel = np.asarray(selected, dtype=bool).reshape(grid)
    return np.kron(sel, np.ones((tile, tile), dtype=bool)).astype(bool)


def merge_masks(coarse: np.ndarray, fine: np.ndarray, selected: np.ndarray, grid, tile: int) -> np.ndarray:
    coarse = crop_to_multiple(np.asarray(coarse, dtype=bool), tile)
    fine = crop_to_multiple(np.asarray(fine, dtype=bool), tile)
    pix = selected_pixel_mask(selected, grid, tile)
    return np.where(pix, fine, coarse)


def confusion(pred: np.ndarray, label: np.ndarray, region: np.ndarray | None = None):
    pred, label = np.asarray(pred, dtype=bool), np.asarray(label, dtype=bool)
    if region is not None:
        region = np.asarray(region, dtype=bool)
        pred, label = pred[region], label[region]
    return int((pred & label).sum()), int((pred & ~label).sum()), int((~pred & label).sum())


def scores(tp: int, fp: int, fn: int) -> dict:
    def div(a, b):
        return a / b if b else 0.0
    return {
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),
        "f1": div(2 * tp, 2 * tp + fp + fn),
        "iou": div(tp, tp + fp + fn),
    }
