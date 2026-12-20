"""From model predictions to scene tables, and from a tile selection to merged-map scores.

Pure numpy: the same code builds the training tables offline and runs inside the evaluation container.
"""
from __future__ import annotations

import numpy as np

from .gains import tile_gain_terms
from .indices import to_reflectance
from .metrics import confusion, merge_masks, scores
from .scene import SceneTable
from .tiling import block_mean, tile_features

TILE_PX = 64
DOWN = 4


def build_scene(scene_id, bands, aoi, label, coarse_prob, fine_prob, tile_splits, split_code,
                thr: float = 0.5, tile_px: int = TILE_PX, down: int = DOWN) -> SceneTable:
    """Tile table of a whole grid, with only the tiles of one split marked valid.

    bands: (5, H, W) uint16 composite; aoi (H, W) bool; label (H, W) bool target mask;
    coarse_prob, fine_prob: (H, W) probabilities at 10 m; tile_splits: (rows, cols) split labels.
    Features come from the imagery and the coarse model only. Label-derived terms (dtp, dfp,
    target_px) are for rewards and scoring; fine_frac is what inspecting a tile reveals.
    """
    refl = to_reflectance(bands)
    valid_px = bands[0] > 0
    feats, names, tile_valid, grid = tile_features(refl, valid_px, block_mean(coarse_prob, down), tile_px, down, aoi)
    terms = tile_gain_terms(coarse_prob >= thr, fine_prob >= thr, label, tile_px)
    if tile_splits.shape != grid:
        raise ValueError(f"tile_splits {tile_splits.shape} does not match the tile grid {grid}")
    valid = tile_valid & (tile_splits.ravel() == split_code)
    feats = feats.copy()
    feats[~valid] = 0.0
    return SceneTable(scene_id=scene_id, grid=grid, features=feats, valid=valid, feature_names=names, **terms)


def selection_to_global(windows: list[SceneTable], picks: list[list[int]], grid: tuple[int, int], win: int = 8) -> np.ndarray:
    """Window-local tile indices -> boolean mask over the whole (rows * cols) tile grid."""
    sel = np.zeros(grid[0] * grid[1], dtype=bool)
    for w, tiles in zip(windows, picks):
        for t in tiles:
            i, j = divmod(int(t), win)
            r, c = w.origin[0] + i, w.origin[1] + j
            if r < grid[0] and c < grid[1]:
                sel[r * grid[1] + c] = True
    return sel


def score_selection(selected: np.ndarray, eval_tiles: np.ndarray, coarse_mask, fine_mask, label,
                    grid: tuple[int, int], tile_px: int = TILE_PX) -> dict:
    """Merged map (fine on `selected` tiles, coarse elsewhere), scored over the `eval_tiles` tiles only."""
    merged = merge_masks(coarse_mask, fine_mask, selected, grid, tile_px)
    h, w = merged.shape
    region = np.kron(eval_tiles.reshape(grid), np.ones((tile_px, tile_px), dtype=bool)).astype(bool)
    tp, fp, fn = confusion(merged, np.asarray(label, dtype=bool)[:h, :w], region)
    out = scores(tp, fp, fn)
    out.update(tp=tp, fp=fp, fn=fn, tiles_analysed=int((selected & eval_tiles).sum()), tiles_total=int(eval_tiles.sum()))
    return out
