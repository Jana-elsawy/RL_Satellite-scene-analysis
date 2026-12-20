"""Spatial block splits for one study area.

The grid of 640 m tiles is cut into square blocks of `block_tiles` x `block_tiles` tiles (8 -> 5.12 km,
the same size as an RL episode window, so a window never straddles two splits). Whole blocks go to
train / val / test. Train tiles that lie within `buffer_tiles` of a val or test tile are set aside as
buffer, so spatial autocorrelation and the U-Net receptive field cannot carry label information across
a split boundary.

Splits are chosen by a seeded random search that keeps the class mix of val and test close to the whole
area and never lets a val block touch a test block.
"""
from __future__ import annotations

import numpy as np

TRAIN, VAL, TEST, BUFFER, OUTSIDE = 0, 1, 2, 3, -1
SPLIT_NAMES = {TRAIN: "train", VAL: "val", TEST: "test", BUFFER: "buffer", OUTSIDE: "outside"}


def block_index(grid: tuple[int, int], block_tiles: int = 8) -> np.ndarray:
    rows, cols = grid
    n_bc = -(-cols // block_tiles)
    r = np.arange(rows)[:, None] // block_tiles
    c = np.arange(cols)[None, :] // block_tiles
    return (r * n_bc + c).astype(np.int32)


def dilate(mask: np.ndarray, k: int) -> np.ndarray:
    """Chebyshev dilation by k tiles, without wrap-around."""
    if k <= 0:
        return mask.copy()
    h, w = mask.shape
    padded = np.pad(mask, k)
    out = np.zeros_like(mask)
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            out |= padded[dy:dy + h, dx:dx + w]
    return out


def block_table(valid: np.ndarray, class_frac: np.ndarray, block_tiles: int = 8):
    """Per block: number of valid tiles and mean class fractions over its valid tiles.

    `valid` is (rows, cols) bool; `class_frac` is (rows, cols, K). Returns (ids, n_valid, frac, (br, bc)).
    """
    blk = block_index(valid.shape, block_tiles)
    n_bc = -(-valid.shape[1] // block_tiles)
    ids = np.unique(blk[valid])
    n_valid = np.array([(valid & (blk == i)).sum() for i in ids])
    frac = np.array([class_frac[valid & (blk == i)].mean(axis=0) for i in ids])
    pos = np.array([(i // n_bc, i % n_bc) for i in ids])
    return ids, n_valid, frac, pos


def assign_blocks(n_valid, frac, pos, fractions=(0.6, 0.2, 0.2), seed=0, min_valid=8, n_iter=20000):
    """Return an int array (len(ids)) of TRAIN/VAL/TEST per block; -1 for blocks too sparse to use."""
    n_valid = np.asarray(n_valid)
    usable = np.where(n_valid >= min_valid)[0]
    if len(usable) < 3:
        raise ValueError("fewer than 3 usable blocks; lower min_valid or block_tiles")
    total = n_valid[usable].sum()
    overall = (frac[usable] * n_valid[usable, None]).sum(0) / total
    want_val, want_test = fractions[1] * total, fractions[2] * total
    adj = (np.abs(pos[:, None, 0] - pos[None, :, 0]) <= 1) & (np.abs(pos[:, None, 1] - pos[None, :, 1]) <= 1)
    rng = np.random.default_rng(seed)
    best, best_score = None, np.inf
    for _ in range(n_iter):
        order = rng.permutation(usable)
        lab = np.full(len(n_valid), -1, dtype=np.int8)
        lab[usable] = TRAIN
        acc = 0
        for b in order:  # fill test, then val, until each reaches its tile share
            if acc < want_test:
                lab[b] = TEST
                acc += n_valid[b]
            else:
                break
        acc_v = 0
        for b in order:
            if lab[b] == TEST:
                continue
            if acc_v < want_val:
                lab[b] = VAL
                acc_v += n_valid[b]
            else:
                break
        t, v = lab == TEST, lab == VAL
        if adj[np.ix_(v, t)].any():  # val and test blocks must not touch (diagonals included)
            continue
        score = 0.0
        for m, want in ((t, want_test), (v, want_val)):
            mix = (frac[m] * n_valid[m, None]).sum(0) / n_valid[m].sum()
            score += np.abs(mix - overall).sum() + 2.0 * abs(n_valid[m].sum() - want) / total
        tr = lab == TRAIN  # train must also resemble the whole area, or the model never sees a class it is tested on
        score += np.abs((frac[tr] * n_valid[tr, None]).sum(0) / n_valid[tr].sum() - overall).sum()
        if score < best_score:
            best, best_score = lab.copy(), score
    if best is None:
        raise RuntimeError("no val/test arrangement without touching blocks; relax fractions")
    return best


def tile_splits(valid, block_labels, ids, block_tiles=8, buffer_tiles=2):
    """Per-tile label grid: TRAIN / VAL / TEST / BUFFER / OUTSIDE."""
    blk = block_index(valid.shape, block_tiles)
    lut = {int(i): int(l) for i, l in zip(ids, block_labels)}
    out = np.full(valid.shape, OUTSIDE, dtype=np.int8)
    for i, l in lut.items():
        if l >= 0:
            out[valid & (blk == i)] = l
    held_out = dilate((out == VAL) | (out == TEST), buffer_tiles)
    out[(out == TRAIN) & held_out] = BUFFER
    return out


def tiles_to_pixels(tile_labels: np.ndarray, tile_px: int = 64) -> np.ndarray:
    return np.repeat(np.repeat(tile_labels, tile_px, axis=0), tile_px, axis=1)
