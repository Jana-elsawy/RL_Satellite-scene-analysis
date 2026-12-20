import numpy as np
import pytest

from rltiles.splits import (BUFFER, OUTSIDE, TEST, TRAIN, VAL, assign_blocks, block_index, block_table, dilate,
                            tile_splits, tiles_to_pixels)


def _area(rows=24, cols=24, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:rows, :cols]
    valid = (yy + xx > 6) & (yy + xx < rows + cols - 8)  # diagonal band, like the polygon
    frac = rng.dirichlet(np.ones(4), size=(rows, cols)).astype(np.float32)
    return valid, frac


def test_block_index_shape_and_blocks():
    b = block_index((10, 10), 4)
    assert b.shape == (10, 10) and b[0, 0] == 0 and b[0, 4] == 1 and b[4, 0] == 3 and b[9, 9] == 8


def test_dilate_has_no_wraparound():
    m = np.zeros((6, 6), bool)
    m[0, 0] = True
    d = dilate(m, 1)
    assert d[:2, :2].all() and d.sum() == 4  # nothing leaks to the far edge


def _split(seed=0, buffer_tiles=2):
    valid, frac = _area()
    ids, n_valid, f, pos = block_table(valid, frac, 8)
    lab = assign_blocks(n_valid, f, pos, seed=seed, min_valid=4, n_iter=3000)
    return valid, ids, lab, tile_splits(valid, lab, ids, 8, buffer_tiles), pos


def test_every_valid_tile_labelled_and_invalid_outside():
    valid, ids, lab, t, _ = _split()
    assert (t[~valid] == OUTSIDE).all()
    # a valid tile is left OUTSIDE only if its block is too sparse (< min_valid = 4 valid tiles)
    blk = block_index(valid.shape, 8)
    for i in np.unique(blk[valid & (t == OUTSIDE)]):
        assert (valid & (blk == i)).sum() < 4
    assert set(np.unique(t[valid])) <= {TRAIN, VAL, TEST, BUFFER, OUTSIDE}


def test_blocks_are_not_split_across_sets():
    valid, ids, lab, t, _ = _split()
    blk = block_index(valid.shape, 8)
    for i in ids:
        held = np.unique(t[valid & (blk == i)])
        held = held[held != BUFFER]
        assert len(held) <= 1  # one split per block (buffer tiles are the only exception)


def test_val_and_test_blocks_do_not_touch():
    valid, ids, lab, t, pos = _split()
    v, te = pos[lab == VAL], pos[lab == TEST]
    assert len(v) and len(te)
    for a in v:
        for b in te:
            assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) > 1


def test_no_train_tile_near_held_out_tiles():
    valid, ids, lab, t, _ = _split(buffer_tiles=2)
    held = dilate((t == VAL) | (t == TEST), 2)
    assert not (held & (t == TRAIN)).any()
    assert (t == BUFFER).sum() > 0


def test_split_is_deterministic_and_seed_dependent():
    a = _split(seed=1)[2]
    b = _split(seed=1)[2]
    c = _split(seed=2)[2]
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_class_mix_is_close_to_overall():
    valid, frac = _area()
    ids, n_valid, f, pos = block_table(valid, frac, 8)
    lab = assign_blocks(n_valid, f, pos, seed=0, min_valid=4, n_iter=3000)
    overall = frac[valid].mean(0)
    for s in (VAL, TEST):
        m = lab == s
        mix = (f[m] * n_valid[m, None]).sum(0) / n_valid[m].sum()
        assert np.abs(mix - overall).max() < 0.1


def test_too_few_blocks_raises():
    with pytest.raises(ValueError):
        assign_blocks(np.array([10, 10]), np.zeros((2, 4)), np.array([[0, 0], [0, 1]]), min_valid=4)


def test_tiles_to_pixels():
    t = np.array([[0, 1], [2, 3]], dtype=np.int8)
    p = tiles_to_pixels(t, 3)
    assert p.shape == (6, 6) and p[0, 0] == 0 and p[0, 5] == 1 and p[5, 0] == 2 and p[5, 5] == 3
