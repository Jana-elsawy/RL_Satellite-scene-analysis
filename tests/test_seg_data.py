import numpy as np
import pytest

from rltiles.seg_data import (apply_norm, augment, coarsen, fit_norm, make_inputs, sample_origins, soft_target,
                              split_masks, target_mask)
from rltiles.splits import TEST, TRAIN, VAL, BUFFER


def test_make_inputs_shape_and_invalid_zeroed():
    refl = np.random.default_rng(0).uniform(0.05, 0.4, (5, 16, 16)).astype(np.float32)
    valid = np.ones((16, 16), bool)
    valid[3, 3] = False
    x = make_inputs(refl, valid)
    assert x.shape == (10, 16, 16) and (x[:, 3, 3] == 0).all() and np.isfinite(x).all()


def test_coarsen_uses_only_valid_pixels():
    refl = np.ones((5, 8, 8), np.float32)
    refl[:, :4, :4] = 5.0  # first block: one valid pixel holding 5.0, three invalid ones holding junk
    valid = np.ones((8, 8), bool)
    valid[:4, :4] = False
    valid[0, 0] = True
    refl[:, 1, 1] = 100.0  # an invalid pixel with junk
    c, vc = coarsen(refl, valid, k=4)
    assert c.shape == (5, 2, 2) and vc.tolist() == [[False, True], [True, True]]  # 1/16 valid -> block invalid
    assert (c[:, 0, 0] == 0).all() and np.allclose(c[:, 1, 1], 1.0)


def test_soft_target_is_block_fraction():
    lab = np.zeros((8, 8), bool)
    lab[:4, :2] = True
    t = soft_target(lab, np.ones((8, 8), bool), 4)
    assert t[0, 0] == pytest.approx(0.5) and t[0, 1] == 0 and t.shape == (2, 2)


def test_norm_uses_only_masked_pixels():
    x = np.zeros((2, 4, 4), np.float32)
    x[:, :2] = [[[1.0]], [[10.0]]]
    x[:, 2:] = 999.0
    m = np.zeros((4, 4), bool)
    m[:2] = True
    mean, std = fit_norm(x, m)
    assert mean.tolist() == [1.0, 10.0]
    z = apply_norm(x, mean, std, np.ones((4, 4), bool))
    assert np.allclose(z[:, :2], 0.0)


def test_split_masks_disjoint_and_inside_aoi():
    ts = np.array([[TRAIN, VAL], [TEST, BUFFER]], np.int8)
    aoi = np.ones((4, 4), bool)
    aoi[0, 0] = False
    valid = np.ones((4, 4), bool)
    m = split_masks(ts, 2, aoi, valid)
    assert not (m["train"] & m["val"]).any() and not (m["train"] & m["test"]).any() and not (m["val"] & m["test"]).any()
    assert m["train"].sum() == 3 and m["val"].sum() == 4 and m["test"].sum() == 4  # (0,0) is outside the polygon
    assert not (m["train"] | m["val"] | m["test"])[2:, 2:].any()  # buffer tiles belong to nobody


def test_target_mask():
    assert target_mask(np.array([10, 50, 60])).tolist() == [False, True, False]


def test_sample_origins_respects_allowed_region():
    allowed = np.zeros((100, 100), bool)
    allowed[:50, :50] = True
    o = sample_origins(allowed, 20, 200, np.random.default_rng(0), min_frac=0.9)
    assert o.shape == (200, 2)
    # accepted at >= 90% allowed; jitter of up to stride-1 = 4 px in each axis can lose a further 1-(16/20)^2 = 36%
    assert min(allowed[r:r + 20, c:c + 20].mean() for r, c in o) >= 0.9 * 0.64 - 1e-9
    assert (o[:, 0] <= 80).all() and (o[:, 1] <= 80).all()


def test_sample_origins_raises_when_impossible():
    with pytest.raises(ValueError):
        sample_origins(np.zeros((40, 40), bool), 16, 5, np.random.default_rng(0))


def test_augment_is_consistent_across_arrays():
    rng = np.random.default_rng(3)
    a = np.arange(16, dtype=np.float32).reshape(4, 4)
    b = np.stack([a, a * 2])
    for _ in range(10):
        x, y = augment([a, b], rng)
        assert np.array_equal(y[0], x) and np.array_equal(y[1], x * 2)
        assert sorted(x.ravel()) == sorted(a.ravel())
