import numpy as np
import pytest

from rltiles.indices import INDEX_NAMES, bsi, compute_indices, ndbi, ndvi, ndwi, mndwi, to_reflectance
from rltiles.tiling import block_mean, tile_features


def test_ndvi_known_value():
    assert ndvi(np.float32(0.1), np.float32(0.5)) == pytest.approx(0.4 / 0.6, abs=1e-6)


def test_formulas_match_definitions():
    b2, b3, b4, b8, b11 = (np.float32(x) for x in (0.05, 0.1, 0.12, 0.3, 0.25))
    assert ndbi(b8, b11) == pytest.approx((b11 - b8) / (b11 + b8))
    assert ndwi(b3, b8) == pytest.approx((b3 - b8) / (b3 + b8))
    assert mndwi(b3, b11) == pytest.approx((b3 - b11) / (b3 + b11))
    assert bsi(b2, b4, b8, b11) == pytest.approx(((b11 + b4) - (b8 + b2)) / ((b11 + b4) + (b8 + b2)))


def test_zero_denominator_gives_zero():
    z = np.zeros((2, 2), dtype=np.float32)
    assert (ndvi(z, z) == 0).all()
    assert np.isfinite(compute_indices(np.zeros((5, 2, 2), dtype=np.float32))).all()


def test_compute_indices_order_and_shape():
    bands = np.random.default_rng(0).uniform(0.01, 0.4, size=(5, 4, 4)).astype(np.float32)
    out = compute_indices(bands)
    assert out.shape == (len(INDEX_NAMES), 4, 4)
    assert np.allclose(out[0], ndvi(bands[2], bands[3]))


def test_reflectance_scale():
    assert to_reflectance(np.array([5000], dtype=np.uint16))[0] == pytest.approx(0.5)


def test_block_mean_with_weights():
    a = np.arange(16, dtype=np.float32).reshape(4, 4)
    assert block_mean(a, 2).shape == (2, 2)
    w = np.zeros((4, 4), dtype=np.float32)
    w[0, 0] = 1  # only the top-left pixel of the first block counts
    assert block_mean(a, 2, w)[0, 0] == 0.0


def _bands(h=128, w=128):
    rng = np.random.default_rng(1)
    return rng.uniform(0.02, 0.4, size=(5, h, w)).astype(np.float32)


def test_tile_features_shape_and_names():
    feats, names, valid, grid = tile_features(_bands(), np.ones((128, 128), bool), tile_px=64)
    assert grid == (2, 2) and feats.shape == (4, len(names)) and valid.all()
    assert len(names) == 2 + 2 * len(INDEX_NAMES) + 2
    assert feats.dtype == np.float32 and "ndbi_mean" in names


def test_tile_features_aoi_marks_invalid_tiles():
    aoi = np.zeros((128, 128), dtype=np.uint8)
    aoi[:64, :64] = 1  # only the top-left tile is inside the polygon
    feats, names, valid, grid = tile_features(_bands(), np.ones((128, 128), bool), tile_px=64, aoi=aoi)
    assert valid.tolist() == [True, False, False, False]
    assert (feats[~valid] == 0).all()


def test_tile_features_crops_partial_tiles():
    feats, _, _, grid = tile_features(_bands(150, 140), np.ones((150, 140), bool), tile_px=64)
    assert grid == (2, 2)


def test_tile_features_uniform_scene():
    bands = np.ones((5, 64, 64), dtype=np.float32) * 0.2
    feats, names, _, _ = tile_features(bands, np.ones((64, 64), bool), tile_px=64)
    assert feats[0, names.index("ndvi_mean")] == pytest.approx(0.0, abs=1e-6)
    assert feats[0, names.index("ndvi_std")] == pytest.approx(0.0, abs=1e-6)


def test_coarse_prob_shape_mismatch_raises():
    with pytest.raises(ValueError):
        tile_features(_bands(), np.ones((128, 128), bool), coarse_prob=np.zeros((5, 5)), tile_px=64)


def test_coarse_prob_enters_features():
    p = np.ones((32, 32), dtype=np.float32)
    feats, names, _, _ = tile_features(_bands(), np.ones((128, 128), bool), coarse_prob=p, tile_px=64)
    assert feats[0, names.index("coarse_prob_mean")] == pytest.approx(1.0)
    assert feats[0, names.index("coarse_conf_mean")] == pytest.approx(1.0)
