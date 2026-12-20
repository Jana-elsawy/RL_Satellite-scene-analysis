import numpy as np
import pytest

from rltiles.gains import normalised_gain, tile_gain_terms
from rltiles.metrics import confusion, merge_masks, scores
from rltiles.scene import SceneTable, apply_scaler, compute_gains, fit_scaler, split_into_windows
from conftest import scene_from_gains


def _masks():
    label = np.zeros((4, 4), bool)
    label[:2, :2] = True  # tile 0 is all target
    coarse = np.zeros((4, 4), bool)
    fine = np.zeros((4, 4), bool)
    fine[:2, :2] = True  # fine finds tile 0: +4 TP
    fine[:2, 2:] = True  # and wrongly flags tile 1: +4 FP
    return coarse, fine, label


def test_gain_terms():
    coarse, fine, label = _masks()
    t = tile_gain_terms(coarse, fine, label, tile=2)
    assert t["dtp"].tolist() == [4, 0, 0, 0]
    assert t["dfp"].tolist() == [0, 4, 0, 0]
    assert t["target_px"].tolist() == [4, 0, 0, 0]
    assert t["fine_frac"].tolist() == [1, 1, 0, 0]


def test_normalised_gain_alpha_and_minimum():
    assert normalised_gain([4], [4], 4, alpha=1.0, g_min_px=1) == pytest.approx(0.0)
    assert normalised_gain([4], [0], 4, alpha=1.0, g_min_px=1) == pytest.approx(1.0)
    assert normalised_gain([4], [0], 0, alpha=1.0, g_min_px=8) == pytest.approx(0.5)  # no targets: minimum G


def test_gain_shape_mismatch_raises():
    with pytest.raises(ValueError):
        tile_gain_terms(np.zeros((4, 4)), np.zeros((2, 2)), np.zeros((4, 4)), 2)


def test_merge_and_scores():
    coarse, fine, label = _masks()
    sel = np.array([True, False, False, False])
    merged = merge_masks(coarse, fine, sel, (2, 2), 2)
    assert merged[:2, :2].all() and not merged[:2, 2:].any()
    tp, fp, fn = confusion(merged, label)
    assert (tp, fp, fn) == (4, 0, 0)
    assert scores(tp, fp, fn)["iou"] == 1.0
    assert scores(0, 0, 0) == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "iou": 0.0}


def test_compute_gains_zero_for_invalid():
    s = scene_from_gains([0.4, 0.3, 0.2], valid=[True, True, False])
    g = compute_gains(s)
    assert g[2] == 0.0 and g[0] == pytest.approx(0.4 * 10000 / 10000, abs=1e-4)


def test_save_load_roundtrip(tmp_path):
    s = scene_from_gains([0.4, 0.3, 0.2, 0.1])
    p = tmp_path / "s.npz"
    s.save(p)
    r = SceneTable.load(p)
    assert r.scene_id == s.scene_id and r.grid == s.grid and r.feature_names == s.feature_names
    assert np.array_equal(r.features, s.features) and np.array_equal(r.valid, s.valid)


def _grid_scene(rows=5, cols=7):
    n = rows * cols
    valid = np.ones(n, bool)
    return SceneTable(
        scene_id="big", grid=(rows, cols), features=np.arange(n * 2, dtype=np.float32).reshape(n, 2),
        dtp=np.arange(n, dtype=np.float32), dfp=np.zeros(n, np.float32), target_px=np.ones(n, np.float32),
        fine_frac=np.zeros(n, np.float32), valid=valid, feature_names=("a", "b"),
    )


def test_split_into_windows_pads_and_keeps_all_tiles():
    wins = split_into_windows(_grid_scene(), win=4, min_valid=1)
    assert len(wins) == 4  # ceil(5/4) * ceil(7/4)
    assert all(w.n_tiles == 16 for w in wins)
    assert sum(w.n_valid for w in wins) == 35  # padding is invalid, nothing is lost or duplicated
    assert wins[0].origin == (0, 0) and wins[1].origin == (0, 4)


def test_split_drops_sparse_windows():
    # window valid counts on the 5x7 grid: (0,0)=16, (0,4)=12, (4,0)=4, (4,4)=3
    wins = split_into_windows(_grid_scene(), win=4, min_valid=13)
    assert [w.origin for w in wins] == [(0, 0)]


def test_scaler_uses_only_valid_training_tiles():
    a = scene_from_gains([0.1, 0.2, 0.3], valid=[True, True, False])
    a.features[:] = np.array([[1.0], [3.0], [999.0]], dtype=np.float32).repeat(3, axis=1)
    mean, std = fit_scaler([a])
    assert mean[0] == pytest.approx(2.0) and std[0] == pytest.approx(1.0)
    b = apply_scaler(a, mean, std)
    assert b.features[0, 0] == pytest.approx(-1.0) and (b.features[2] == 0).all()
