import numpy as np
import pytest

from rltiles.baselines import OraclePolicy, RandomPolicy
from rltiles.evaluate import evaluate_policies, reference_rows, summarise, window_budget
from rltiles.scene import split_into_windows
from rltiles.splits import TEST, TRAIN, VAL
from rltiles.system import build_scene, score_selection, selection_to_global

T = 16  # small tiles keep the synthetic scene tiny


def synth(rows=4, cols=4, seed=0):
    rng = np.random.default_rng(seed)
    h, w = rows * T, cols * T
    bands = rng.integers(500, 4000, size=(5, h, w)).astype(np.uint16)
    label = rng.random((h, w)) < 0.4
    # coarse model: right about 70% of pixels; fine model: right about 95%
    coarse = np.where(rng.random((h, w)) < 0.7, label, ~label).astype(np.float32)
    fine = np.where(rng.random((h, w)) < 0.95, label, ~label).astype(np.float32)
    return bands, np.ones((h, w), bool), label, coarse, fine


def splits_grid(rows=4, cols=4):
    s = np.full((rows, cols), TRAIN, np.int8)
    s[:, 2:] = TEST
    s[0, 0] = VAL
    return s


def test_build_scene_marks_only_the_requested_split_valid():
    bands, aoi, label, coarse, fine = synth()
    sp = splits_grid()
    sc = build_scene("t", bands, aoi, label, coarse, fine, sp, TEST, tile_px=T)
    assert sc.grid == (4, 4) and sc.n_tiles == 16
    assert sc.valid.reshape(4, 4)[:, 2:].all() and not sc.valid.reshape(4, 4)[:, :2].any()
    assert (sc.features[~sc.valid] == 0).all()
    assert "coarse_prob_mean" in sc.feature_names


def test_gain_terms_match_a_direct_count():
    bands, aoi, label, coarse, fine = synth()
    sc = build_scene("t", bands, aoi, label, coarse, fine, splits_grid(), TEST, tile_px=T)
    r, c = 1, 3
    sl = (slice(r * T, (r + 1) * T), slice(c * T, (c + 1) * T))
    c_mask, f_mask, y = coarse[sl] >= 0.5, fine[sl] >= 0.5, label[sl]
    want = (f_mask & y).sum() - (c_mask & y).sum()
    assert sc.dtp[r * 4 + c] == want
    assert sc.target_px[r * 4 + c] == y.sum()
    assert sc.fine_frac[r * 4 + c] == pytest.approx(f_mask.mean())


def test_split_grid_shape_mismatch_raises():
    bands, aoi, label, coarse, fine = synth()
    with pytest.raises(ValueError):
        build_scene("t", bands, aoi, label, coarse, fine, np.zeros((3, 3), np.int8), TEST, tile_px=T)


def test_selection_to_global_uses_window_origin():
    bands, aoi, label, coarse, fine = synth(rows=16, cols=16)
    sp = np.full((16, 16), TEST, np.int8)
    sc = build_scene("t", bands, aoi, label, coarse, fine, sp, TEST, tile_px=T)
    wins = split_into_windows(sc, 8, min_valid=4)
    assert [w.origin for w in wins] == [(0, 0), (0, 8), (8, 0), (8, 8)]
    sel = selection_to_global(wins, [[0], [9], [], [63]], sc.grid, 8)
    assert np.flatnonzero(sel).tolist() == [0, 1 * 16 + 9, 15 * 16 + 15]


def test_score_selection_extremes_equal_the_two_models():
    bands, aoi, label, coarse, fine = synth()
    sc = build_scene("t", bands, aoi, label, coarse, fine, splits_grid(), TEST, tile_px=T)
    ev = sc.valid
    kw = dict(eval_tiles=ev, coarse_mask=coarse >= 0.5, fine_mask=fine >= 0.5, label=label, grid=sc.grid, tile_px=T)
    none = score_selection(np.zeros(16, bool), **kw)
    full = score_selection(ev.copy(), **kw)
    region = np.kron(ev.reshape(4, 4), np.ones((T, T), bool))
    assert none["tp"] == int(((coarse >= 0.5) & label & region).sum())
    assert full["tp"] == int(((fine >= 0.5) & label & region).sum())
    assert full["f1"] > none["f1"] and none["tiles_analysed"] == 0 and full["tiles_analysed"] == 8


def test_picking_tiles_outside_the_eval_region_is_not_counted():
    bands, aoi, label, coarse, fine = synth()
    ev = np.zeros(16, bool)
    ev[[2, 3]] = True
    sel = np.zeros(16, bool)
    sel[[0, 2]] = True
    r = score_selection(sel, ev, coarse >= 0.5, fine >= 0.5, label, (4, 4), T)
    assert r["tiles_analysed"] == 1 and r["tiles_total"] == 2


def test_window_budget_bounds():
    bands, aoi, label, coarse, fine = synth()
    sc = build_scene("t", bands, aoi, label, coarse, fine, splits_grid(), TEST, tile_px=T)
    assert window_budget(sc, 0.0) == 1 and window_budget(sc, 1.0) == 8 and window_budget(sc, 0.5) == 4


def test_oracle_beats_random_on_the_merged_map():
    bands, aoi, label, coarse, fine = synth(rows=16, cols=16, seed=3)
    sp = np.full((16, 16), TEST, np.int8)
    sc = build_scene("t", bands, aoi, label, coarse, fine, sp, TEST, tile_px=T)
    wins = split_into_windows(sc, 8, min_valid=4)
    common = dict(grid=sc.grid, eval_tiles=sc.valid.copy(), coarse_mask=coarse >= 0.5, fine_mask=fine >= 0.5,
                  label=label, tile_px=T)
    sel = {}
    res = evaluate_policies(wins, {"random": [RandomPolicy(s) for s in range(3)], "oracle": [OraclePolicy()]},
                            (0.25,), lam=0.0, beta=0.5, alpha=1.0, seed=0, selections=sel, **common)
    summ = summarise(res)
    assert summ["oracle"][0.25]["f1"][0] > summ["random"][0.25]["f1"][0]
    assert summ["random"][0.25]["n_seeds"] == 3 and ("oracle", 0.25, 0) in sel
    assert summ["oracle"][0.25]["tiles_analysed"][0] == pytest.approx(0.25 * 256, abs=8)
    refs = reference_rows(**common)
    assert refs["coarse_only"]["f1"] < summ["oracle"][0.25]["f1"][0] < refs["full_scan"]["f1"]
