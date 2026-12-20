#!/usr/bin/env python
"""Turn the two U-Nets' predictions into per-tile scene tables (features, fine-model reveal, gains).

The VAL blocks are the RL training set: the U-Nets never trained on them, so their predictions there are
honest held-out predictions and the gains g_i are not inflated. TRAIN-block tiles are NOT used for the
agent, because in-sample U-Net predictions would shrink the coarse-to-fine gap. The TEST tables are built
here only so the evaluation can be checked end to end; no agent or hyperparameter was chosen with them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rltiles.metrics import confusion, scores  # noqa: E402
from rltiles.scene import compute_gains  # noqa: E402
from rltiles.seg_data import load_arrays, split_masks, target_mask  # noqa: E402
from rltiles.splits import TEST, VAL  # noqa: E402
from rltiles.system import build_scene  # noqa: E402

LAM = 0.002


def main() -> int:
    d = load_arrays(ROOT / "data")
    bands, aoi = d["bands"], d["aoi"]
    label = target_mask(d["wc"])
    pdir = ROOT / "data" / "predictions"
    coarse = np.load(pdir / "coarse_prob_10m.npy").astype(np.float32)
    fine = np.load(pdir / "fine_prob_10m.npy").astype(np.float32)
    out = ROOT / "data" / "scenes"
    out.mkdir(exist_ok=True)

    masks = split_masks(d["tile_splits"], d["tile_px"], aoi, bands[0] > 0)
    print("pixel scores of the two models on VAL (threshold 0.5, 10 m):")
    for nm, p in (("coarse", coarse), ("fine", fine)):
        s = scores(*confusion(p[masks["val"]] >= 0.5, label[masks["val"]]))
        print(f"  {nm:6} " + "  ".join(f"{k} {v:.3f}" for k, v in s.items()))

    for name, code in (("val", VAL), ("test", TEST)):
        sc = build_scene(name, bands, aoi, label, coarse, fine, d["tile_splits"], code)
        sc.save(out / f"{name}.npz")
    sc = SceneTable_load(out / "val.npz")
    g = compute_gains(sc)[sc.valid]
    print(f"\nVAL tiles: {len(g)}   normalised gain g_i (whole-grid normaliser, indicative)")
    print(f"  mean {g.mean():+.5f}   median {np.median(g):+.5f}   min {g.min():+.5f}   max {g.max():+.5f}")
    print(f"  tiles with g_i > lam ({LAM}): {int((g > LAM).sum())} ({100 * (g > LAM).mean():.0f}%)   "
          f"negative: {int((g < 0).sum())} ({100 * (g < 0).mean():.0f}%)")
    pos = np.sort(g[g > 0])[::-1]
    tot = pos.sum()
    for frac in (0.1, 0.25, 0.5):
        k = max(1, int(round(frac * len(g))))
        print(f"  best {int(frac * 100):2d}% of tiles ({k}) hold {100 * pos[:k].sum() / tot:.0f}% of the positive gain")
    print(f"wrote {out / 'val.npz'} and {out / 'test.npz'}")
    return 0


def SceneTable_load(p):
    from rltiles.scene import SceneTable
    return SceneTable.load(p)


if __name__ == "__main__":
    sys.exit(main())
