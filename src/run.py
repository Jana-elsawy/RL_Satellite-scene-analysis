#!/usr/bin/env python
"""Container entrypoint: load the saved models, evaluate on the held-out TEST blocks, print the numbers.

Runs with no arguments. Nothing is trained here. Pipeline on the baked-in study area (or a
study_area.npz in /data, if one is supplied):
  1. coarse U-Net on the whole composite (40 m);  fine U-Net on the test tiles (10 m);
  2. per-tile features -> windows of 8x8 tiles -> every policy picks tiles at equal budgets;
  3. merged map (fine on picked tiles, coarse elsewhere) scored against ESA WorldCover built-up.
Everything is written to /out.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP / "src"))

SEED = 0
BUDGETS = (0.10, 0.25, 0.50)
N_SEEDS = 5
WIN = 8
POLICY_ORDER = ["random", "ndbi_rank", "ndvi_low_rank", "uncertainty", "ridge_ranker", "onestep_reinforce", "dqn", "oracle"]


def log(*a):
    print(*a, flush=True)


def choose_input(data_dir: Path, assets: Path):
    cand = data_dir / "study_area.npz"
    if data_dir.is_dir() and cand.is_file():
        return cand, f"{cand} (supplied in /data)"
    empty = (not data_dir.is_dir()) or not any(data_dir.iterdir())
    why = "is empty" if empty else "has no study_area.npz"
    return assets / "study_area.npz", f"baked-in study area ({data_dir} {why})"


def load_policies(models: Path, d: int, n_tiles: int):
    import torch
    from rltiles.baselines import OraclePolicy, RandomPolicy, RidgeGainRanker, feature_rank_policy, uncertainty_policy
    from rltiles.dqn import DQNPolicy, OneStepNet, OneStepPolicy, TileQNet

    ridge = RidgeGainRanker()
    ridge.w = np.load(models / "ridge.npz")["w"]
    pol = {
        "random": [RandomPolicy(seed=s) for s in range(N_SEEDS)],
        "ndbi_rank": [feature_rank_policy("ndbi_mean")],
        "ndvi_low_rank": [feature_rank_policy("ndvi_mean", descending=False)],
        "uncertainty": [uncertainty_policy()],
        "ridge_ranker": [ridge.policy()],
        "onestep_reinforce": [],
        "dqn": [],
        "oracle": [OraclePolicy()],
    }
    for s in range(N_SEEDS):
        ck = torch.load(models / f"dqn_seed{s}.pt", map_location="cpu", weights_only=False)
        net = TileQNet(ck["n"], ck["d"], ck["hidden"])
        net.load_state_dict(ck["state"])
        pol["dqn"].append(DQNPolicy(net))
        ck = torch.load(models / f"onestep_seed{s}.pt", map_location="cpu", weights_only=False)
        net = OneStepNet(ck["d"], ck["hidden"])
        net.load_state_dict(ck["state"])
        pol["onestep_reinforce"].append(OneStepPolicy(net))
    return pol


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("DATA_DIR", "/data"))
    ap.add_argument("--out", default=os.environ.get("OUT_DIR", "/out"))
    ap.add_argument("--models", default=str(APP / "models"))
    ap.add_argument("--assets", default=str(APP / "assets"))
    a = ap.parse_args()
    out, models = Path(a.out), Path(a.models)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    log("== RL tile selection for Sentinel-2 built-up mapping: evaluation on held-out test blocks ==")
    log(f"python {platform.python_version()}  numpy {np.__version__}  torch {torch.__version__}  "
        f"threads {torch.get_num_threads()}  seed {SEED}")

    from rltiles.evaluate import evaluate_policies, format_table, reference_rows, summarise
    from rltiles.scene import apply_scaler, split_into_windows
    from rltiles.seg_infer import coarse_probability, fine_probability, load_unet
    from rltiles.splits import TEST
    from rltiles.system import build_scene, selection_to_global

    path, desc = choose_input(Path(a.data), Path(a.assets))
    log(f"input: {desc}")
    if not path.is_file():
        raise FileNotFoundError(f"study area file not found: {path}")
    z = np.load(path)
    bands, wc, aoi, splits = z["bands"], z["wc"], z["aoi"] == 1, z["tile_splits"]
    label = np.isin(wc, (50,))  # ESA WorldCover 2021 class 50 = built-up
    tile_px = int(z["tile_px"])
    log(f"scene {bands.shape[1]}x{bands.shape[2]} px at 10 m; tiles {splits.shape[0]}x{splits.shape[1]} of {tile_px} px")

    t = time.time()
    coarse_model, coarse_ck = load_unet(models / "coarse_unet.pt")
    fine_model, fine_ck = load_unet(models / "fine_unet.pt")
    coarse_prob = coarse_probability(bands, coarse_model, coarse_ck)
    t_coarse = time.time() - t
    log(f"coarse U-Net over the whole scene: {t_coarse:.1f}s")

    probe = build_scene("probe", bands, aoi, label, coarse_prob, coarse_prob, splits, TEST)
    rows, cols = np.nonzero(probe.valid.reshape(probe.grid))
    r0, r1 = int(rows.min()) * tile_px, (int(rows.max()) + 1) * tile_px
    c0, c1 = int(cols.min()) * tile_px, (int(cols.max()) + 1) * tile_px
    t = time.time()
    fine_prob = fine_probability(bands, fine_model, fine_ck, region=(r0, r1, c0, c1))
    t_fine = time.time() - t
    n_box = (r1 - r0) // tile_px * ((c1 - c0) // tile_px)
    sec_per_tile = t_fine / n_box
    log(f"fine U-Net over the {n_box}-tile test bounding box: {t_fine:.1f}s  ({sec_per_tile * 1000:.0f} ms per tile)")

    test = build_scene("test", bands, aoi, label, coarse_prob, fine_prob, splits, TEST)
    sc = np.load(models / "scaler.npz")
    cfg = json.loads((models / "agent_config.json").read_text())
    if list(sc["names"]) != list(test.feature_names):
        raise RuntimeError("feature columns differ from the ones the agents were trained on")
    windows = [apply_scaler(w, sc["mean"], sc["std"]) for w in split_into_windows(test, WIN, min_valid=4)]
    grid = test.grid
    eval_tiles = selection_to_global(windows, [np.flatnonzero(w.valid).tolist() for w in windows], grid, WIN)
    n_eval = int(eval_tiles.sum())
    log(f"test set: {len(windows)} windows of {WIN}x{WIN} tiles, {n_eval} tiles ({n_eval * (tile_px * 10 / 1000) ** 2:.0f} km2); "
        f"built-up share of labels {100 * label[np.kron(eval_tiles.reshape(grid), np.ones((tile_px, tile_px), bool))].mean():.1f}%")

    policies = load_policies(models, len(test.feature_names), WIN * WIN)
    dq = cfg["dqn"]
    common = dict(grid=grid, eval_tiles=eval_tiles, coarse_mask=coarse_prob >= 0.5, fine_mask=fine_prob >= 0.5,
                  label=label, tile_px=tile_px)
    t = time.time()
    selections: dict = {}
    results = evaluate_policies(windows, policies, BUDGETS, lam=dq["lam"], beta=dq["beta"], alpha=dq["alpha"], win=WIN,
                                seed=SEED, selections=selections, **common)
    refs = reference_rows(**common)
    summ = summarise(results)
    log(f"evaluated {len(policies)} policies x {len(BUDGETS)} budgets in {time.time() - t:.1f}s\n")

    for metric in ("f1", "iou", "recall", "precision"):
        log(format_table(summ, refs, BUDGETS, metric))
        log("")
    log("tiles actually analysed with the fine model (mean over seeds, of "
        f"{n_eval} test tiles):")
    for name in POLICY_ORDER:
        log(f"  {name:18}" + "".join(f"{summ[name][b]['tiles_analysed'][0]:>9.1f}" for b in BUDGETS))

    verdict = write_outputs(out, summ, refs, results, selections, windows, test, common, dict(
        seed=SEED, budgets=list(BUDGETS), n_seeds=N_SEEDS, input=desc, t_coarse=t_coarse, t_fine=t_fine,
        sec_per_tile=sec_per_tile, n_eval=n_eval, n_windows=len(windows), lam=dq["lam"], beta=dq["beta"],
        origin=(float(z["origin_e"]), float(z["origin_n"]), float(z["pixel_m"])), tile_px=tile_px,
        versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__)))
    log("\n" + verdict)
    log(f"\nwrote results to {out} ({time.time() - t_start:.0f}s total)")
    return 0


def write_outputs(out: Path, summ, refs, results, selections, windows, test, common, meta) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    budgets, n_eval, spt = meta["budgets"], meta["n_eval"], meta["sec_per_tile"]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "budget", "seed", "precision", "recall", "f1", "iou", "tiles_analysed", "tiles_total"])
        for name in POLICY_ORDER:
            for b in budgets:
                for k, r in enumerate(results[name][b]):
                    w.writerow([name, b, k] + [f"{r[m]:.5f}" for m in ("precision", "recall", "f1", "iou")]
                               + [r["tiles_analysed"], r["tiles_total"]])
        for name, r in refs.items():
            w.writerow([name, "", 0] + [f"{r[m]:.5f}" for m in ("precision", "recall", "f1", "iou")]
                       + [r["tiles_analysed"], r["tiles_total"]])

    def jsonable(o):
        if isinstance(o, dict):
            return {str(k): jsonable(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [jsonable(v) for v in o]
        return float(o) if isinstance(o, (np.floating, np.integer)) else o
    (out / "metrics.json").write_text(json.dumps(jsonable(dict(meta=meta, reference=refs, summary=summ, per_seed=results)), indent=2))

    # budget curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name in POLICY_ORDER:
        x = [0.0] + [summ[name][b]["tiles_analysed"][0] / n_eval for b in budgets] + [1.0]
        for j, metric in enumerate(("f1", "iou")):
            y = [refs["coarse_only"][metric]] + [summ[name][b][metric][0] for b in budgets] + [refs["full_scan"][metric]]
            ax[j].plot(x, y, marker="o", ms=3, lw=2.4 if name == "dqn" else 1.2, label=name, zorder=3 if name == "dqn" else 2)
    for j, metric in enumerate(("f1", "iou")):
        ax[j].set(xlabel="share of test tiles analysed with the fine model", ylabel=f"merged-map {metric.upper()}",
                  title=f"{metric.upper()} vs fine-analysis budget")
        ax[j].grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "figures" / "budget_curves.png", dpi=110)
    plt.close(fig)

    # map: label / coarse / DQN merged at 25 %, with the chosen tiles outlined
    grid, tp = test.grid, meta["tile_px"]
    rr, cc = np.nonzero(common["eval_tiles"].reshape(grid))
    r0, r1, c0, c1 = rr.min() * tp, (rr.max() + 1) * tp, cc.min() * tp, (cc.max() + 1) * tp
    sel = selections[("dqn", 0.25, 0)].reshape(grid)
    pix = np.kron(sel, np.ones((tp, tp), bool))
    merged = np.where(pix, common["fine_mask"][: pix.shape[0], : pix.shape[1]], common["coarse_mask"][: pix.shape[0], : pix.shape[1]])
    lab = common["label"][: pix.shape[0], : pix.shape[1]]
    ev = np.kron(common["eval_tiles"].reshape(grid), np.ones((tp, tp), bool))

    def panel(a, img, title):
        cm = plt.get_cmap("gray_r").copy()
        cm.set_bad("#dcdcdc")  # outside the test tiles
        a.imshow(np.ma.masked_invalid(np.where(ev, img, np.nan))[r0:r1, c0:c1], cmap=cm, vmin=0, vmax=1, interpolation="nearest")
        a.set_title(title, fontsize=9)
        a.axis("off")
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
    panel(ax[0], lab, "WorldCover built-up (reference)")
    panel(ax[1], common["coarse_mask"][: pix.shape[0], : pix.shape[1]], "coarse U-Net only")
    panel(ax[2], merged, "merged: DQN picks 25 % of tiles")
    panel(ax[3], common["fine_mask"][: pix.shape[0], : pix.shape[1]], "fine U-Net everywhere (full scan)")
    for a in (ax[2],):
        for (i, j) in zip(*np.nonzero(sel & common["eval_tiles"].reshape(grid))):
            a.add_patch(plt.Rectangle((j * tp - c0, i * tp - r0), tp, tp, fill=False, ec="#d62728", lw=0.9))
    fig.tight_layout()
    fig.savefig(out / "figures" / "selection_map.png", dpi=110)
    plt.close(fig)

    # the tiles the DQN chose (UTM 36N centres), for a domain expert to inspect
    e0, n0, pm = meta["origin"]
    with open(out / "selected_tiles_dqn_25pct.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile_row", "tile_col", "centre_easting_m", "centre_northing_m", "crs"])
        for i, j in zip(*np.nonzero(sel & common["eval_tiles"].reshape(grid))):
            w.writerow([int(i), int(j), f"{e0 + (j + 0.5) * tp * pm:.0f}", f"{n0 - (i + 0.5) * tp * pm:.0f}", "EPSG:32636"])

    verdict = make_verdict(summ, refs, budgets)
    lines = ["# Evaluation on the held-out test blocks", "",
             f"Input: {meta['input']}. Seed {meta['seed']}. {meta['n_windows']} windows, {n_eval} test tiles. "
             f"Reference labels are ESA WorldCover 2021 built-up (a satellite-derived product, not hand-drawn).", "",
             f"Timing: coarse U-Net {meta['t_coarse']:.1f}s over the scene; fine U-Net {spt * 1000:.0f} ms per tile "
             f"(full scan of the test tiles: {spt * n_eval:.0f}s).", ""]
    for metric in ("f1", "iou", "recall", "precision"):
        lines += [f"## Merged-map {metric.upper()}", "", "```", format_table_for_md(summ, refs, budgets, metric), "```", ""]
    lines += ["## Verdict (computed from the numbers above)", "", verdict, ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return verdict


def format_table_for_md(summ, refs, budgets, metric):
    from rltiles.evaluate import format_table
    return format_table(summ, refs, budgets, metric)


def make_verdict(summ, refs, budgets) -> str:
    """Plain-language comparison written from the numbers, so it cannot say more than they support."""
    lines = ["Verdict (computed from the numbers above):"]
    gap = refs["full_scan"]["f1"] - refs["coarse_only"]["f1"]
    lines.append(f"  Fine U-Net everywhere improves F1 by {gap:+.4f} over coarse only "
                 f"({refs['coarse_only']['f1']:.4f} -> {refs['full_scan']['f1']:.4f}); that is the most any tile selection can recover.")
    non_rl = ["random", "ndbi_rank", "ndvi_low_rank", "uncertainty", "ridge_ranker", "onestep_reinforce"]
    for b in budgets:
        d_mu, d_sd = summ["dqn"][b]["f1"]
        best = max(non_rl, key=lambda n: summ[n][b]["f1"][0])
        bm = summ[best][b]["f1"][0]
        share = (d_mu - refs["coarse_only"]["f1"]) / gap if gap > 0 else float("nan")
        diff = d_mu - bm
        status = "above" if diff > d_sd else ("within the seed spread of" if abs(diff) <= d_sd else "below")
        lines.append(f"  budget {int(b * 100):2d}%: DQN F1 {d_mu:.4f} (+/-{d_sd:.4f} over seeds) recovers {100 * share:.0f}% of the "
                     f"coarse-to-fine gap; best non-RL baseline is {best} at {bm:.4f}, so DQN is {status} it ({diff:+.4f}).")
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        err = traceback.format_exc()
        print(err, file=sys.stderr, flush=True)
        try:
            p = Path(os.environ.get("OUT_DIR", "/out"))
            p.mkdir(parents=True, exist_ok=True)
            (p / "error.txt").write_text(err)
        except Exception:
            pass
        sys.exit(1)
