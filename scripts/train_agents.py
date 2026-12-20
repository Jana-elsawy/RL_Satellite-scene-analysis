#!/usr/bin/env python
"""Train the RL agent (Double DQN) and the learned baselines on the VAL-block tables.

Writes to models/: dqn_seed<k>.pt, onestep_seed<k>.pt, ridge.npz, scaler.npz, agent_config.json,
training_curves.json, and docs/figures/training_curves.png. TEST is never read here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rltiles.baselines import RidgeGainRanker  # noqa: E402
from rltiles.dqn import DQNConfig, config_dict, train_dqn, train_onestep  # noqa: E402
from rltiles.scene import SceneTable, apply_scaler, fit_scaler, split_into_windows  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed-list", default=None, help="comma list, e.g. \"4\": train only these seeds (resume)")
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--onestep-iters", type=int, default=1500)
    p.add_argument("--lam", type=float, default=0.002, help="cost of one fine analysis, in units of normalised gain")
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--stride", type=int, default=2, help="window stride in tiles for the training episodes")
    p.add_argument("--min-valid", type=int, default=16)
    p.add_argument("--updates-per-step", type=float, default=0.25)
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    torch.set_num_threads(4)

    val = SceneTable.load(ROOT / "data" / "scenes" / "val.npz")
    mean, std = fit_scaler([val])
    wins = [apply_scaler(w, mean, std) for w in split_into_windows(val, 8, a.min_valid, a.stride)]
    print(f"RL training set: {len(wins)} windows of 8x8 tiles from the VAL blocks "
          f"({sum(w.n_valid for w in wins)} tile slots, {val.n_valid} distinct tiles), {len(val.feature_names)} features")

    cfg = DQNConfig(episodes=a.episodes, lam=a.lam, beta=a.beta, updates_per_step=a.updates_per_step, batch=a.batch)
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    curves = {"dqn": [], "onestep": []}
    seed_list = [int(x) for x in a.seed_list.split(",")] if a.seed_list else list(range(a.seeds))
    for seed in seed_list:
        t0 = time.time()
        print(f"[seed {seed}] Double DQN, {cfg.episodes} episodes")
        net, hist = train_dqn(wins, cfg, seed=seed)
        torch.save(dict(state=net.state_dict(), n=net.n, d=net.d, hidden=net.h, seed=seed, cfg=config_dict(cfg)),
                   out / f"dqn_seed{seed}.pt")
        curves["dqn"].append(hist)
        print(f"[seed {seed}] one-step REINFORCE baseline, {a.onestep_iters} iterations  ({time.time() - t0:.0f}s so far)")
        ons, hist2 = train_onestep(wins, cfg, seed=seed, iters=a.onestep_iters)
        torch.save(dict(state=ons.state_dict(), d=wins[0].features.shape[1], hidden=cfg.hidden, seed=seed),
                   out / f"onestep_seed{seed}.pt")
        curves["onestep"].append(hist2)
        print(f"[seed {seed}] done in {time.time() - t0:.0f}s")

    ridge = RidgeGainRanker(l2=1.0).fit(wins)
    np.savez(out / "ridge.npz", w=ridge.w)
    np.savez(out / "scaler.npz", mean=mean, std=std, names=np.array(val.feature_names))
    (out / "agent_config.json").write_text(json.dumps(dict(
        dqn=config_dict(cfg), onestep_iters=a.onestep_iters, seeds=a.seeds, seed_list=seed_list, stride=a.stride,
        train_windows=len(wins), train_tiles=val.n_valid, feature_names=list(val.feature_names)), indent=2))
    (out / ("training_curves.json" if not a.seed_list else f"training_curves_seeds{a.seed_list}.json")).write_text(json.dumps(curves, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for h in curves["dqn"]:
        ax[0].plot([r["episode"] for r in h], [r["gain_recovered"] for r in h], alpha=0.8)
        ax[1].plot([r["episode"] for r in h], [r["mean_return"] for r in h], alpha=0.8)
    ax[0].set(xlabel="training episode", ylabel="gain recovered / oracle", title="DQN training (exploring, one line per seed)")
    ax[1].set(xlabel="training episode", ylabel="mean episode return", title="DQN return")
    fig.tight_layout()
    (ROOT / "docs" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "docs" / "figures" / "training_curves.png", dpi=110)
    print("saved models/ and docs/figures/training_curves.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
