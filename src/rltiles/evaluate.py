"""Run policies on held-out windows at equal budgets and score the merged maps.

Every policy sees the same cached tables, the same windows and the same budgets. Budgets are a share of
each window's valid tiles. A policy may stop early (the DQN has a stop action and the oracle stops when
nothing is worth its cost); `tiles_analysed` in the result is what was actually spent.
"""
from __future__ import annotations

import numpy as np

from .baselines import rollout
from .env import TileSelectionEnv
from .scene import SceneTable
from .system import score_selection, selection_to_global

METRICS = ("precision", "recall", "f1", "iou", "tiles_analysed")


def window_budget(scene: SceneTable, frac: float) -> int:
    return int(np.clip(round(frac * scene.n_valid), 1, max(scene.n_valid, 1)))


def evaluate_policies(windows: list[SceneTable], policies: dict[str, list], budgets, *, grid, eval_tiles,
                      coarse_mask, fine_mask, label, lam, beta, alpha, win=8, tile_px=64, seed=0,
                      selections: dict | None = None) -> dict:
    """policies: name -> list of policy instances (one per seed; one is enough for deterministic ones).

    Returns {name: {budget: [per-seed metric dicts]}} on the merged map over `eval_tiles`. If a dict is
    passed as `selections`, it is filled with {(name, budget, seed_index): bool mask of chosen tiles}.
    """
    env = TileSelectionEnv(windows, budget_fracs=tuple(budgets), lam=lam, alpha=alpha, beta=beta, seed=seed)
    out: dict = {}
    for name, plist in policies.items():
        out[name] = {}
        for b in budgets:
            runs = []
            for k, pol in enumerate(plist):
                picks, rets = [], []
                for i, w in enumerate(windows):
                    r = rollout(env, pol, scene_index=i, budget=window_budget(w, b))
                    picks.append(r["order"])
                    rets.append(r["return"])
                sel = selection_to_global(windows, picks, grid, win)
                if selections is not None:
                    selections[(name, b, k)] = sel
                m = score_selection(sel, eval_tiles, coarse_mask, fine_mask, label, grid, tile_px)
                m["mean_return"] = float(np.mean(rets))
                runs.append(m)
            out[name][b] = runs
    return out


def reference_rows(*, grid, eval_tiles, coarse_mask, fine_mask, label, tile_px=64) -> dict:
    """Coarse only (no fine tiles) and full scan (fine everywhere), the two ends of every budget curve."""
    none = np.zeros(eval_tiles.shape, dtype=bool)
    return {
        "coarse_only": score_selection(none, eval_tiles, coarse_mask, fine_mask, label, grid, tile_px),
        "full_scan": score_selection(eval_tiles.copy(), eval_tiles, coarse_mask, fine_mask, label, grid, tile_px),
    }


def summarise(results: dict) -> dict:
    """Mean and std over seeds for every policy and budget."""
    summ: dict = {}
    for name, per_b in results.items():
        summ[name] = {}
        for b, runs in per_b.items():
            summ[name][b] = {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs])))
                             for k in METRICS + ("mean_return",)}
            summ[name][b]["n_seeds"] = len(runs)
    return summ


def format_table(summ: dict, refs: dict, budgets, metric: str = "f1") -> str:
    lines = [f"{'policy':16}" + "".join(f"{int(b * 100):>9}% " for b in budgets) + "   (merged-map " + metric + ", mean ± std over seeds)"]
    lines.append(f"{'coarse only':16}" + f"{refs['coarse_only'][metric]:>10.3f}" + " " * 11 * (len(budgets) - 1))
    for name, per_b in summ.items():
        cells = []
        for b in budgets:
            mu, sd = per_b[b][metric]
            cells.append(f"{mu:>6.3f}±{sd:.3f}" if per_b[b]["n_seeds"] > 1 else f"{mu:>10.3f} ")
        lines.append(f"{name:16}" + " ".join(cells))
    lines.append(f"{'full scan':16}" + f"{refs['full_scan'][metric]:>10.3f}" + " " * 11 * (len(budgets) - 1))
    return "\n".join(lines)
