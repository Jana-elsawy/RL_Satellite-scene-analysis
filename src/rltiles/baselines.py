"""Non-RL baselines. All run on the same environment and budget as the RL agent.

A policy is a callable (env, obs, action_mask) -> action. Baselines that are not oracles use
only the cheap features in env.scene.features (no labels). The oracle reads env.g and exists
only as an upper bound.
"""
from __future__ import annotations

import numpy as np

from .scene import SceneTable, compute_gains


def rollout(env, policy, *, scene_index=None, budget=None, budget_frac=None, seed=None) -> dict:
    opts = {k: v for k, v in (("scene_index", scene_index), ("budget", budget), ("budget_frac", budget_frac)) if v is not None}
    obs, info = env.reset(seed=seed, options=opts)
    total, done = 0.0, False
    while not done:
        action = policy(env, obs, info["action_mask"])
        obs, r, term, trunc, info = env.step(action)
        total += r
        done = term or trunc
    return {"return": total, "order": info["order"], "gain": info["episode_gain"],
            "oracle_gain": info["oracle_gain"], "stopped": info["stopped"], "scene_id": info["scene_id"]}


def _argmax_allowed(scores: np.ndarray, mask: np.ndarray) -> int:
    s = np.where(mask[:-1], scores, -np.inf)
    return int(np.argmax(s))


class RandomPolicy:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, env, obs, mask):
        return int(self.rng.choice(np.flatnonzero(mask[:-1])))


class ScorePolicy:
    """Pick the highest-scoring allowed tile each step. score_fn(scene) -> (N,) array."""

    def __init__(self, score_fn):
        self.score_fn = score_fn

    def __call__(self, env, obs, mask):
        return _argmax_allowed(self.score_fn(env.scene), mask)


def feature_rank_policy(name: str, descending: bool = True) -> ScorePolicy:
    """Rank tiles by one cheap feature, e.g. 'ndbi_mean' for built-up."""
    def score(scene: SceneTable):
        col = scene.features[:, scene.feature_names.index(name)]
        return col if descending else -col
    return ScorePolicy(score)


def uncertainty_policy() -> ScorePolicy:
    """Rank tiles where the coarse model is least confident first."""
    return feature_rank_policy("coarse_conf_mean", descending=False)


class OraclePolicy:
    """Upper bound: picks the tile with the largest true gain, stops when none beats lam."""

    def __call__(self, env, obs, mask):
        g = np.where(mask[:-1], env.g, -np.inf)
        best = int(np.argmax(g))
        return best if g[best] > env.lam else env.n


class RidgeGainRanker:
    """Lightweight supervised baseline: ridge regression from cheap features to the true gain g_i.

    This is the key competitor for the RL agent: gains do not depend on inspection order, so a
    good gain predictor plus top-k selection is already a strong static policy.
    """

    def __init__(self, l2: float = 1.0):
        self.l2, self.w = l2, None

    def fit(self, scenes: list[SceneTable], alpha: float = 1.0, g_min_px: float = 8192.0):
        xs, ys = [], []
        for s in scenes:
            g = compute_gains(s, alpha, g_min_px)
            xs.append(s.features[s.valid])
            ys.append(g[s.valid])
        x, y = np.concatenate(xs), np.concatenate(ys)
        x1 = np.hstack([x, np.ones((len(x), 1), dtype=x.dtype)])
        reg = self.l2 * np.eye(x1.shape[1])
        reg[-1, -1] = 0.0  # do not shrink the bias
        self.w = np.linalg.solve(x1.T @ x1 + reg, x1.T @ y)
        return self

    def scores(self, scene: SceneTable) -> np.ndarray:
        x1 = np.hstack([scene.features, np.ones((scene.n_tiles, 1), dtype=scene.features.dtype)])
        return x1 @ self.w

    def policy(self) -> ScorePolicy:
        return ScorePolicy(self.scores)


def evaluate(env, policy, n_episodes: int, budget_frac: float, seed: int = 0) -> dict:
    """Run a policy over scenes in order, at one budget. Returns mean return and gain recovered."""
    rets, rec = [], []
    for k in range(n_episodes):
        out = rollout(env, policy, scene_index=k % len(env.scenes), budget_frac=budget_frac, seed=seed if k == 0 else None)
        rets.append(out["return"])
        rec.append(out["gain"] / out["oracle_gain"] if out["oracle_gain"] > 0 else np.nan)
    return {"mean_return": float(np.mean(rets)), "mean_gain_recovered": float(np.nanmean(rec)) if not np.all(np.isnan(rec)) else float("nan")}
