"""Gymnasium environment: pick tiles for fine analysis under a budget.

One episode = one scene window (fixed N tiles). The agent sees cheap features for every tile,
which tiles it has inspected, and what inspecting revealed (fine_frac). It never sees labels.

Action: Discrete(N + 1). 0..N-1 choose a tile, N stops. Inspected and invalid tiles are masked
(`action_masks()`); choosing a masked action raises ValueError.

Reward for inspecting tile i:   g_i - lam
Terminal penalty (stop or budget used):  -beta * sum over uninspected "right" tiles of (g_i - lam),
where a right tile has g_i > lam. gamma = 1.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import SceneTable, compute_gains


class TileSelectionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        scenes: list[SceneTable],
        budget_fracs=(0.1, 0.25, 0.5),
        lam: float = 0.002,
        alpha: float = 1.0,
        beta: float = 0.5,
        g_min_px: float = 8192.0,
        seed: int | None = None,
    ):
        super().__init__()
        if not scenes:
            raise ValueError("need at least one scene")
        n, d = scenes[0].n_tiles, scenes[0].features.shape[1]
        for s in scenes:
            if s.n_tiles != n or s.features.shape[1] != d:
                raise ValueError("all scenes must have the same number of tiles and features")
        self.scenes = list(scenes)
        self.n, self.d = n, d
        self.budget_fracs = tuple(budget_fracs)
        self.lam, self.alpha, self.beta, self.g_min_px = lam, alpha, beta, g_min_px
        self._gains = [compute_gains(s, alpha, g_min_px) for s in self.scenes]
        self.action_space = spaces.Discrete(n + 1)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n * d + 2 * n + 2,), dtype=np.float32)
        self._seed0 = seed
        self._seeded = False
        self.scene: SceneTable | None = None
        self.g: np.ndarray | None = None  # evaluation-only; never part of the observation
        self.done = True

    # -- helpers ---------------------------------------------------------------------------
    def action_masks(self) -> np.ndarray:
        return np.append(self.scene.valid & ~self.inspected, True)

    def _obs(self) -> np.ndarray:
        s = self.scene
        revealed = np.where(self.inspected, s.fine_frac, 0.0)
        return np.concatenate([
            s.features.ravel(), self.inspected.astype(np.float32), revealed.astype(np.float32),
            np.array([self.budget_left / self.budget0, self.budget0 / max(s.n_valid, 1)], dtype=np.float32),
        ]).astype(np.float32)

    def _missed_penalty(self) -> float:
        right = self.scene.valid & ~self.inspected & (self.g > self.lam)
        return -self.beta * float((self.g - self.lam)[right].sum())

    def _info(self, terminated: bool) -> dict:
        info = {"action_mask": self.action_masks(), "n_inspected": len(self.order), "scene_id": self.scene.scene_id}
        if terminated:  # label-derived, for evaluation only
            top = np.sort(self.g[self.scene.valid])[::-1][: self.budget0]
            info.update(order=list(self.order), stopped=self.stopped,
                        episode_gain=float(self.g[self.order].sum()) if self.order else 0.0,
                        oracle_gain=float(top[top > self.lam].sum()))
        return info

    # -- gym API ---------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        if seed is None and not self._seeded:
            seed = self._seed0
        super().reset(seed=seed)
        self._seeded = True
        options = options or {}
        idx = options.get("scene_index")
        if idx is None:
            idx = int(self.np_random.integers(len(self.scenes)))
        self.scene, self.g = self.scenes[idx], self._gains[idx]
        nv = self.scene.n_valid
        if options.get("budget") is not None:
            budget = int(options["budget"])
        else:
            frac = options.get("budget_frac")
            if frac is None:
                frac = self.budget_fracs[int(self.np_random.integers(len(self.budget_fracs)))]
            budget = int(round(frac * nv))
        self.budget0 = int(np.clip(budget, 1, max(nv, 1)))
        self.budget_left = self.budget0
        self.inspected = np.zeros(self.n, dtype=bool)
        self.order: list[int] = []
        self.stopped = False
        self.done = False
        return self._obs(), self._info(False)

    def step(self, action):
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        action = int(action)
        if not (0 <= action <= self.n) or not self.action_masks()[action]:
            raise ValueError(f"action {action} is masked or out of range")
        if action == self.n:
            reward, terminated, self.stopped = self._missed_penalty(), True, True
        else:
            reward = float(self.g[action] - self.lam)
            self.inspected[action] = True
            self.order.append(action)
            self.budget_left -= 1
            terminated = self.budget_left == 0
            if terminated:
                reward += self._missed_penalty()
        self.done = terminated
        return self._obs(), reward, terminated, False, self._info(terminated)
