"""SceneTable: the cached per-tile table one RL episode runs on.

During training the environment never runs a CNN. It reads this table:
  features   cheap observations for every tile (what the agent may see up front)
  fine_frac  what inspecting a tile reveals (fraction of target pixels the fine model found)
  dtp, dfp, target_px  label-derived terms, used ONLY to compute rewards and metrics
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .gains import normalised_gain


@dataclass
class SceneTable:
    scene_id: str
    grid: tuple[int, int]
    features: np.ndarray  # (N, d) float32
    dtp: np.ndarray  # (N,)
    dfp: np.ndarray
    target_px: np.ndarray
    fine_frac: np.ndarray
    valid: np.ndarray  # (N,) bool
    feature_names: tuple = ()
    origin: tuple[int, int] = (0, 0)
    meta: dict = field(default_factory=dict)

    @property
    def n_tiles(self) -> int:
        return int(self.features.shape[0])

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())

    def save(self, path) -> None:
        np.savez_compressed(
            path, features=self.features, dtp=self.dtp, dfp=self.dfp, target_px=self.target_px,
            fine_frac=self.fine_frac, valid=self.valid,
            info=json.dumps({"scene_id": self.scene_id, "grid": list(self.grid), "origin": list(self.origin),
                             "feature_names": list(self.feature_names), "meta": self.meta}),
        )

    @staticmethod
    def load(path) -> "SceneTable":
        z = np.load(path, allow_pickle=False)
        info = json.loads(str(z["info"]))
        return SceneTable(
            scene_id=info["scene_id"], grid=tuple(info["grid"]), origin=tuple(info["origin"]),
            features=z["features"], dtp=z["dtp"], dfp=z["dfp"], target_px=z["target_px"],
            fine_frac=z["fine_frac"], valid=z["valid"].astype(bool),
            feature_names=tuple(info["feature_names"]), meta=info["meta"],
        )


def compute_gains(scene: SceneTable, alpha: float = 1.0, g_min_px: float = 8192.0) -> np.ndarray:
    """Normalised per-tile gain g_i for one scene; 0 for invalid tiles."""
    total = float(scene.target_px[scene.valid].sum())
    g = normalised_gain(scene.dtp, scene.dfp, total, alpha, g_min_px)
    g = np.asarray(g, dtype=np.float32).copy()
    g[~scene.valid] = 0.0
    return g


def split_into_windows(scene: SceneTable, win: int = 8, min_valid: int = 4, stride: int | None = None) -> list[SceneTable]:
    """Cut a scene's tile grid into fixed win x win windows (win*win tiles each).

    Border windows are padded with invalid tiles. Windows with fewer than `min_valid` valid
    tiles are dropped. Fixed size keeps the action space the same for every episode.
    `stride` (default win: non-overlapping) below win gives overlapping windows, which is how the
    agent gets more training episodes from a small area; evaluation always uses stride = win.
    """
    stride = stride or win
    rows, cols = scene.grid
    pad_r, pad_c = (-rows) % win, (-cols) % win

    def as_grid(a):
        a = np.asarray(a).reshape(rows, cols, *np.asarray(a).shape[1:])
        return np.pad(a, ((0, pad_r), (0, pad_c)) + ((0, 0),) * (a.ndim - 2))

    g = {k: as_grid(getattr(scene, k)) for k in ("features", "dtp", "dfp", "target_px", "fine_frac", "valid")}
    out = []
    for r0 in range(0, rows + pad_r - win + 1, stride):
        for c0 in range(0, cols + pad_c - win + 1, stride):
            sub = {k: v[r0:r0 + win, c0:c0 + win].reshape(win * win, *v.shape[2:]) for k, v in g.items()}
            if int(sub["valid"].sum()) < min_valid:
                continue
            out.append(SceneTable(
                scene_id=f"{scene.scene_id}@{r0},{c0}", grid=(win, win), origin=(scene.origin[0] + r0, scene.origin[1] + c0),
                feature_names=scene.feature_names, meta=dict(scene.meta), **{**sub, "valid": sub["valid"].astype(bool)},
            ))
    return out


def fit_scaler(scenes: list[SceneTable]):
    """Mean/std of features over valid tiles of the given (training!) scenes."""
    x = np.concatenate([s.features[s.valid] for s in scenes], axis=0)
    return x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)


def apply_scaler(scene: SceneTable, mean: np.ndarray, std: np.ndarray) -> SceneTable:
    feats = ((scene.features - mean) / std).astype(np.float32)
    feats[~scene.valid] = 0.0
    return SceneTable(**{**scene.__dict__, "features": feats})
