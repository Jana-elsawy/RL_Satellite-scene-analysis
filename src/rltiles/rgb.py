"""The photo pipeline: ordinary RGB pictures, four land categories.

A coarse U-Net looks at the whole picture at quarter resolution, an agent picks squares for the fine U-Net,
and the two results are merged. The same code builds the agent's training tables and serves the web page.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .gains import tile_gain_terms
from .scene import SceneTable
from .tiling import block_mean

# class ids predicted by the U-Nets; 0 is "everything else"
CATEGORIES = {1: "urban", 2: "vegetation", 3: "water", 4: "bare"}
N_CLASSES = 5
WORLDCOVER = {1: (50,), 2: (10, 20, 30, 40, 90, 95), 3: (80,), 4: (60,)}
TILE = 64
K = 4
FEATURE_NAMES = ("row", "col", "r_mean", "r_std", "g_mean", "g_std", "b_mean", "b_std",
                 "green_mean", "green_std", "coarse_prob_mean", "coarse_conf_mean")


def to_rgb8(bands: np.ndarray) -> np.ndarray:
    """Sentinel-2 bands (B02, B03, B04, ...) -> (3, H, W) uint8 picture, the way a map viewer would show it."""
    refl = bands[[2, 1, 0]].astype(np.float32) / 10000.0
    return (np.clip(refl / 0.35, 0, 1) ** 0.8 * 255).astype(np.uint8)


def normalise(x: np.ndarray) -> np.ndarray:
    """0..255 picture -> network input."""
    return ((x.astype(np.float32) / 255.0) - 0.45) / 0.25


def shrink(x: np.ndarray, k: int = K) -> np.ndarray:
    """(C, H, W) -> (C, H // k, W // k) block means."""
    return np.stack([block_mean(c.astype(np.float32), k) for c in x]).astype(np.float32)


@torch.no_grad()
def predict(model, x: np.ndarray, win: int, pad: int) -> np.ndarray:
    """Class probabilities (N_CLASSES, H, W) for x (3, H, W), in overlapping windows."""
    model.eval()
    _, h, w = x.shape
    m = model.multiple
    out = np.zeros((N_CLASSES, h, w), np.float32)
    pad = min(pad, h - 1, w - 1)
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    for r in range(0, h, win):
        for c in range(0, w, win):
            r1, c1 = min(r + win, h), min(c + win, w)
            t = xp[:, r:r1 + 2 * pad, c:c1 + 2 * pad]
            ph, pw = (-t.shape[1]) % m, (-t.shape[2]) % m
            if ph or pw:
                t = np.pad(t, ((0, 0), (0, ph), (0, pw)), mode="edge")
            p = torch.softmax(model(torch.from_numpy(np.ascontiguousarray(t))[None]), dim=1)[0].numpy()
            out[:, r:r1, c:c1] = p[:, pad:pad + (r1 - r), pad:pad + (c1 - c)]
    return out


def probabilities(rgb: np.ndarray, coarse, fine) -> tuple[np.ndarray, np.ndarray]:
    """rgb (3, H, W) uint8, H and W multiples of TILE -> (coarse probs, fine probs), both at full size."""
    low = predict(coarse, normalise(shrink(rgb)), 256, 16)
    up = F.interpolate(torch.from_numpy(low)[None], scale_factor=K, mode="bilinear", align_corners=False)[0].numpy()
    return up, predict(fine, normalise(rgb), 512, 32)


def tile_table(scene_id: str, rgb: np.ndarray, coarse_p: np.ndarray, fine_p: np.ndarray, chosen,
               label: np.ndarray | None = None, tile_valid: np.ndarray | None = None) -> SceneTable:
    """Per-square table for the agent. `chosen` are the class ids the person cares about.

    label: class-id map (training only). Without it every label-derived term is zero.
    """
    chosen = list(chosen)
    h, w = rgb.shape[1:]
    nty, ntx = h // TILE, w // TILE
    low = shrink(rgb) / 255.0
    t = TILE // K

    def stats(a):  # a (H/K, W/K) -> per-tile mean, std
        v = a.reshape(nty, t, ntx, t)
        return v.mean(axis=(1, 3)).ravel(), v.std(axis=(1, 3)).ravel()

    rr, cc = np.meshgrid(np.arange(nty), np.arange(ntx), indexing="ij")
    cols = [rr.ravel() / max(nty - 1, 1), cc.ravel() / max(ntx - 1, 1)]
    for c in range(3):
        cols += list(stats(low[c]))
    cols += list(stats(2 * low[1] - low[0] - low[2]))  # how green
    p = shrink(coarse_p[chosen].sum(axis=0, keepdims=True))[0]
    cols += [stats(p)[0], stats(np.abs(2 * p - 1))[0]]
    feats = np.stack(cols, axis=1).astype(np.float32)

    valid = np.ones(nty * ntx, bool) if tile_valid is None else tile_valid.ravel().copy()
    feats[~valid] = 0.0
    coarse_mask = np.isin(coarse_p.argmax(axis=0), chosen)
    fine_mask = np.isin(fine_p.argmax(axis=0), chosen)
    truth = np.zeros((h, w), bool) if label is None else np.isin(label, chosen)
    terms = tile_gain_terms(coarse_mask, fine_mask, truth, TILE)
    if label is None:
        for key in ("dtp", "dfp", "target_px"):
            terms[key] = np.zeros_like(terms[key])
    return SceneTable(scene_id=scene_id, grid=(nty, ntx), features=feats, valid=valid,
                      feature_names=FEATURE_NAMES, **terms)


def merge(coarse_p: np.ndarray, fine_p: np.ndarray, selected: np.ndarray, grid) -> np.ndarray:
    """Class-id map: the fine result inside the picked squares, the coarse result elsewhere."""
    pix = np.kron(selected.reshape(grid), np.ones((TILE, TILE), dtype=bool)).astype(bool)
    return np.where(pix, fine_p.argmax(axis=0), coarse_p.argmax(axis=0)).astype(np.uint8)
