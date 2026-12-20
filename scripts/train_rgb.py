#!/usr/bin/env python
"""Train the photo pipeline (RGB only, four categories) from assets/study_area.npz.

  python scripts/train_rgb.py                  # everything: two U-Nets, the agent, the report
  python scripts/train_rgb.py --stage agent    # one stage: coarse, fine, agent, report

U-Nets learn from TRAIN blocks and from the area outside the polygon (kept away from val/test). The agent
learns from VAL blocks. TEST blocks are only used for the report.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rltiles.rgb import (CATEGORIES, K, N_CLASSES, TILE, WORLDCOVER, merge, normalise, probabilities,  # noqa: E402
                         shrink, tile_table, to_rgb8)
from rltiles.seg_data import sample_origins  # noqa: E402
from rltiles.splits import OUTSIDE, TEST, TRAIN, VAL  # noqa: E402
from rltiles.unet import UNet  # noqa: E402

OUT = ROOT / "models" / "rgb"
CACHE = ROOT / "data" / "rgb"
SETS = [(1,), (2,), (3,), (4,), (1, 3), (2, 3)]  # what the agent is trained to care about


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def load():
    with np.load(ROOT / "assets" / "study_area.npz") as z:
        bands, wc, splits = z["bands"], z["wc"], z["tile_splits"]
    rgb = to_rgb8(bands)
    label = np.zeros(wc.shape, np.uint8)
    for k, codes in WORLDCOVER.items():
        label[np.isin(wc, codes)] = k
    valid = (bands[0] > 0) & (wc > 0)
    held = np.isin(splits, (VAL, TEST))
    near = held.copy()  # squares within 2 of a held-out square
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            shifted = np.zeros_like(held)
            r0, r1 = max(dr, 0), held.shape[0] + min(dr, 0)
            c0, c1 = max(dc, 0), held.shape[1] + min(dc, 0)
            shifted[r0:r1, c0:c1] = held[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
            near |= shifted
    train_tiles = (splits == TRAIN) | ((splits == OUTSIDE) & ~near)
    up = lambda m: np.kron(m, np.ones((TILE, TILE), bool)).astype(bool)  # noqa: E731
    return dict(rgb=rgb, label=label, valid=valid, splits=splits,
                train=up(train_tiles) & valid, val=up(splits == VAL) & valid, test=up(splits == TEST) & valid)


# ----------------------------------------------------------------------------------------- U-Nets
def jitter(x: torch.Tensor, rng) -> torch.Tensor:
    """Random colour changes on a batch of 0..1 pictures, so other cameras and maps still work."""
    n = x.shape[0]
    t = lambda lo, hi, c=1: torch.from_numpy(rng.uniform(lo, hi, (n, c, 1, 1)).astype(np.float32))  # noqa: E731
    x = x.clamp(1e-4, 1) ** t(0.7, 1.4)
    x = x * t(0.82, 1.18, 3)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * t(0.75, 1.3) + mean + t(-0.08, 0.08)
    gray = x.mean(dim=1, keepdim=True)
    x = gray + (x - gray) * t(0.6, 1.4)
    return x.clamp(0, 1)


def batch(x, y, w, origins_fn, size, n, rng):
    """x (3,H,W) 0..255, y (C,H,W) class fractions, w (H,W): random zoom, rotation, flip and colour."""
    xs, ys, ws = [], [], []
    h, wd = w.shape
    for r, c in origins_fn(n):
        s = int(round(size * rng.uniform(0.7, 1.5)))
        r = int(np.clip(r + (size - s) // 2, 0, h - s))
        c = int(np.clip(c + (size - s) // 2, 0, wd - s))
        px = torch.from_numpy(x[:, r:r + s, c:c + s].astype(np.float32))[None] / 255.0
        py = torch.from_numpy(y[:, r:r + s, c:c + s].astype(np.float32))[None]
        pw = torch.from_numpy(w[r:r + s, c:c + s].astype(np.float32))[None, None]
        px = F.interpolate(px, (size, size), mode="bilinear", align_corners=False)[0]
        py = F.interpolate(py, (size, size), mode="nearest")[0]
        pw = F.interpolate(pw, (size, size), mode="nearest")[0, 0]
        k, flip = int(rng.integers(0, 4)), bool(rng.integers(0, 2))
        px, py, pw = (torch.rot90(a, k, (-2, -1)) for a in (px, py, pw))
        if flip:
            px, py, pw = (a.flip(-1) for a in (px, py, pw))
        xs.append(px), ys.append(py), ws.append(pw)
    xb = jitter(torch.stack(xs), rng)
    return (xb - 0.45) / 0.25, torch.stack(ys), torch.stack(ws)


def train_unet(d, level: str, steps: int):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    onehot = np.stack([(d["label"] == k) for k in range(N_CLASSES)]).astype(np.float32)
    if level == "coarse":
        x = shrink(d["rgb"])
        y = shrink(onehot)
        allowed = shrink(d["train"][None].astype(np.float32))[0] >= 0.999
        size, base = 48, 16
    else:
        x, y, allowed, size, base = d["rgb"], onehot.astype(np.uint8), d["train"], 96, 8
    del onehot
    w = allowed.astype(np.float32)
    freq = np.array([float(y[k][allowed].mean()) for k in range(N_CLASSES)])
    cw = np.clip(1 / np.sqrt(freq + 1e-4), 0.5, 4.0)
    cw = torch.from_numpy((cw / cw.mean()).astype(np.float32))
    log(f"{level}: class shares {np.round(freq, 3).tolist()}  weights {np.round(cw.numpy(), 2).tolist()}")
    everywhere = sample_origins(allowed, size, 4000, rng, min_frac=0.6)
    wet = y[3].astype(bool) & allowed
    wet_o = sample_origins(wet, size, 1000, rng, min_frac=0.03)

    def origins(n):
        a = everywhere[rng.integers(0, len(everywhere), n - n // 4)]
        b = wet_o[rng.integers(0, len(wet_o), n // 4)]
        return np.concatenate([a, b])

    model = UNet(3, N_CLASSES, base, 3)
    opt = torch.optim.Adam(model.parameters(), lr=4e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        xb, yb, wb = batch(x, y, w, origins, size, 8, rng)
        logp = F.log_softmax(model(xb), dim=1)
        ce = -(yb * logp * cw[None, :, None, None]).sum(1)
        loss = (ce * wb).sum() / wb.sum().clamp(min=1)
        p, m = logp.exp() * wb[:, None], yb * wb[:, None]
        dice = 1 - (2 * (p * m).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + m.sum((0, 2, 3)) + 1)
        loss = loss + dice[1:].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0:
            log(f"  {level} step {step}/{steps}  loss {loss.item():.3f}  ({time.time() - t0:.0f}s)")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), base=base, depth=3, level=level, steps=steps), OUT / f"{level}.pt")
    log(f"saved models/rgb/{level}.pt")


def load_model(level):
    ck = torch.load(OUT / f"{level}.pt", map_location="cpu", weights_only=True)
    m = UNet(3, N_CLASSES, ck["base"], ck["depth"])
    m.load_state_dict(ck["state"])
    return m.eval()


def scene_probs(d):
    """Run both U-Nets on the whole area once and cache the result."""
    path = CACHE / "probs.npz"
    newest = max((OUT / f"{n}.pt").stat().st_mtime for n in ("coarse", "fine"))
    if path.is_file() and path.stat().st_mtime > newest:
        z = np.load(path)
        return z["coarse"].astype(np.float32) / 255, z["fine"].astype(np.float32) / 255
    log("running both U-Nets over the whole area ...")
    coarse_p, fine_p = probabilities(d["rgb"], load_model("coarse"), load_model("fine"))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, coarse=(coarse_p * 255).astype(np.uint8), fine=(fine_p * 255).astype(np.uint8))
    return coarse_p, fine_p


# ----------------------------------------------------------------------------------------- agent
def split_scenes(d, coarse_p, fine_p, code, name, sets):
    tiles = d["splits"] == code
    return [tile_table(f"{name}-{''.join(map(str, s))}", d["rgb"], coarse_p, fine_p, s, d["label"], tiles) for s in sets]


def train_agent(d, episodes: int, seeds: int):
    from rltiles.dqn import DQNConfig, config_dict, train_dqn
    from rltiles.scene import apply_scaler, fit_scaler, split_into_windows

    coarse_p, fine_p = scene_probs(d)
    val = split_scenes(d, coarse_p, fine_p, VAL, "val", SETS)
    mean, std = fit_scaler(val)
    wins = [apply_scaler(w, mean, std) for s in val for w in split_into_windows(s, 8, 16, 2)]
    log(f"agent: {len(wins)} training windows")
    cfg = DQNConfig(episodes=episodes, updates_per_step=0.25, batch=64)
    np.savez(OUT / "scaler.npz", mean=mean, std=std)
    for seed in range(seeds):
        net, _ = train_dqn(wins, cfg, seed=seed, log_every=250, log=log)
        torch.save(dict(state=net.state_dict(), n=net.n, d=net.d, hidden=net.h, seed=seed), OUT / f"agent_seed{seed}.pt")
        log(f"saved models/rgb/agent_seed{seed}.pt")
    (OUT / "agent_config.json").write_text(json.dumps(config_dict(cfg), indent=2))


# ----------------------------------------------------------------------------------------- report
def report(d):
    """How good the models are on ground they did not learn from, and how the agent compares."""
    from rltiles.baselines import RandomPolicy, uncertainty_policy
    from rltiles.dqn import DQNPolicy, TileQNet
    from rltiles.evaluate import evaluate_policies, reference_rows, summarise
    from rltiles.scene import apply_scaler, split_into_windows
    from rltiles.system import selection_to_global

    coarse_p, fine_p = scene_probs(d)
    held = d["val"] | d["test"]  # neither was used to train the U-Nets
    out = {"iou": {}, "agent": {}}
    for k, name in CATEGORIES.items():
        truth = d["label"][held] == k
        row = {"reference_pixels": int(truth.sum())}
        for level, p in (("coarse", coarse_p), ("fine", fine_p)):
            pred = p.argmax(axis=0)[held] == k
            tp = float((pred & truth).sum())
            row[level] = round(tp / max(float((pred | truth).sum()), 1.0), 3)
            row[level + "_precision"] = round(tp / max(float(pred.sum()), 1.0), 3)
            row[level + "_recall"] = round(tp / max(float(truth.sum()), 1.0), 3)
        out["iou"][name] = row
        log(f"{name:11} IoU coarse {row['coarse']:.3f}  fine {row['fine']:.3f}  ({row['reference_pixels']:,} reference px)")

    ck = [torch.load(p, map_location="cpu", weights_only=True) for p in sorted(OUT.glob("agent_seed*.pt"))]
    nets = []
    for c in ck:
        net = TileQNet(c["n"], c["d"], c["hidden"])
        net.load_state_dict(c["state"])
        nets.append(DQNPolicy(net))
    sc = np.load(OUT / "scaler.npz")
    policies = {"dqn": nets, "uncertainty": [uncertainty_policy()], "random": [RandomPolicy(seed=s) for s in range(5)]}
    for k, name in CATEGORIES.items():
        scene = split_scenes(d, coarse_p, fine_p, TEST, "test", [(k,)])[0]
        wins = [apply_scaler(w, sc["mean"], sc["std"]) for w in split_into_windows(scene, 8, 4)]
        ev = selection_to_global(wins, [np.flatnonzero(w.valid).tolist() for w in wins], scene.grid, 8)
        common = dict(grid=scene.grid, eval_tiles=ev, coarse_mask=coarse_p.argmax(axis=0) == k,
                      fine_mask=fine_p.argmax(axis=0) == k, label=d["label"] == k, tile_px=TILE)
        res = summarise(evaluate_policies(wins, policies, (0.25,), lam=0.002, beta=0.5, alpha=1.0, **common))
        refs = reference_rows(**common)
        out["agent"][name] = {p: round(res[p][0.25]["f1"][0], 4) for p in policies}
        out["agent"][name].update(coarse_only=round(refs["coarse_only"]["f1"], 4), full=round(refs["full_scan"]["f1"], 4))
        log(f"{name:11} F1 at 25% of squares: {out['agent'][name]}")
    (OUT / "report.json").write_text(json.dumps(out, indent=2))
    log("saved models/rgb/report.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "coarse", "fine", "agent", "report"], default="all")
    ap.add_argument("--coarse-steps", type=int, default=1000)
    ap.add_argument("--fine-steps", type=int, default=1200)
    ap.add_argument("--episodes", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(4)
    d = load()
    log("train / val / test pixels:", int(d["train"].sum()), int(d["val"].sum()), int(d["test"].sum()))
    if a.stage in ("all", "coarse"):
        train_unet(d, "coarse", a.coarse_steps)
    if a.stage in ("all", "fine"):
        train_unet(d, "fine", a.fine_steps)
    if a.stage in ("all", "agent"):
        train_agent(d, a.episodes, a.seeds)
    if a.stage in ("all", "report"):
        report(d)
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
