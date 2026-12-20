#!/usr/bin/env python
"""Train the coarse (40 m) or fine (10 m) built-up U-Net on the TRAIN blocks only.

Labels outside the train blocks (val, test and the buffer) never enter the loss, and normalisation
statistics come from train pixels only. Only VAL is evaluated here; TEST is left untouched.

  python scripts/train_unet.py --level coarse
  python scripts/train_unet.py --level fine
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
from rltiles.indices import to_reflectance  # noqa: E402
from rltiles.metrics import confusion, scores  # noqa: E402
from rltiles.seg_data import (apply_norm, augment, coarsen, fit_norm, load_arrays, make_inputs,  # noqa: E402
                              sample_origins, soft_target, split_masks, target_mask)
from rltiles.tiling import block_mean  # noqa: E402
from rltiles.unet import UNet, n_params  # noqa: E402

K = 4  # coarse downsampling factor: 10 m -> 40 m


def loss_fn(logit, y, w):
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    l_bce = (bce * w).sum() / w.sum().clamp(min=1.0)
    p = torch.sigmoid(logit)
    dice = 1 - (2 * (p * y * w).sum() + 1) / ((p * w).sum() + (y * w).sum() + 1)
    return l_bce + dice


@torch.no_grad()
def predict(model, x, win, pad):
    """Tiled inference with reflected context, so tile borders do not show."""
    model.eval()
    _, h, w = x.shape
    m = model.multiple
    out = np.zeros((h, w), np.float32)
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    for r in range(0, h, win):
        for c in range(0, w, win):
            r1, c1 = min(r + win, h), min(c + win, w)
            t = xp[:, r:r1 + 2 * pad, c:c1 + 2 * pad]
            ph, pw = (-t.shape[1]) % m, (-t.shape[2]) % m
            if ph or pw:
                t = np.pad(t, ((0, 0), (0, ph), (0, pw)), mode="reflect")
            p = torch.sigmoid(model(torch.from_numpy(np.ascontiguousarray(t))[None]))[0, 0].numpy()
            out[r:r1, c:c1] = p[pad:pad + (r1 - r), pad:pad + (c1 - c)]
    return out


def batch(x, y, w, origins, size, rng):
    xs, ys, ws = [], [], []
    for r, c in origins:
        a, b, m = augment([x[:, r:r + size, c:c + size], y[None, r:r + size, c:c + size],
                           w[None, r:r + size, c:c + size]], rng)
        xs.append(a), ys.append(b), ws.append(m)
    return tuple(torch.from_numpy(np.stack(v)) for v in (xs, ys, ws))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", choices=["coarse", "fine"], required=True)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--patch", type=int, default=None, help="default 128 (fine) or 48 (coarse)")
    p.add_argument("--base", type=int, default=16)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--time-only", action="store_true", help="run 10 steps, report seconds per step, and stop")
    a = p.parse_args()
    patch = a.patch or (128 if a.level == "fine" else 48)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    d = load_arrays(ROOT / "data")
    refl = to_reflectance(d["bands"])
    valid = d["bands"][0] > 0
    masks = split_masks(d["tile_splits"], d["tile_px"], d["aoi"], valid)
    label = target_mask(d["wc"])
    print(f"train/val/test pixels: {masks['train'].sum():,} / {masks['val'].sum():,} / {masks['test'].sum():,}")

    if a.level == "fine":
        x, vmask = make_inputs(refl, valid), valid
        y = label.astype(np.float32)
        allowed, allowed_val = masks["train"].astype(np.float32), masks["val"].astype(np.float32)
    else:
        bands_c, vmask = coarsen(refl, valid, K)
        x = make_inputs(bands_c, vmask)
        y = soft_target(label, valid, K)
        # a coarse cell counts for a split only if all 16 of its pixels do
        allowed = (block_mean(masks["train"].astype(np.float32), K) >= 0.999).astype(np.float32)
        allowed_val = (block_mean(masks["val"].astype(np.float32), K) >= 0.999).astype(np.float32)
    mean, std = fit_norm(x, allowed > 0)
    x = apply_norm(x, mean, std, vmask)
    print(f"{a.level}: input {x.shape}, patch {patch}, train cells {int(allowed.sum()):,}")

    model = UNet(x.shape[0], 1, a.base, a.depth)
    print(f"parameters: {n_params(model):,}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1)
    val_o = sample_origins(allowed_val > 0, patch, 48, np.random.default_rng(123), min_frac=0.8)
    vx, vy, vw = batch(x, y, allowed_val, val_o, patch, np.random.default_rng(0))

    def val_iou():
        model.eval()
        with torch.no_grad():
            pr = torch.sigmoid(model(vx)) > 0.5
        t = vy > 0.5
        m = vw > 0
        inter = (pr & t & m).sum().item()
        union = ((pr | t) & m).sum().item()
        return inter / max(union, 1)

    log, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        model.train()
        o = sample_origins(allowed > 0, patch, a.batch, rng, min_frac=0.3)
        xb, yb, wb = batch(x, y, allowed, o, patch, rng)
        loss = loss_fn(model(xb), yb, wb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if a.time_only and step == 10:
            print(f"{(time.time() - t0) / 10:.2f} s/step at batch {a.batch}, patch {patch}")
            return 0
        if step % a.eval_every == 0 or step == a.steps:
            iou = val_iou()
            log.append(dict(step=step, loss=round(loss.item(), 4), val_patch_iou=round(iou, 4)))
            print(f"step {step:5d}  loss {loss.item():.4f}  val-patch IoU {iou:.3f}  ({time.time() - t0:.0f}s)")

    print("full-scene inference ...")
    win, pad = (512, 32) if a.level == "fine" else (256, 16)
    prob = predict(model, x, win, pad)
    if a.level == "coarse":  # to 10 m, bilinear, so coarse and fine are compared on the same grid
        prob = F.interpolate(torch.from_numpy(prob)[None, None], scale_factor=K, mode="bilinear",
                             align_corners=False)[0, 0].numpy()
    res = {}
    for name in ("train", "val"):
        m = masks[name]
        res[name] = {k: round(v, 4) for k, v in scores(*confusion(prob[m] >= 0.5, label[m])).items()}
        print(f"{name:5} (10 m, threshold 0.5): " + "  ".join(f"{k} {v:.3f}" for k, v in res[name].items()))

    out_m = ROOT / "models"
    out_m.mkdir(exist_ok=True)
    torch.save(dict(state=model.state_dict(), level=a.level, in_ch=x.shape[0], base=a.base, depth=a.depth,
                    mean=mean, std=std, k=K if a.level == "coarse" else 1, seed=a.seed, steps=a.steps,
                    metrics=res, log=log), out_m / f"{a.level}_unet.pt")
    pred_dir = ROOT / "data" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.save(pred_dir / f"{a.level}_prob_10m.npy", prob.astype(np.float16))
    (out_m / f"{a.level}_metrics.json").write_text(json.dumps(dict(args=vars(a), metrics=res, log=log), indent=2))
    print(f"saved models/{a.level}_unet.pt and data/predictions/{a.level}_prob_10m.npy "
          f"({time.time() - t0:.0f}s total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
