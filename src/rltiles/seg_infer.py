"""Load the trained coarse / fine U-Nets and run them on a composite. Used by the evaluation container."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .indices import to_reflectance
from .seg_data import apply_norm, coarsen, make_inputs
from .unet import UNet


def load_unet(path):
    """Return (model in eval mode, checkpoint dict). The checkpoint holds numpy statistics, so it is
    loaded with weights_only=False; only load files you trained yourself."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = UNet(ck["in_ch"], 1, ck["base"], ck["depth"])
    model.load_state_dict(ck["state"])
    return model.eval(), ck


@torch.no_grad()
def predict_tiled(model, x: np.ndarray, win: int, pad: int, region=None) -> np.ndarray:
    """Probability map (H, W) for x (C, H, W). Windows get `pad` px of real or reflected context, so tile
    borders do not show. `region` = (r0, r1, c0, c1) limits the work; pixels outside it stay 0."""
    model.eval()
    _, h, w = x.shape
    r0, r1, c0, c1 = region or (0, h, 0, w)
    m = model.multiple
    out = np.zeros((h, w), np.float32)
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    for r in range(r0, r1, win):
        for c in range(c0, c1, win):
            rr, cc = min(r + win, r1), min(c + win, c1)
            t = xp[:, r:rr + 2 * pad, c:cc + 2 * pad]
            ph, pw = (-t.shape[1]) % m, (-t.shape[2]) % m
            if ph or pw:
                t = np.pad(t, ((0, 0), (0, ph), (0, pw)), mode="reflect")
            p = torch.sigmoid(model(torch.from_numpy(np.ascontiguousarray(t))[None]))[0, 0].numpy()
            out[r:rr, c:cc] = p[pad:pad + (rr - r), pad:pad + (cc - c)]
    return out


def model_inputs(bands: np.ndarray, ck: dict) -> np.ndarray:
    refl, valid = to_reflectance(bands), bands[0] > 0
    if ck["level"] == "coarse":
        bc, vc = coarsen(refl, valid, ck["k"])
        return apply_norm(make_inputs(bc, vc), ck["mean"], ck["std"], vc)
    return apply_norm(make_inputs(refl, valid), ck["mean"], ck["std"], valid)


def coarse_probability(bands: np.ndarray, model, ck: dict) -> np.ndarray:
    """Coarse prediction at 40 m, bilinearly upsampled to the 10 m grid."""
    p = predict_tiled(model, model_inputs(bands, ck), 256, 16)
    k = ck["k"]
    return F.interpolate(torch.from_numpy(p)[None, None], scale_factor=k, mode="bilinear", align_corners=False)[0, 0].numpy()


def fine_probability(bands: np.ndarray, model, ck: dict, region=None) -> np.ndarray:
    """Fine prediction at 10 m; `region` (pixel box) restricts it to the tiles that are needed."""
    return predict_tiled(model, model_inputs(bands, ck), 512, 32, region)
