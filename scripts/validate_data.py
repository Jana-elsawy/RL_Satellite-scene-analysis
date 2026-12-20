#!/usr/bin/env python
"""Sanity-check the rasters written by scripts/download_data.py. Offline, read-only on data/.

Checks: grid alignment, landmark georeferencing, composite-vs-WorldCover registration (shift
search), band-to-band registration, per-date consistency, saturation/nodata, and how well each
spectral index separates its class. Writes data/preview/validation_zoom.png.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rltiles.indices import BAND_ORDER, INDEX_NAMES, compute_indices, to_reflectance  # noqa: E402

D = ROOT / "data"
WC_NAMES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare", 80: "water", 90: "wetland"}


def ok(flag):
    return "OK  " if flag else "FAIL"


def best_shift(feature, target, rng=4):
    """Shift of `target` (binary) that maximises correlation with `feature`; expect (0, 0)."""
    best, res = None, {}
    f = (feature - feature.mean()) / (feature.std() + 1e-9)
    for dy in range(-rng, rng + 1):
        for dx in range(-rng, rng + 1):
            t = np.roll(np.roll(target.astype(np.float32), dy, 0), dx, 1)
            t = (t - t.mean()) / (t.std() + 1e-9)
            c = float((f[rng:-rng, rng:-rng] * t[rng:-rng, rng:-rng]).mean())
            res[(dy, dx)] = c
            if best is None or c > res[best]:
                best = (dy, dx)
    return best, res


def phase_shift(a, b):
    """Integer-pixel shift between two images by phase correlation."""
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    cross = np.fft.fft2(a * win) * np.conj(np.fft.fft2(b * win))
    r = np.fft.ifft2(cross / (np.abs(cross) + 1e-9)).real
    iy, ix = np.unravel_index(np.argmax(r), r.shape)
    h, w = r.shape
    return (iy if iy <= h // 2 else iy - h, ix if ix <= w // 2 else ix - w)


def auc(pos, neg, n=60000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.choice(pos, min(n, len(pos)), replace=False)
    q = rng.choice(neg, min(n, len(neg)), replace=False)
    ranks = np.argsort(np.argsort(np.concatenate([p, q]))) + 1
    return float((ranks[: len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(q)))


def main() -> int:
    comp_ds = rasterio.open(D / "s2" / "s2_2021_median_10m.tif")
    wc_ds = rasterio.open(D / "labels" / "worldcover_2021_10m.tif")
    mask_ds = rasterio.open(D / "aoi" / "aoi_mask_10m.tif")
    comp, wc, mask = comp_ds.read(), wc_ds.read(1), mask_ds.read(1) == 1
    obs = rasterio.open(D / "s2" / "s2_2021_valid_obs.tif").read(1)
    refl = to_reflectance(comp)
    valid = comp[0] > 0
    idx = compute_indices(refl)
    T = comp_ds.transform
    problems = []

    print("== 1. Grid")
    same = comp_ds.crs == wc_ds.crs == mask_ds.crs and comp_ds.transform == wc_ds.transform == mask_ds.transform
    aligned = (T.c % 640 == 0) and (T.f % 640 == 0) and T.a == 10 and T.e == -10
    print(f"  {ok(same)} composite, labels and mask share CRS/transform ({comp_ds.crs}, {comp.shape[1:]})")
    print(f"  {ok(aligned)} 10 m pixels, origin on the 640 m tile grid")
    print(f"  {ok(comp.dtype == np.uint16)} composite dtype {comp.dtype}, band order {BAND_ORDER}")
    if not (same and aligned):
        problems.append("grid")

    print("== 2. Landmarks (lon, lat -> pixel -> WorldCover class / reflectance)")
    marks = {"Great Pyramid of Giza": (31.1342, 29.9792), "AOI centroid": (31.0498, 30.0728)}
    crops = {}
    for name, (lon, lat) in marks.items():
        x, y = warp_transform("EPSG:4326", comp_ds.crs, [lon], [lat])
        r, c = rasterio.transform.rowcol(T, x[0], y[0])
        inside = 0 <= r < wc.shape[0] and 0 <= c < wc.shape[1]
        if inside:
            cls = int(wc[r, c])
            print(f"  {name}: row {r}, col {c}, WorldCover {cls} ({WC_NAMES.get(cls, '?')}), "
                  f"B04 {refl[2][r, c]:.3f} B08 {refl[3][r, c]:.3f} B11 {refl[4][r, c]:.3f}")
            crops[name] = (r, c)
        else:
            print(f"  {name}: outside the grid")
            problems.append(f"landmark {name} outside grid")
    wy, wx = np.where(wc == 80)
    wmask = mask[wy, wx]
    if wmask.any():
        r, c = int(np.median(wy[wmask])), int(np.median(wx[wmask]))
        crops["Water (inside polygon)"] = (r, c)
        lon, lat = warp_transform(comp_ds.crs, "EPSG:4326", [T.c + (c + .5) * 10], [T.f - (r + .5) * 10])
        print(f"  water inside polygon centred near lon {lon[0]:.4f}, lat {lat[0]:.4f}; "
              f"mean MNDWI there {idx[4][wy[wmask], wx[wmask]].mean():.2f}")

    print("== 3. Registration: composite vs WorldCover (shift of the label raster that fits best)")
    sh_w, res_w = best_shift(idx[4], wc == 80)
    sh_b, res_b = best_shift(idx[0], np.isin(wc, (10, 30, 40)))
    for nm, sh, res in (("water  vs MNDWI", sh_w, res_w), ("veg    vs NDVI ", sh_b, res_b)):
        gain = res[sh] - res[(0, 0)]
        good = gain < 0.02  # a real 1 px misregistration would raise the correlation clearly
        print(f"  {ok(good)} {nm}: best shift (dy,dx) = {sh}, corr {res[sh]:.3f} vs {res[(0, 0)]:.3f} at zero shift")
        if not good:
            problems.append(f"registration {nm}")

    print("== 4. Registration: band to band (phase correlation on a 1024 px crop)")
    cy, cx = comp.shape[1] // 2, comp.shape[2] // 2
    sl = (slice(cy - 512, cy + 512), slice(cx - 512, cx + 512))
    ref = refl[3][sl]
    for k, nm in enumerate(BAND_ORDER):
        sh = tuple(int(s) for s in phase_shift(ref, refl[k][sl]))
        print(f"  {ok(max(abs(s) for s in sh) <= 1)} {nm} vs B08: shift {sh}")
        if max(abs(s) for s in sh) > 1:
            problems.append(f"band shift {nm}")

    print("== 5. Dates entering the composite (inside the polygon, covered pixels)")
    meta = json.loads((D / "metadata.json").read_text())
    kept = [s for s in meta["sentinel2"]["scenes"] if s["kept"]]
    for p in sorted(glob.glob(str(D / "cache" / "s2" / "*.tif"))):
        date = Path(p).name[:10]
        if date not in {s["date"] for s in kept}:
            continue
        with rasterio.open(p) as s:
            b = s.read()
        m = mask & (b[0] > 0) & np.isin(b[5], (4, 5, 6, 7))
        means = [b[i][m].mean() / 10000 for i in range(5)]
        print(f"  {date}: " + " ".join(f"{n} {v:.3f}" for n, v in zip(BAND_ORDER, means)))
    cm = [comp[i][mask & valid].mean() / 10000 for i in range(5)]
    print("  composite : " + " ".join(f"{n} {v:.3f}" for n, v in zip(BAND_ORDER, cm)))

    print("== 6. Saturation and nodata")
    for k, nm in enumerate(BAND_ORDER):
        v = comp[k][mask & valid]
        print(f"  {nm}: min {v.min()}, p1 {int(np.percentile(v, 1))}, median {int(np.median(v))}, "
              f"p99 {int(np.percentile(v, 99))}, max {v.max()}, >=10000: {100 * (v >= 10000).mean():.3f}%")
    print(f"  pixels in polygon without any clear observation: {int((mask & ~valid).sum())} "
          f"({100 * (mask & ~valid).sum() / mask.sum():.3f}%)")
    print(f"  pixels with 1-2 clear observations: {100 * ((obs[mask] >= 1) & (obs[mask] <= 2)).mean():.2f}%")

    print("== 7. How well each index separates its class (AUC, 0.5 = useless; inside polygon)")
    m = mask & valid
    pairs = [("NDVI", 0, np.isin(wc, (10, 30, 40)), "vegetation vs rest"),
             ("NDBI", 1, wc == 50, "built-up vs rest"),
             ("NDBI", 1, None, "built-up vs bare only"),
             ("BSI", 3, wc == 60, "bare vs rest"),
             ("MNDWI", 4, wc == 80, "water vs rest"),
             ("NDWI", 2, wc == 80, "water vs rest")]
    for nm, k, pos_mask, label in pairs:
        if pos_mask is None:
            pos, neg = idx[k][m & (wc == 50)], idx[k][m & (wc == 60)]
        else:
            pos, neg = idx[k][m & pos_mask], idx[k][m & ~pos_mask]
        print(f"  {nm:5} {label:22} AUC {auc(pos, neg):.3f}")

    print("== 8. Zoom figure")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    codes = [10, 20, 30, 40, 50, 60, 80, 90]
    cols = ["#006400", "#ffbb22", "#ffff4c", "#f096ff", "#fa0000", "#b4b4b4", "#0064c8", "#0096a0"]
    lut = np.zeros(256, int)
    for i, c in enumerate(codes, 1):
        lut[c] = i
    cmap = ListedColormap(["#fff"] + cols)
    half = 150
    fig, ax = plt.subplots(len(crops), 2, figsize=(9, 4.2 * len(crops)))
    ax = np.atleast_2d(ax)
    for row, (name, (r, c)) in enumerate(crops.items()):
        r0, c0 = max(r - half, 0), max(c - half, 0)
        sl = (slice(r0, r0 + 2 * half), slice(c0, c0 + 2 * half))
        rgb = np.clip(np.stack([refl[2][sl], refl[1][sl], refl[0][sl]], -1) / 0.3, 0, 1) ** (1 / 2.2)
        ax[row, 0].imshow(rgb); ax[row, 0].set_title(f"{name}: true colour (3 km)")
        ax[row, 1].imshow(lut[wc[sl]], cmap=cmap, vmin=0, vmax=len(codes), interpolation="nearest")
        ax[row, 1].set_title("WorldCover 2021")
        for a in ax[row]:
            a.axis("off")
    fig.tight_layout()
    out = D / "preview" / "validation_zoom.png"
    fig.savefig(out, dpi=100)
    print(f"  wrote {out}")
    print("\nSUMMARY:", "no hard problems found" if not problems else f"problems: {problems}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
