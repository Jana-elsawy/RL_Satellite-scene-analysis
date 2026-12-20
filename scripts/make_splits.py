#!/usr/bin/env python
"""Build the spatial block split for the study area from data/ and write data/splits/.

Outputs: data/splits/tile_splits.npz (tile labels, block ids, settings) and
data/preview/splits.png. Offline, deterministic for a given --seed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rltiles.splits import (BUFFER, OUTSIDE, SPLIT_NAMES, TEST, TRAIN, VAL, assign_blocks,  # noqa: E402
                            block_index, block_table, tile_splits)

D = ROOT / "data"
GROUPS = {"built": (50,), "bare": (60,), "vegetation": (10, 20, 30, 40), "water": (80, 90)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tile-px", type=int, default=64)
    p.add_argument("--block-tiles", type=int, default=8)
    p.add_argument("--buffer-tiles", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-tile-aoi", type=float, default=0.5, help="share of a tile inside the polygon to count")
    a = p.parse_args()

    wc = rasterio.open(D / "labels" / "worldcover_2021_10m.tif").read(1)
    aoi = rasterio.open(D / "aoi" / "aoi_mask_10m.tif").read(1) == 1
    t = a.tile_px
    rows, cols = wc.shape[0] // t, wc.shape[1] // t

    def tiles(x):  # mean over each tile
        return x[: rows * t, : cols * t].reshape(rows, t, cols, t).mean(axis=(1, 3))

    aoi_share = tiles(aoi.astype(np.float32))
    valid = aoi_share >= a.min_tile_aoi
    inside = aoi[: rows * t, : cols * t]
    frac = np.stack([tiles(np.isin(wc, c) & aoi) for c in GROUPS.values()], -1)
    frac = frac / np.maximum(aoi_share[..., None], 1e-6)  # class share among polygon pixels of the tile

    ids, n_valid, f, pos = block_table(valid, frac, a.block_tiles)
    lab = assign_blocks(n_valid, f, pos, seed=a.seed, min_valid=a.block_tiles, n_iter=20000)
    ts = tile_splits(valid, lab, ids, a.block_tiles, a.buffer_tiles)

    out = D / "splits"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "tile_splits.npz", tile_splits=ts, block_ids=block_index(ts.shape, a.block_tiles),
                        valid=valid, tile_px=t, block_tiles=a.block_tiles, buffer_tiles=a.buffer_tiles, seed=a.seed)

    km2 = (t * 10 / 1000) ** 2
    overall = frac[valid].mean(0)
    print(f"grid {rows}x{cols} tiles, {int(valid.sum())} valid tiles ({valid.sum() * km2:.0f} km2), "
          f"{len(ids)} blocks touch the polygon, {int((n_valid >= a.block_tiles).sum())} usable (>= {a.block_tiles} valid tiles)")
    print(f"{'split':8}{'tiles':>7}{'km2':>8}  " + "".join(f"{g:>12}" for g in GROUPS))
    print(f"{'overall':8}{int(valid.sum()):>7}{valid.sum() * km2:>8.0f}  " + "".join(f"{100 * v:>11.1f}%" for v in overall))
    for s in (TRAIN, VAL, TEST, BUFFER, OUTSIDE):
        m = valid & (ts == s)
        if m.any():
            print(f"{SPLIT_NAMES[s]:8}{int(m.sum()):>7}{m.sum() * km2:>8.0f}  " +
                  "".join(f"{100 * v:>11.1f}%" for v in frac[m].mean(0)))
    nb = {SPLIT_NAMES[s]: int((lab == s).sum()) for s in (TRAIN, VAL, TEST)}
    print("blocks per split:", nb)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    cm = ListedColormap(["#ffffff", "#4c78a8", "#f2a93b", "#d64550", "#c9c9c9"])  # outside, train, val, test, buffer
    show = np.zeros(ts.shape, int)
    show[ts == TRAIN], show[ts == VAL], show[ts == TEST], show[ts == BUFFER] = 1, 2, 3, 4
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(show, cmap=cm, vmin=0, vmax=4, interpolation="nearest")
    for k in range(0, cols + 1, a.block_tiles):
        ax.axvline(k - 0.5, color="k", lw=0.4)
    for k in range(0, rows + 1, a.block_tiles):
        ax.axhline(k - 0.5, color="k", lw=0.4)
    ax.set_title(f"Spatial block split (blocks of {a.block_tiles * t * 10 / 1000:.2f} km, buffer {a.buffer_tiles} tiles)")
    ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(cm.colors[1:], ["train", "val", "test", "buffer"])],
              loc="lower right")
    ax.set_xlabel("tile column"); ax.set_ylabel("tile row")
    fig.tight_layout()
    fig.savefig(D / "preview" / "splits.png", dpi=100)
    print(f"wrote {out / 'tile_splits.npz'} and {D / 'preview' / 'splits.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
