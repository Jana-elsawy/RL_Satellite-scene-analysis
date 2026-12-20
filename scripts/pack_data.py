#!/usr/bin/env python
"""Pack the study-area rasters into one compressed npz that is baked into the Docker image.

assets/study_area.npz holds: bands (5, H, W) uint16 composite, wc (H, W) uint8 WorldCover codes,
aoi (H, W) uint8 polygon mask, tile_splits (rows, cols) int8, tile_px, origin_e / origin_n (UTM 36N
metres of the grid's top-left corner) and the per-pixel size. The container needs only numpy for it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"


def main() -> int:
    with rasterio.open(D / "s2" / "s2_2021_median_10m.tif") as s:
        bands, t = s.read(), s.transform
    with rasterio.open(D / "labels" / "worldcover_2021_10m.tif") as s:
        wc = s.read(1)
    with rasterio.open(D / "aoi" / "aoi_mask_10m.tif") as s:
        aoi = s.read(1)
    sp = np.load(D / "splits" / "tile_splits.npz")
    out = ROOT / "assets"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "study_area.npz", bands=bands.astype(np.uint16), wc=wc.astype(np.uint8),
                        aoi=aoi.astype(np.uint8), tile_splits=sp["tile_splits"].astype(np.int8),
                        tile_px=int(sp["tile_px"]), origin_e=float(t.c), origin_n=float(t.f), pixel_m=float(t.a),
                        crs="EPSG:32636")
    print(f"wrote {out / 'study_area.npz'} ({(out / 'study_area.npz').stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
