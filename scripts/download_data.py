#!/usr/bin/env python
"""Prepare the study-area rasters: Sentinel-2 L2A and ESA WorldCover for RL-project.geojson.

This is an OFFLINE preparation tool. It needs the internet, so it must never run inside the
graded container (the course rules give `batch` containers no network). Run it once on a laptop,
then bake the small outputs from data/ into the image.

What it does
  1. Reads the GeoJSON polygon (EPSG:4326, lon/lat) and projects it to its UTM zone.
  2. Builds a 10 m target grid: polygon bounds + padding, snapped outward to multiples of the
     tile size (default 640 m = 64 px), so the 64x64 tile grid is deterministic.
  3. Searches Microsoft Planetary Computer (free, anonymous STAC) for Sentinel-2 L2A scenes of
     the chosen year and ESA WorldCover items that intersect the polygon.
  4. Reads only the pixels inside the target grid from the cloud-optimised GeoTIFFs, mosaics
     the MGRS tiles per date, masks clouds with the SCL band, and writes a per-pixel median
     composite (B02, B03, B04, B08, B11 as uint16 digital numbers, B11 resampled 20 m -> 10 m).
  5. Reprojects WorldCover to the same grid (nearest neighbour) and prints the class histogram
     inside the polygon.
  6. Writes the polygon mask, a metadata.json and quick-look PNGs.

Outputs (under --out, default <project>/data):
  aoi/study_area_utm.geojson, aoi/aoi_mask_10m.tif
  s2/s2_<year>_median_10m.tif, s2/s2_<year>_valid_obs.tif
  labels/worldcover_<year>_10m.tif
  preview/*.png, metadata.json, cache/s2/<date>_<gridtag>.tif (safe to delete, lets reruns resume)

Use --dry-run first: it only searches the catalogue and prints the plan. No raster is read.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

SCRIPT_VERSION = "0.1.0"
ROOT = Path(__file__).resolve().parent.parent

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2_COLLECTION = "sentinel-2-l2a"
WC_COLLECTION = "esa-worldcover"
S2_BANDS = ["B02", "B03", "B04", "B08", "B11"]  # blue, green, red, NIR (10 m); SWIR1 (20 m)
SCL_VALID = (4, 5, 6, 7)  # vegetation, not vegetated, water, unclassified
SCL_FALLBACK = (2, 3)  # dark area / cloud shadow: used only where a pixel has no clear observation
PIXEL_M = 10

WC_NAMES = {
    10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
    60: "Bare / sparse vegetation", 70: "Snow and ice", 80: "Permanent water",
    90: "Herbaceous wetland", 95: "Mangroves", 100: "Moss and lichen",
}
WC_COLORS = {
    10: "#006400", 20: "#ffbb22", 30: "#ffff4c", 40: "#f096ff", 50: "#fa0000",
    60: "#b4b4b4", 70: "#f0f0f0", 80: "#0064c8", 90: "#0096a0", 95: "#00cf75", 100: "#fae6a0",
}


def log(msg: str = "") -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------- geometry / grid
class Grid:
    def __init__(self, crs, transform, width, height, geom_utm, geom_ll):
        self.crs, self.transform, self.width, self.height = crs, transform, width, height
        self.geom_utm, self.geom_ll = geom_utm, geom_ll

    @property
    def shape(self):
        return (self.height, self.width)

    @property
    def bounds(self):
        t = self.transform
        return (t.c, t.f + t.e * self.height, t.c + t.a * self.width, t.f)

    @property
    def tag(self) -> str:
        key = f"{self.crs}|{self.transform}|{self.width}|{self.height}"
        return hashlib.sha1(key.encode()).hexdigest()[:8]


def load_aoi(path: Path) -> dict:
    gj = json.loads(Path(path).read_text(encoding="utf-8"))
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
    geoms = [f["geometry"] if f.get("type") == "Feature" else f for f in feats]
    geoms = [g for g in geoms if g and g["type"] in ("Polygon", "MultiPolygon")]
    if len(geoms) != 1:
        sys.exit(f"Expected exactly one Polygon/MultiPolygon in {path}, found {len(geoms)}")
    return geoms[0]


def _all_xy(geom: dict):
    def walk(c):
        if isinstance(c[0], (int, float)):
            yield c
        else:
            for part in c:
                yield from walk(part)
    return np.array([p[:2] for p in walk(geom["coordinates"])], dtype="float64")


def make_grid(geom_ll: dict, pad_m: float, grid_m: int) -> Grid:
    from rasterio.transform import Affine
    from rasterio.warp import transform_geom

    if grid_m % PIXEL_M:
        sys.exit("--grid-m must be a multiple of 10")
    xy = _all_xy(geom_ll)
    zone = int((xy[:, 0].mean() + 180) // 6) + 1
    crs = f"EPSG:{(32600 if xy[:, 1].mean() >= 0 else 32700) + zone}"
    geom_utm = transform_geom("EPSG:4326", crs, geom_ll)
    uxy = _all_xy(geom_utm)
    minx = math.floor((uxy[:, 0].min() - pad_m) / grid_m) * grid_m
    maxx = math.ceil((uxy[:, 0].max() + pad_m) / grid_m) * grid_m
    miny = math.floor((uxy[:, 1].min() - pad_m) / grid_m) * grid_m
    maxy = math.ceil((uxy[:, 1].max() + pad_m) / grid_m) * grid_m
    width, height = int((maxx - minx) / PIXEL_M), int((maxy - miny) / PIXEL_M)
    transform = Affine(PIXEL_M, 0, minx, 0, -PIXEL_M, maxy)
    return Grid(crs, transform, width, height, geom_utm, geom_ll)


# ----------------------------------------------------------------------------- STAC search
def open_catalog():
    import planetary_computer
    from pystac_client import Client
    return Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)


def search_s2(catalog, geom_ll, year, max_cloud):
    res = catalog.search(
        collections=[S2_COLLECTION], intersects=geom_ll,
        datetime=f"{year}-01-01/{year}-12-31",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    return list(res.items())


def search_wc(catalog, geom_ll, year):
    res = catalog.search(collections=[WC_COLLECTION], intersects=geom_ll,
                         datetime=f"{year}-01-01/{year}-12-31")
    return list(res.items())


def group_by_date(items):
    groups = defaultdict(list)
    for it in items:
        groups[it.datetime.date()].append(it)
    return dict(sorted(groups.items()))


def select_dates(groups: dict, n: int, mode: str):
    dates = list(groups)
    if len(dates) <= n:
        return dates
    if mode == "clearest":
        mean_cc = {d: np.mean([i.properties.get("eo:cloud_cover", 100) for i in groups[d]]) for d in dates}
        return sorted(sorted(dates, key=lambda d: mean_cc[d])[:n])
    idx = sorted({int(round(v)) for v in np.linspace(0, len(dates) - 1, n)})  # evenly spaced in time
    return [dates[i] for i in idx]


# ----------------------------------------------------------------------------- raster reads
def gdal_env():
    import rasterio
    return rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
        GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2",
        GDAL_HTTP_MULTIPLEX="YES", VSI_CACHE="TRUE",
    )


def with_retries(fn, tries=4):
    import rasterio.errors
    for k in range(tries):
        try:
            return fn()
        except (rasterio.errors.RasterioIOError, rasterio.errors.WarpOperationError, OSError) as e:
            if k == tries - 1:
                raise
            wait = 2 ** (k + 1)
            log(f"    retry {k + 1}/{tries - 1} in {wait}s after: {e}")
            time.sleep(wait)


def read_to_grid(item, asset, grid: Grid, resampling, dtype) -> np.ndarray:
    """Read one asset of one STAC item onto the target grid. Nodata (0) is left as 0."""
    import planetary_computer
    import rasterio
    from rasterio.warp import reproject

    def _go():
        href = planetary_computer.sign(item).assets[asset].href
        dst = np.zeros(grid.shape, dtype=dtype)
        with rasterio.open(href) as src:
            reproject(source=rasterio.band(src, 1), destination=dst,
                      dst_transform=grid.transform, dst_crs=grid.crs,
                      src_nodata=0, dst_nodata=0, resampling=resampling, init_dest_nodata=False)
        return dst

    return with_retries(_go)


def baseline_of(item) -> float:
    try:
        return float(item.properties.get("s2:processing_baseline", 0))
    except (TypeError, ValueError):
        return 0.0


def build_date_cache(date, items, grid: Grid, cache_dir: Path) -> Path:
    """Mosaic all MGRS tiles of one date onto the grid -> 6-band uint16 (5 bands + SCL)."""
    import rasterio
    from rasterio.enums import Resampling

    path = cache_dir / f"{date}_{grid.tag}.tif"
    if path.exists():
        log(f"  {date}: cached")
        return path
    cache_dir.mkdir(parents=True, exist_ok=True)
    data = np.zeros((len(S2_BANDS) + 1, *grid.shape), dtype=np.uint16)
    used = []
    for item in items:
        tile = item.properties.get("s2:mgrs_tile", item.id)
        log(f"  {date}: reading {tile} (cloud {item.properties.get('eo:cloud_cover', float('nan')):.1f}%)")
        bl = baseline_of(item)
        for i, b in enumerate(S2_BANDS):
            res = Resampling.bilinear if b == "B11" else Resampling.nearest  # B11 is 20 m
            arr = read_to_grid(item, b, grid, res, np.uint16)
            if bl >= 4.0:  # processing baseline >= 04.00 adds +1000; harmonise to the old scale
                pos = arr > 0
                arr[pos] = np.clip(arr[pos].astype(np.int32) - 1000, 1, 65535).astype(np.uint16)
            m = arr > 0
            data[i][m] = arr[m]
        scl = read_to_grid(item, "SCL", grid, Resampling.nearest, np.uint8)
        m = scl > 0
        data[-1][m] = scl[m]
        used.append({"id": item.id, "tile": tile, "baseline": bl})
    profile = dict(driver="GTiff", height=grid.height, width=grid.width, count=data.shape[0],
                   dtype="uint16", crs=grid.crs, transform=grid.transform, compress="deflate",
                   predictor=2, tiled=True, blockxsize=256, blockysize=256, nodata=0)
    tmp = path.with_name(path.name + ".part")
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(data)
        dst.descriptions = tuple(S2_BANDS + ["SCL"])
        dst.update_tags(date=str(date), items=json.dumps(used))
    os.replace(tmp, path)
    return path


def aoi_mask(grid: Grid) -> np.ndarray:
    from rasterio.features import rasterize
    return rasterize([(grid.geom_utm, 1)], out_shape=grid.shape, transform=grid.transform,
                     fill=0, dtype="uint8")


def median_composite(paths, grid: Grid, chunk=256):
    import rasterio
    from rasterio.windows import Window

    srcs = [rasterio.open(p) for p in paths]
    out = np.zeros((len(S2_BANDS), *grid.shape), dtype=np.uint16)
    cnt = np.zeros(grid.shape, dtype=np.uint8)
    try:
        for r0 in range(0, grid.height, chunk):
            r1 = min(grid.height, r0 + chunk)
            win = Window(0, r0, grid.width, r1 - r0)
            stack = np.stack([s.read(window=win) for s in srcs])  # (n, 6, h, w)
            valid = np.isin(stack[:, -1], SCL_VALID)
            # River-bank pixels are labelled "dark area"/"cloud shadow" on every date; where a pixel has no
            # clear observation at all, fall back to those instead of leaving a hole (cnt still counts clear only).
            fallback = np.isin(stack[:, -1], SCL_FALLBACK) & ~valid.any(axis=0, keepdims=True)
            use = valid | fallback
            for b in range(len(S2_BANDS)):
                arr = stack[:, b].astype(np.float32)
                arr[~use | (stack[:, b] == 0)] = np.nan
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    med = np.nanmedian(arr, axis=0)
                out[b, r0:r1] = np.rint(np.nan_to_num(med, nan=0.0)).astype(np.uint16)
            cnt[r0:r1] = valid.sum(axis=0)
    finally:
        for s in srcs:
            s.close()
    return out, cnt


def write_raster(path: Path, data: np.ndarray, grid: Grid, descriptions=None, nodata=0, tags=None):
    import rasterio
    path.parent.mkdir(parents=True, exist_ok=True)
    if data.ndim == 2:
        data = data[None]
    profile = dict(driver="GTiff", height=grid.height, width=grid.width, count=data.shape[0],
                   dtype=str(data.dtype), crs=grid.crs, transform=grid.transform,
                   compress="deflate", tiled=True, blockxsize=256, blockysize=256, nodata=nodata)
    if data.dtype == np.uint16:
        profile["predictor"] = 2
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if descriptions:
            dst.descriptions = tuple(descriptions)
        if tags:
            dst.update_tags(**tags)


# ----------------------------------------------------------------------------- reporting
def print_plan(a, grid: Grid, s2_items, groups, chosen, wc_items):
    minx, miny, maxx, maxy = grid.bounds
    log(f"Target grid: {grid.crs}, {PIXEL_M} m pixels, {grid.width} x {grid.height} px "
        f"({grid.width * PIXEL_M / 1000:.1f} x {grid.height * PIXEL_M / 1000:.1f} km), "
        f"{grid.width // (a.grid_m // PIXEL_M)} x {grid.height // (a.grid_m // PIXEL_M)} tiles of {a.grid_m} m")
    log(f"  bounds E {minx:.0f}..{maxx:.0f}  N {miny:.0f}..{maxy:.0f}  (padding {a.pad_m:.0f} m, snapped to {a.grid_m} m)")
    tiles = sorted({i.properties.get("s2:mgrs_tile", "?") for i in s2_items})
    log(f"Sentinel-2 L2A {a.year}, cloud < {a.max_cloud:.0f}%: {len(s2_items)} items on {len(groups)} dates, MGRS tiles {tiles}")
    for d in groups:
        its = groups[d]
        flag = "  <- selected" if d in chosen else ""
        cc = ", ".join(f"{i.properties.get('s2:mgrs_tile', '?')}:{i.properties.get('eo:cloud_cover', float('nan')):.1f}%" for i in its)
        log(f"  {d}  {cc}{flag}")
    n_items = sum(len(groups[d]) for d in chosen)
    mb = grid.width * grid.height * (len(S2_BANDS) + 1) * 2 / 1e6
    log(f"Selected {len(chosen)} dates ({n_items} items). Each date is mosaicked to an in-memory "
        f"{mb:.0f} MB array (about {mb / 2.5:.0f} MB on disk once compressed, my estimate).")
    log(f"WorldCover items for {a.year}: {len(wc_items)}")
    for it in wc_items:
        log(f"  {it.id}  assets={list(it.assets)[:6]}  version={it.properties.get('esa_worldcover:product_version')}")


def histogram_report(wc: np.ndarray, mask: np.ndarray) -> list:
    inside = wc[mask == 1]
    vals, counts = np.unique(inside, return_counts=True)
    total = counts.sum()
    rows = []
    log("WorldCover classes inside the polygon:")
    for v, c in zip(vals, counts):
        name = WC_NAMES.get(int(v), "No data" if v == 0 else f"class {v}")
        rows.append({"class": int(v), "name": name, "pixels": int(c), "percent": round(100 * c / total, 2),
                     "km2": round(c * PIXEL_M ** 2 / 1e6, 2)})
        log(f"  {int(v):>3}  {name:<26} {c:>10,d} px  {100 * c / total:6.2f}%  {c * PIXEL_M ** 2 / 1e6:8.2f} km2")
    return rows


def make_previews(out: Path, grid: Grid, comp, wc, mask, year):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    (out / "preview").mkdir(parents=True, exist_ok=True)
    minx, miny, maxx, maxy = grid.bounds
    extent = (minx / 1e3, maxx / 1e3, miny / 1e3, maxy / 1e3)

    if comp is not None:
        rgb = np.stack([comp[2], comp[1], comp[0]], axis=-1).astype("float32")  # B04, B03, B02
        sel = mask == 1
        lo = np.percentile(rgb[sel & (rgb[..., 0] > 0)], 2, axis=0) if (sel & (rgb[..., 0] > 0)).any() else 0
        hi = np.percentile(rgb[sel & (rgb[..., 0] > 0)], 98, axis=0) if (sel & (rgb[..., 0] > 0)).any() else 3000
        img = np.clip((rgb - lo) / np.maximum(hi - lo, 1), 0, 1)
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.imshow(img, extent=extent)
        ax.contour(np.linspace(extent[0], extent[1], grid.width), np.linspace(extent[3], extent[2], grid.height),
                   mask, levels=[0.5], colors="yellow", linewidths=1.2)
        ax.set_title(f"Sentinel-2 median composite {year} (R=B04, G=B03, B=B02), polygon in yellow")
        ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)")
        fig.tight_layout(); fig.savefig(out / "preview" / "s2_rgb.png", dpi=110); plt.close(fig)

    if wc is not None:
        codes = sorted(WC_COLORS)
        lut = np.zeros(256, dtype=np.int64)
        for i, c in enumerate(codes, start=1):
            lut[c] = i
        cmap = ListedColormap(["#ffffff"] + [WC_COLORS[c] for c in codes])
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.imshow(lut[wc], cmap=cmap, vmin=0, vmax=len(codes), extent=extent, interpolation="nearest")
        ax.contour(np.linspace(extent[0], extent[1], grid.width), np.linspace(extent[3], extent[2], grid.height),
                   mask, levels=[0.5], colors="black", linewidths=1.2)
        present = [c for c in codes if (wc == c).any()]
        handles = [plt.Rectangle((0, 0), 1, 1, color=WC_COLORS[c]) for c in present]
        ax.legend(handles, [WC_NAMES[c] for c in present], loc="lower left", fontsize=8)
        ax.set_title(f"ESA WorldCover {year}, polygon in black")
        ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)")
        fig.tight_layout(); fig.savefig(out / "preview" / "worldcover.png", dpi=110); plt.close(fig)


# ----------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--aoi", type=Path, default=ROOT / "RL-project.geojson")
    p.add_argument("--out", type=Path, default=ROOT / "data")
    p.add_argument("--year", type=int, default=2021, help="must match the WorldCover year (2021 = v200)")
    p.add_argument("--max-cloud", type=float, default=10.0, help="scene-level eo:cloud_cover filter (%%)")
    p.add_argument("--max-dates", type=int, default=8, help="dates entering the median composite")
    p.add_argument("--min-valid", type=float, default=0.9,
                   help="min share of the covered polygon pixels that are cloud-free on a date")
    p.add_argument("--min-covered", type=float, default=0.2,
                   help="min share of the polygon a date's acquisition must cover (partial swaths are fine)")
    p.add_argument("--select", choices=["spaced", "clearest"], default="spaced")
    p.add_argument("--pad-m", type=float, default=320.0, help="context padding around the polygon (m)")
    p.add_argument("--grid-m", type=int, default=640, help="tile size in metres (64 px x 10 m)")
    p.add_argument("--dry-run", action="store_true", help="search the catalogue and print the plan only")
    p.add_argument("--skip-s2", action="store_true")
    p.add_argument("--skip-labels", action="store_true")
    p.add_argument("--no-preview", action="store_true")
    return p.parse_args()


def main() -> int:
    a = parse_args()
    t0 = time.time()
    geom_ll = load_aoi(a.aoi)
    grid = make_grid(geom_ll, a.pad_m, a.grid_m)
    mask = aoi_mask(grid)
    log(f"AOI polygon: {int(mask.sum()):,d} pixels at {PIXEL_M} m = {mask.sum() * PIXEL_M ** 2 / 1e6:.1f} km2")

    catalog = open_catalog()
    s2_items = search_s2(catalog, geom_ll, a.year, a.max_cloud)
    groups = group_by_date(s2_items)
    chosen = select_dates(groups, a.max_dates, a.select)
    wc_items = search_wc(catalog, geom_ll, a.year)
    print_plan(a, grid, s2_items, groups, chosen, wc_items)
    if not wc_items and not a.skip_labels:
        sys.exit("No WorldCover items found for that year; check --year.")
    if not s2_items and not a.skip_s2:
        sys.exit("No Sentinel-2 items found; raise --max-cloud.")
    if a.dry_run:
        log("Dry run: nothing was downloaded.")
        return 0

    out: Path = a.out
    out.mkdir(parents=True, exist_ok=True)
    meta = {"script_version": SCRIPT_VERSION, "created_utc": dt.datetime.utcnow().isoformat() + "Z",
            "aoi_file": str(a.aoi.name), "crs": grid.crs, "pixel_m": PIXEL_M, "width": grid.width,
            "height": grid.height, "bounds": grid.bounds, "tile_m": a.grid_m, "pad_m": a.pad_m,
            "year": a.year, "args": {k: str(v) for k, v in vars(a).items()}}

    (out / "aoi").mkdir(parents=True, exist_ok=True)
    (out / "aoi" / "study_area_utm.geojson").write_text(json.dumps(
        {"type": "Feature", "properties": {"crs": grid.crs}, "geometry": grid.geom_utm}), encoding="utf-8")
    write_raster(out / "aoi" / "aoi_mask_10m.tif", mask, grid, ["aoi_mask"], nodata=None)

    comp = wc = None
    with gdal_env():
        if not a.skip_s2:
            log(f"Reading Sentinel-2 for {len(chosen)} dates ...")
            cache = out / "cache" / "s2"
            good, dropped, scenes = [], [], []
            for d in chosen:
                p = build_date_cache(d, groups[d], grid, cache)
                import rasterio
                with rasterio.open(p) as src:
                    scl = src.read(src.count)
                inside = mask == 1
                covered_px = int(((scl > 0) & inside).sum())
                covered = covered_px / int(inside.sum())  # share of the polygon the acquisition covers
                frac = float((np.isin(scl, SCL_VALID) & inside).sum() / max(covered_px, 1))  # clear share of covered px
                keep = covered >= a.min_covered and frac >= a.min_valid
                log(f"  {d}: covers {100 * covered:.1f}% of the polygon, {100 * frac:.1f}% of that is clear"
                    f" -> {'kept' if keep else 'dropped'}")
                (good if keep else dropped).append((d, p, frac))
                scenes.append({"date": str(d), "covered_fraction": round(covered, 4),
                               "clear_fraction_of_covered": round(frac, 4),
                               "items": [i.id for i in groups[d]], "kept": keep})
            if not good:
                sys.exit("No date passed --min-valid/--min-covered; relax them or raise --max-cloud / --max-dates.")
            log(f"Median composite from {len(good)} dates (dropped {len(dropped)}) ...")
            comp, cnt = median_composite([p for _, p, _ in good], grid)
            write_raster(out / "s2" / f"s2_{a.year}_median_10m.tif", comp, grid, S2_BANDS,
                         tags={"dates": ",".join(str(d) for d, _, _ in good),
                               "note": "uint16 digital numbers, nodata 0; reflectance = DN / 10000"})
            write_raster(out / "s2" / f"s2_{a.year}_valid_obs.tif", cnt, grid, ["valid_observations"])
            meta["sentinel2"] = {"scenes": scenes, "bands": S2_BANDS, "composite": "per-pixel median of SCL-clear pixels",
                                 "scl_valid": list(SCL_VALID)}
            inside = (mask == 1)
            log(f"  clear observations per polygon pixel: min {cnt[inside].min()}, median {int(np.median(cnt[inside]))}, "
                f"pixels with none: {int((cnt[inside] == 0).sum())}")

        if not a.skip_labels:
            log("Reading WorldCover ...")
            from rasterio.enums import Resampling
            wc = np.zeros(grid.shape, dtype=np.uint8)
            for it in wc_items:
                arr = read_to_grid(it, "map", grid, Resampling.nearest, np.uint8)
                m = arr > 0
                wc[m] = arr[m]
                log(f"  {it.id}")
            write_raster(out / "labels" / f"worldcover_{a.year}_10m.tif", wc, grid, ["worldcover_class"],
                         tags={"classes": json.dumps(WC_NAMES)})
            meta["worldcover"] = {"items": [i.id for i in wc_items],
                                  "histogram_inside_polygon": histogram_report(wc, mask)}

    if not a.no_preview and (comp is not None or wc is not None):
        make_previews(out, grid, comp, wc, mask, a.year)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log(f"Done in {time.time() - t0:.0f}s. Outputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
