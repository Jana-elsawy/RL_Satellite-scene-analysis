"""Read a user's Sentinel-2 image and let the saved models and policies work on it.

Accepted input (no other format carries the bands the U-Nets need):
  * one .npz holding `bands` (5, H, W) in B02, B03, B04, B08, B11 order, or arrays named B02 ... B11
  * five single-band files (.jp2 or .tif/.tiff), recognised by the band code in the file name
Values are uint16 digital numbers (reflectance * 10000, 0 = no data) or float reflectance. B11 may be at
its native 20 m (half the size of the others); it is resampled to 10 m.

There are no reference labels for an uploaded image, so nothing here reports accuracy.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np

from .indices import BAND_ORDER

TILE_PX = 64
MIN_SIDE = 256          # 4 x 4 tiles
MAX_SIDE = 1536         # 24 x 24 tiles (15 km); larger images are cropped to their centre
MAX_SOURCE_SIDE = 11000  # a full native Sentinel-2 granule is 10980 px
MAX_NPZ_BYTES = 600 * 1024 * 1024
BAND_RE = re.compile(r"(?<![A-Z0-9])B(0?2|0?3|0?4|0?8|11)(?![0-9A])", re.IGNORECASE)
IMAGE_SUFFIXES = (".jp2", ".tif", ".tiff")


class UploadError(ValueError):
    """A problem with the user's files; the message is shown to them."""


def band_of(filename: str) -> str | None:
    """'T36RUU_20210105_B02_10m.jp2' -> 'B02'. None if the name holds no single recognised band code."""
    found = {f"B{int(m):02d}" for m in BAND_RE.findall(Path(filename).stem)}
    return found.pop() if len(found) == 1 else None


def _window(h: int, w: int) -> tuple[int, int, int, int]:
    """Centre crop (top, left, height, width): at most MAX_SIDE, a multiple of the tile size, even offsets."""
    ch, cw = min(h, MAX_SIDE) // TILE_PX * TILE_PX, min(w, MAX_SIDE) // TILE_PX * TILE_PX
    return (h - ch) // 4 * 2, (w - cw) // 4 * 2, ch, cw


def _check_size(h: int, w: int) -> None:
    if min(h, w) < MIN_SIDE:
        raise UploadError(f"The image is {w} x {h} px. It must be at least {MIN_SIDE} x {MIN_SIDE} px at 10 m.")
    if max(h, w) > MAX_SOURCE_SIDE:
        raise UploadError(f"The image is {w} x {h} px. Crop it to at most {MAX_SOURCE_SIDE} px a side first.")


def _to_dn(a: np.ndarray) -> np.ndarray:
    """Any numeric band -> uint16 digital numbers with 0 as no data."""
    if a.dtype == np.uint16:
        return a
    a = np.asarray(a, dtype=np.float32)
    a = np.where(np.isfinite(a), a, 0.0)
    if a.size and a.max() <= 2.0:  # reflectance 0..1
        a = a * 10000.0
    return np.clip(np.rint(a), 0, 65535).astype(np.uint16)


def _from_npz(path: Path) -> np.ndarray:
    try:
        with zipfile.ZipFile(path) as z:
            if sum(i.file_size for i in z.infolist()) > MAX_NPZ_BYTES:
                raise UploadError("The .npz is too large when unpacked. Crop the image first.")
        with np.load(path, allow_pickle=False) as z:
            if "bands" in z.files:
                bands = z["bands"]
            elif all(b in z.files for b in BAND_ORDER):
                bands = np.stack([z[b] for b in BAND_ORDER])
            else:
                raise UploadError("The .npz needs an array 'bands' (5, H, W) or arrays named " + ", ".join(BAND_ORDER) + ".")
    except (zipfile.BadZipFile, OSError) as e:
        raise UploadError("That .npz file could not be read.") from e
    if bands.ndim != 3 or bands.shape[0] != len(BAND_ORDER):
        raise UploadError(f"'bands' must have shape (5, H, W) in the order {', '.join(BAND_ORDER)}; got {bands.shape}.")
    _check_size(*bands.shape[1:])
    top, left, ch, cw = _window(*bands.shape[1:])
    return np.stack([_to_dn(bands[k, top:top + ch, left:left + cw]) for k in range(5)])


def _from_band_files(paths: dict[str, Path]) -> np.ndarray:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_SOURCE_SIDE * MAX_SOURCE_SIDE
    sizes = {}
    for b, p in paths.items():
        try:
            with Image.open(p) as im:
                if len(im.getbands()) != 1:
                    raise UploadError(f"{b}: the file has {len(im.getbands())} channels. Upload one single-band file per band.")
                sizes[b] = (im.height, im.width)
        except UploadError:
            raise
        except Exception as e:
            raise UploadError(f"{b}: could not read the file as a single-band .jp2 or .tif.") from e
    h, w = sizes["B02"]
    _check_size(h, w)
    for b, (bh, bw) in sizes.items():
        same = (bh, bw) == (h, w)
        half = b == "B11" and abs(bh * 2 - h) <= 1 and abs(bw * 2 - w) <= 1
        if not (same or half):
            raise UploadError(f"{b} is {bw} x {bh} px but B02 is {w} x {h} px. The bands must cover the same area.")
    top, left, ch, cw = _window(h, w)
    out = np.zeros((5, ch, cw), dtype=np.uint16)
    for k, b in enumerate(BAND_ORDER):
        try:
            with Image.open(paths[b]) as im:
                if sizes[b] == (h, w):
                    a = np.asarray(im.crop((left, top, left + cw, top + ch)))
                    out[k] = _to_dn(a)
                else:  # B11 at 20 m
                    part = im.crop((left // 2, top // 2, left // 2 + cw // 2, top // 2 + ch // 2))
                    a = Image.fromarray(np.asarray(part, dtype=np.float32))
                    out[k] = _to_dn(np.asarray(a.resize((cw, ch), Image.BILINEAR)))
        except UploadError:
            raise
        except Exception as e:
            raise UploadError(f"{b}: the image data could not be decoded.") from e
    return out


def read_upload(files: dict[str, Path], subtract_offset: bool = False) -> tuple[np.ndarray, list[str]]:
    """files: original file name -> saved path. Returns (bands uint16 (5, H, W), notes for the user)."""
    npz = [p for n, p in files.items() if n.lower().endswith(".npz")]
    notes: list[str] = []
    if npz:
        if len(files) != 1:
            raise UploadError("Upload either one .npz file, or the five band files, not both.")
        bands = _from_npz(npz[0])
    else:
        paths: dict[str, Path] = {}
        for name, p in files.items():
            if not name.lower().endswith(IMAGE_SUFFIXES):
                raise UploadError(f"{name}: only .npz, .jp2 and .tif files are accepted (a .jpg or .png photo has no infrared bands).")
            b = band_of(name)
            if b is None:
                raise UploadError(f"{name}: the file name must contain one band code: {', '.join(BAND_ORDER)}.")
            if b in paths:
                raise UploadError(f"Two files were given for {b}.")
            paths[b] = p
        missing = [b for b in BAND_ORDER if b not in paths]
        if missing:
            raise UploadError("Missing band(s): " + ", ".join(missing) + ". All five are needed.")
        bands = _from_band_files(paths)

    if subtract_offset:  # processing baseline 04.00+ (January 2022 onwards) adds 1000 to every value
        pos = bands > 0
        bands[pos] = np.clip(bands[pos].astype(np.int32) - 1000, 1, 65535).astype(np.uint16)
    valid = bands[0] > 0
    if valid.mean() < 0.2:
        raise UploadError("More than 80 % of the image is empty (zero) in B02.")
    if bands.max() <= 255:
        raise UploadError("All values are 255 or less, so this looks like an 8-bit picture, not Sentinel-2 reflectance.")
    median = float(np.median(bands[0][valid]))
    if median > 5000:
        notes.append("The image is very bright in the blue band: clouds, snow or a different value scale. Treat the maps with caution.")
    return bands, notes


def analyse(bands: np.ndarray, coarse, coarse_ck, fine, fine_ck) -> dict:
    """Run both U-Nets on the image and build its tile table. No labels exist, so the label-derived terms are zero."""
    from .seg_infer import coarse_probability, fine_probability
    from .system import build_scene

    coarse_prob = coarse_probability(bands, coarse, coarse_ck)
    fine_prob = fine_probability(bands, fine, fine_ck)
    grid = (bands.shape[1] // TILE_PX, bands.shape[2] // TILE_PX)
    nothing = np.zeros(bands.shape[1:], dtype=bool)
    scene = build_scene("upload", bands, None, nothing, coarse_prob, fine_prob,
                        np.zeros(grid, dtype=np.int8), 0)
    for k in ("dtp", "dfp", "target_px"):
        setattr(scene, k, np.zeros_like(getattr(scene, k)))
    return {"scene": scene, "coarse_mask": coarse_prob >= 0.5, "fine_mask": fine_prob >= 0.5,
            "valid_px": bands[0] > 0, "grid": grid}


def select(job: dict, windows: list, policies: dict, budget: float, lam: float, beta: float, alpha: float,
           win: int = 8, seed: int = 0) -> dict:
    """Every policy picks tiles at one budget. Without labels the only measurable quantity is how much of what
    the fine model would change (pixels where it disagrees with the coarse one) falls inside the picked tiles."""
    from .env import TileSelectionEnv
    from .baselines import rollout
    from .evaluate import window_budget
    from .system import selection_to_global

    grid = job["grid"]
    differs = (job["coarse_mask"] != job["fine_mask"]) & job["valid_px"]
    per_tile = differs.reshape(grid[0], TILE_PX, grid[1], TILE_PX).sum(axis=(1, 3)).ravel()
    total = max(int(per_tile.sum()), 1)
    env = TileSelectionEnv(windows, budget_fracs=(budget,), lam=lam, alpha=alpha, beta=beta, seed=seed)
    out = {}
    for name, plist in policies.items():
        shares, counts, masks = [], [], []
        for pol in plist:
            picks = [rollout(env, pol, scene_index=i, budget=window_budget(w, budget))["order"]
                     for i, w in enumerate(windows)]
            sel = selection_to_global(windows, picks, grid, win)
            masks.append(sel)
            shares.append(float(per_tile[sel].sum()) / total)
            counts.append(int(sel.sum()))
        out[name] = {"selected": masks[0], "changes_captured": float(np.mean(shares)),
                     "tiles": float(np.mean(counts)), "n_seeds": len(plist)}
    return out
