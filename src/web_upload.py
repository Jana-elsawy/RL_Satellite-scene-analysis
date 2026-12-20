"""The "your own image" part of the web demo: upload a Sentinel-2 image, run both U-Nets on it and let every
policy pick tiles. Files live in /tmp only and are deleted after they are read. The oracle is not offered,
because it needs labels and an uploaded image has none."""
from __future__ import annotations

import io
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

JOB_RE = re.compile(r"^[0-9a-f]{16,32}$")
MAX_FILE_BYTES = 260 * 1024 * 1024
MAX_JOB_BYTES = 700 * 1024 * 1024
ORANGE = (232, 87, 46)
SAMPLE_TOP, SAMPLE_LEFT, SAMPLE_SIDE = 640, 1280, 1024  # a 10 km crop of the study area


class Uploads:
    def __init__(self, demo, models: Path, assets: Path):
        self.demo = demo
        self.models = Path(models)
        self.assets = Path(assets)
        self.root = Path(tempfile.gettempdir()) / "rl_uploads"
        self.jobs: OrderedDict = OrderedDict()  # finished analyses, newest last (two are kept)
        self.lock = threading.Lock()            # one analysis at a time
        self.unets = None

    # ------------------------------------------------------------------ files
    def folder(self, job: str) -> Path:
        from rltiles.upload import UploadError
        if not JOB_RE.match(job or ""):
            raise UploadError("bad job id")
        return self.root / job

    def save_file(self, job: str, name: str, stream, length: int) -> dict:
        from rltiles.upload import UploadError
        d = self.folder(job)
        name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name or "").name)[-120:]
        if not name.strip("._"):
            raise UploadError("The file has no usable name.")
        if length <= 0 or length > MAX_FILE_BYTES:
            raise UploadError(f"{name}: each file must be between 1 byte and {MAX_FILE_BYTES // 2 ** 20} MB.")
        if d.is_dir() and sum(f.stat().st_size for f in d.iterdir()) + length > MAX_JOB_BYTES:
            raise UploadError("The files together are too large. Crop the image first.")
        if not d.is_dir():  # a new job: drop abandoned ones first
            for old in self.root.glob("*"):
                if time.time() - old.stat().st_mtime > 900:
                    shutil.rmtree(old, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        left = length
        with open(d / name, "wb") as out:
            while left:
                chunk = stream.read(min(left, 1 << 20))
                if not chunk:
                    raise UploadError(f"{name}: the upload stopped early.")
                out.write(chunk)
                left -= len(chunk)
        return {"saved": name, "bytes": length}

    def sample_bands(self) -> np.ndarray:
        with np.load(self.assets / "study_area.npz") as z:
            return z["bands"][:, SAMPLE_TOP:SAMPLE_TOP + SAMPLE_SIDE, SAMPLE_LEFT:SAMPLE_LEFT + SAMPLE_SIDE].copy()

    def sample_npz(self) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(buf, bands=self.sample_bands())
        return buf.getvalue()

    # ------------------------------------------------------------------ analysis
    def analyze(self, job: str, subtract_offset: bool = False, sample: bool = False) -> dict:
        from rltiles.scene import apply_scaler, split_into_windows
        from rltiles.seg_infer import load_unet
        from rltiles.upload import TILE_PX, UploadError, analyse, read_upload

        d = self.folder(job)
        with self.lock:
            t = time.time()
            try:
                if sample:
                    bands, notes = self.sample_bands(), [
                        "Built-in sample: a 10 km crop of the study area, so the models have seen similar ground before."]
                else:
                    if not d.is_dir():
                        raise UploadError("No files were received.")
                    bands, notes = read_upload({f.name: f for f in d.iterdir()}, subtract_offset)
            finally:
                shutil.rmtree(d, ignore_errors=True)
            if self.unets is None:
                self.unets = (load_unet(self.models / "coarse_unet.pt"), load_unet(self.models / "fine_unet.pt"))
            (coarse, coarse_ck), (fine, fine_ck) = self.unets
            res = analyse(bands, coarse, coarse_ck, fine, fine_ck)
            sc = np.load(self.models / "scaler.npz")
            res["windows"] = [apply_scaler(w, sc["mean"], sc["std"])
                              for w in split_into_windows(res["scene"], self.demo.win, min_valid=4)]
            if not res["windows"]:
                raise UploadError("Too little of the image holds data to form a single window of tiles.")
            res["base"] = self._true_colour(bands, res["valid_px"])
            res["notes"] = notes
            res["seconds"] = round(time.time() - t, 1)
            res["selections"] = {}
            res["pngs"] = {}
            self.jobs[job] = res
            while len(self.jobs) > 2:
                self.jobs.popitem(last=False)
        h, w = res["valid_px"].shape
        return {"job": job, "width": w, "height": h, "tile_px": TILE_PX, "rows": res["grid"][0], "cols": res["grid"][1],
                "km": [round(w / 100, 2), round(h / 100, 2)], "notes": notes, "seconds": res["seconds"]}

    def _job(self, job: str) -> dict:
        from rltiles.upload import UploadError
        if job not in self.jobs:
            raise UploadError("This result is no longer in memory. Upload the image again.")
        return self.jobs[job]

    def result(self, job: str, budget: float) -> dict:
        from rltiles.baselines import RandomPolicy
        from rltiles.upload import select

        j = self._job(job)
        b = round(float(min(max(budget, 0.02), 1.0)), 2)
        if b not in j["selections"]:
            d = self.demo
            policies = {k: v for k, v in d.policies.items() if k != "oracle"}
            policies["random"] = [RandomPolicy(seed=s) for s in range(d.n_seeds)]
            with d.lock:
                j["selections"][b] = select(j, j["windows"], policies, b, lam=d.dq["lam"], beta=d.dq["beta"],
                                            alpha=d.dq["alpha"], win=d.win)
        sel = j["selections"][b]
        valid = j["valid_px"]
        km2 = lambda m: round(float((m & valid).sum()) * 1e-4, 2)  # 10 m pixels
        rows, cols = j["grid"]
        pol = {}
        for name, r in sel.items():
            merged = self._merged(j, r["selected"])
            pol[name] = {"tiles": [list(divmod(int(i), cols)) for i in np.flatnonzero(r["selected"])],
                         "n_tiles": round(r["tiles"], 1), "n_seeds": r["n_seeds"],
                         "changes_captured": round(r["changes_captured"], 4), "built_km2": km2(merged)}
        names = list(j["scene"].feature_names)
        cols_of = [names.index(n) for n in ("ndvi_mean", "ndbi_mean", "coarse_prob_mean", "coarse_conf_mean")]
        feats = [[round(float(v), 4) for v in row[cols_of]] for row in j["scene"].features]
        return {"budget": b, "tiles_total": rows * cols, "policies": pol, "features": feats,
                "built_km2": {"coarse": km2(j["coarse_mask"]), "fine": km2(j["fine_mask"])},
                "area_km2": km2(valid)}

    def _merged(self, j: dict, selected: np.ndarray) -> np.ndarray:
        pix = np.kron(selected.reshape(j["grid"]), np.ones((64, 64), dtype=bool)).astype(bool)
        return np.where(pix, j["fine_mask"], j["coarse_mask"])

    # ------------------------------------------------------------------ pictures
    @staticmethod
    def _true_colour(bands: np.ndarray, valid: np.ndarray) -> np.ndarray:
        rgb = np.stack([bands[2], bands[1], bands[0]], axis=-1).astype(np.float32)
        for k in range(3):
            ch = rgb[..., k]
            lo, hi = np.percentile(ch[valid], (2, 98))
            rgb[..., k] = np.clip((ch - lo) / max(hi - lo, 1e-6), 0, 1)
        out = rgb ** 0.85 * 255
        out[~valid] = 0
        return out.astype(np.uint8)

    def layer(self, job: str, name: str, policy: str, budget: float) -> bytes:
        from web_app import png_bytes

        j = self._job(job)
        b = round(float(min(max(budget, 0.02), 1.0)), 2)
        key = (name,) if name != "merged" else (name, policy, b)
        if key not in j["pngs"]:
            if name == "base":
                data = png_bytes(j["base"])
            else:
                if name == "merged":
                    if b not in j["selections"]:
                        self.result(job, b)
                    m = self._merged(j, j["selections"][b][policy]["selected"])
                else:
                    m = j["coarse_mask" if name == "coarse" else "fine_mask"]
                m = m & j["valid_px"]
                rgba = np.zeros(m.shape + (4,), dtype=np.uint8)
                rgba[m] = (*ORANGE, 215)
                data = png_bytes(rgba)
            if len(j["pngs"]) > 40:
                j["pngs"].clear()
            j["pngs"][key] = data
        return j["pngs"][key]
