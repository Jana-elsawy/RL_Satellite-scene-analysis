#!/usr/bin/env python
"""Web demo (project kind: web). Starts with no arguments and keeps running.

An interactive view of the held-out TEST blocks of the Greater Cairo / Giza study area: pick a tile-selection
policy and a budget, see which tiles it sends to the fine U-Net, the merged built-up map it produces, and how
every policy scores at the same budget. It uses the same code and saved models as src/run.py (the batch
evaluation), so the numbers agree with it.

  * serves on 0.0.0.0:$PORT (default 8000) straight away; models load in a background thread
  * needs no network and no login; writes nothing outside /tmp
  * `python src/web_app.py --build-cache` precomputes the two U-Net predictions at image build time, so the
    demo is ready within seconds when the container starts (without the cache it computes them on start)
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP / "src"))

from run import N_SEEDS, POLICY_ORDER, SEED, WIN, choose_input, load_policies  # noqa: E402
from web_photo import MAX_UPLOAD_BYTES, PhotoError, Photos  # noqa: E402
from web_upload import Uploads  # noqa: E402

BUILT_UP = (50,)  # ESA WorldCover 2021 class
ORANGE = (232, 87, 46)


def log(*a):
    print(*a, flush=True)


def png_bytes(arr: np.ndarray) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


class Demo:
    """Everything the pages need, built once in a background thread."""

    def __init__(self, args):
        self.a = args
        self.ready = False
        self.error: str | None = None
        self.stage = "starting"
        self.t0 = time.time()
        self.t_ready = None
        self.lock = threading.Lock()  # torch policies are not used from two requests at once
        self.runs: dict = {}
        self.pngs: dict = {}
        self.win, self.n_seeds = WIN, N_SEEDS
        self.uploads = Uploads(self, args.models, args.assets)
        self.photos = Photos(args.models)

    # ------------------------------------------------------------------ loading
    def set_stage(self, s: str):
        self.stage = s
        log(f"[{time.time() - self.t0:5.1f}s] {s}")

    def load(self):
        try:
            self._load()
        except Exception:
            self.error = traceback.format_exc()
            log(self.error)

    def _load(self):
        import torch
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        from rltiles.evaluate import reference_rows
        from rltiles.scene import apply_scaler, split_into_windows
        from rltiles.seg_infer import coarse_probability, fine_probability, load_unet
        from rltiles.splits import TEST
        from rltiles.system import build_scene, selection_to_global

        a = self.a
        models = Path(a.models)
        path, desc = choose_input(Path(a.data), Path(a.assets))
        self.input_desc = desc
        self.set_stage("reading the study area")
        z = np.load(path)
        bands, wc, aoi, splits = z["bands"], z["wc"], z["aoi"] == 1, z["tile_splits"]
        label = np.isin(wc, BUILT_UP)
        tile_px = int(z["tile_px"])
        self.origin = (float(z["origin_e"]), float(z["origin_n"]), float(z["pixel_m"]))

        cache = Path(a.cache)
        baked = path.resolve() == (Path(a.assets) / "study_area.npz").resolve()
        t = time.time()
        if cache.is_file() and baked:
            self.set_stage("loading the cached U-Net predictions")
            zc = np.load(cache)
            coarse_prob, fine_prob = zc["coarse_prob"], zc["fine_prob"]
            self.t_coarse, self.t_fine, self.sec_per_tile = (float(zc["t_coarse"]), float(zc["t_fine"]),
                                                              float(zc["sec_per_tile"]))
            self.pred_source = "cached at image build time"
        else:
            self.set_stage("running the coarse U-Net over the whole scene")
            coarse_model, coarse_ck = load_unet(models / "coarse_unet.pt")
            fine_model, fine_ck = load_unet(models / "fine_unet.pt")
            coarse_prob = coarse_probability(bands, coarse_model, coarse_ck)
            self.t_coarse = time.time() - t
            probe = build_scene("probe", bands, aoi, label, coarse_prob, coarse_prob, splits, TEST)
            rows, cols = np.nonzero(probe.valid.reshape(probe.grid))
            r0, r1 = int(rows.min()) * tile_px, (int(rows.max()) + 1) * tile_px
            c0, c1 = int(cols.min()) * tile_px, (int(cols.max()) + 1) * tile_px
            self.set_stage("running the fine U-Net over the test tiles")
            t = time.time()
            fine_prob = fine_probability(bands, fine_model, fine_ck, region=(r0, r1, c0, c1))
            self.t_fine = time.time() - t
            self.sec_per_tile = self.t_fine / (((r1 - r0) // tile_px) * ((c1 - c0) // tile_px))
            self.pred_source = "computed at start-up"
            if a.build_cache and baked:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache, coarse_prob=coarse_prob.astype(np.float32), fine_prob=fine_prob.astype(np.float32),
                                    t_coarse=self.t_coarse, t_fine=self.t_fine, sec_per_tile=self.sec_per_tile)
                log(f"wrote {cache} ({cache.stat().st_size / 1e6:.1f} MB)")
        if a.build_cache:
            return

        self.set_stage("building the tile tables and loading the agents")
        test = build_scene("test", bands, aoi, label, coarse_prob, fine_prob, splits, TEST)
        sc = np.load(models / "scaler.npz")
        cfg = json.loads((models / "agent_config.json").read_text())
        if list(sc["names"]) != list(test.feature_names):
            raise RuntimeError("feature columns differ from the ones the agents were trained on")
        self.windows = [apply_scaler(w, sc["mean"], sc["std"]) for w in split_into_windows(test, WIN, min_valid=4)]
        self.grid = test.grid
        eval_tiles = selection_to_global(self.windows, [np.flatnonzero(w.valid).tolist() for w in self.windows], self.grid, WIN)
        self.eval_tiles = eval_tiles
        self.tile_px = tile_px
        self.policies = load_policies(models, len(test.feature_names), WIN * WIN)
        self.dq = cfg["dqn"]
        self.common = dict(grid=self.grid, eval_tiles=eval_tiles, coarse_mask=coarse_prob >= 0.5, fine_mask=fine_prob >= 0.5,
                           label=label, tile_px=tile_px)
        self.refs = reference_rows(**self.common)

        # region of the scene that holds the test tiles
        g = eval_tiles.reshape(self.grid)
        rr, cc = np.nonzero(g)
        self.t_r0, self.t_r1, self.t_c0, self.t_c1 = int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1
        self.n_eval = int(eval_tiles.sum())

        # per-tile table for the hover tooltip (features come from imagery + coarse model; gain terms are label-derived)
        names = list(test.feature_names)
        col = {n: names.index(n) for n in ("ndvi_mean", "ndbi_mean", "coarse_prob_mean", "coarse_conf_mean")}
        tiles = []
        for idx in np.flatnonzero(eval_tiles):
            r, c = divmod(int(idx), self.grid[1])
            f = test.features[idx]
            tiles.append(dict(r=r, c=c, coarse_prob=round(float(f[col["coarse_prob_mean"]]), 3),
                              coarse_conf=round(float(f[col["coarse_conf_mean"]]), 3),
                              ndvi=round(float(f[col["ndvi_mean"]]), 3), ndbi=round(float(f[col["ndbi_mean"]]), 3),
                              net_gain_px=int(test.dtp[idx] - test.dfp[idx]), built_px=int(test.target_px[idx]),
                              fine_share=round(float(test.fine_frac[idx]), 3)))
        # reward terms per tile (label-derived: used to train the agent, never shown to it)
        from rltiles.scene import compute_gains
        gain = {}
        for w in self.windows:
            g = compute_gains(w, alpha=self.dq["alpha"])
            for k in np.flatnonzero(w.valid):
                i, j = divmod(int(k), WIN)
                gain[(w.origin[0] + i, w.origin[1] + j)] = float(g[k])
        for t in tiles:
            t["g"] = round(gain.get((t["r"], t["c"]), 0.0), 6)
        self.tiles = tiles

        self.set_stage("rendering the map layers")
        self._render_layers(bands)
        self.t_ready = time.time() - self.t0
        self.ready = True
        self.set_stage(f"ready ({self.t_ready:.1f}s)")

    def _render_layers(self, bands):
        tp = self.tile_px
        r0, r1, c0, c1 = self.t_r0 * tp, self.t_r1 * tp, self.t_c0 * tp, self.t_c1 * tp
        self.box = (r0, r1, c0, c1)
        h, w = r1 - r0, c1 - c0
        ev_px = np.kron(self.eval_tiles.reshape(self.grid), np.ones((tp, tp), dtype=bool))[r0:r1, c0:c1]
        self.ev_px = ev_px
        rgb = np.stack([bands[2, r0:r1, c0:c1], bands[1, r0:r1, c0:c1], bands[0, r0:r1, c0:c1]], axis=-1).astype(np.float32)
        out = np.zeros_like(rgb)
        for k in range(3):
            ch = rgb[..., k]
            lo, hi = np.percentile(ch[ch > 0], (2, 98)) if (ch > 0).any() else (0, 1)
            out[..., k] = np.clip((ch - lo) / max(hi - lo, 1e-6), 0, 1)
        out = (np.clip(out, 0, 1) ** 0.85 * 255)
        out[~ev_px] *= 0.38  # tiles outside the test blocks are dimmed
        hh, ww = (out.shape[0] // 2) * 2, (out.shape[1] // 2) * 2  # half resolution keeps the page light
        out = out[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2, 3).mean(axis=(1, 3))
        self.base = out.astype(np.uint8)

    # ------------------------------------------------------------------ products
    def layer_png(self, name: str, policy: str, budget: float) -> bytes:
        key = (name, policy if name == "merged" else "", budget if name == "merged" else 0)
        if key in self.pngs:
            return self.pngs[key]
        r0, r1, c0, c1 = self.box
        tp = self.tile_px
        if name == "base":
            data = png_bytes(self.base)
        else:
            if name == "label":
                m = self.common["label"][r0:r1, c0:c1]
            elif name == "coarse":
                m = self.common["coarse_mask"][r0:r1, c0:c1]
            elif name == "fine":
                m = self.common["fine_mask"][r0:r1, c0:c1]
            elif name == "merged":
                run = self.run(budget)
                sel = run["sels"][(policy, round(budget, 2), 0)].reshape(self.grid)
                pix = np.kron(sel, np.ones((tp, tp), dtype=bool))[r0:r1, c0:c1]
                m = np.where(pix, self.common["fine_mask"][r0:r1, c0:c1], self.common["coarse_mask"][r0:r1, c0:c1])
            else:
                raise KeyError(name)
            m = m.astype(bool) & self.ev_px
            rgba = np.zeros(m.shape + (4,), dtype=np.uint8)
            rgba[m] = (*ORANGE, 215)
            data = png_bytes(rgba)
        if len(self.pngs) > 80:
            self.pngs.clear()
        self.pngs[key] = data
        return data

    def run(self, budget: float) -> dict:
        from rltiles.evaluate import evaluate_policies, summarise
        b = round(float(min(max(budget, 0.02), 1.0)), 2)
        if b in self.runs:
            return self.runs[b]
        with self.lock:
            if b in self.runs:
                return self.runs[b]
            from rltiles.baselines import RandomPolicy
            sels: dict = {}
            # fresh random streams for every request, so a budget always gives the same answer whatever was asked before
            policies = dict(self.policies, random=[RandomPolicy(seed=s) for s in range(N_SEEDS)])
            res = evaluate_policies(self.windows, policies, (b,), lam=self.dq["lam"], beta=self.dq["beta"],
                                    alpha=self.dq["alpha"], win=WIN, seed=SEED, selections=sels, **self.common)
            summ = summarise(res)
            pol = {}
            for name in POLICY_ORDER:
                s = summ[name][b]
                chosen = np.flatnonzero(sels[(name, b, 0)] & self.eval_tiles)
                pol[name] = {m: [round(s[m][0], 5), round(s[m][1], 5)] for m in ("f1", "iou", "precision", "recall", "tiles_analysed")}
                pol[name]["n_seeds"] = s["n_seeds"]
                pol[name]["reward"] = round(s["mean_return"][0], 5)
                pol[name]["tiles"] = [list(divmod(int(i), self.grid[1])) for i in chosen]
            refs = {k: {m: round(float(v[m]), 5) for m in ("f1", "iou", "precision", "recall")} | {"tiles_analysed": v["tiles_analysed"]}
                    for k, v in self.refs.items()}
            if len(self.runs) > 40:
                self.runs.clear()
            self.runs[b] = {"json": {"budget": b, "policies": pol, "reference": refs, "tiles_total": self.n_eval}, "sels": sels}
        return self.runs[b]

    def info(self) -> dict:
        e0, n0, pm = self.origin
        return {
            "title": "RL tile selection for Sentinel-2 built-up mapping",
            "grid": list(self.grid), "tile_px": self.tile_px, "pixel_m": pm,
            "box_tiles": [self.t_r0, self.t_r1, self.t_c0, self.t_c1], "tiles_total": self.n_eval,
            "area_km2": round(self.n_eval * (self.tile_px * pm / 1000) ** 2, 1),
            "tiles": self.tiles, "policies": POLICY_ORDER, "n_seeds": N_SEEDS, "window": WIN,
            "reward": {k: self.dq[k] for k in ("lam", "alpha", "beta")},
            "origin_utm36n": [e0, n0], "input": self.input_desc, "predictions": self.pred_source,
            "timing": {"coarse_s": round(self.t_coarse, 1), "fine_ms_per_tile": round(self.sec_per_tile * 1000, 1),
                       "ready_s": round(self.t_ready or 0, 1)},
            "env": {"python": platform.python_version(), "numpy": np.__version__},
        }


class Handler(BaseHTTPRequestHandler):
    demo: Demo
    protocol_version = "HTTP/1.1"
    server_version = "rl-tiles-demo"

    def log_message(self, fmt, *args):  # keep the container log short
        pass

    def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        d = self.demo
        try:
            if u.path in ("/", "/index.html"):  # the simple page for any picture
                return self._send(200, (APP / "src" / "web" / "photo.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/research":
                return self._send(200, (APP / "src" / "web" / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/healthz":
                return self._json({"status": "ok", "ready": d.ready, "stage": d.stage})
            if u.path == "/api/status":
                return self._json({"ready": d.ready, "stage": d.stage, "error": d.error, "elapsed_s": round(time.time() - d.t0, 1)})
            if u.path.startswith("/static/"):
                f = (APP / "docs" / "results" / Path(u.path).name)
                if f.is_file() and f.suffix == ".png":
                    return self._send(200, f.read_bytes(), "image/png", "public, max-age=3600")
                return self._send(404, b"not found", "text/plain")
            if u.path.startswith("/api/photo/") or u.path.startswith("/photo/"):
                return self._photo_get(u.path, q)
            if u.path == "/upload":
                return self._send(200, (APP / "src" / "web" / "upload.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/sample.npz" or u.path == "/api/upload/result" or u.path.startswith("/upload/layer/"):
                return self._upload_get(u.path, q)
            if u.path not in ("/api/info", "/api/run") and not u.path.startswith("/layer/"):
                return self._send(404, b"not found", "text/plain")
            if not d.ready:
                return self._json({"ready": False, "stage": d.stage, "error": d.error}, 503)
            if u.path == "/api/info":
                return self._json(d.info())
            if u.path == "/api/run":
                return self._json(d.run(float(q.get("budget", 0.25)))["json"])
            if u.path.startswith("/layer/"):
                name = Path(u.path).stem
                if name not in ("base", "label", "coarse", "fine", "merged"):
                    return self._send(404, b"not found", "text/plain")
                pol = q.get("policy", "dqn")
                if pol not in POLICY_ORDER:
                    return self._send(400, b"unknown policy", "text/plain")
                return self._send(200, d.layer_png(name, pol, round(float(q.get("budget", 0.25)), 2)), "image/png", "no-cache")
            return self._send(404, b"not found", "text/plain")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return  # the browser went away mid-response; nothing to report
        except ValueError as e:  # e.g. budget=abc, or an UploadError with a message for the user
            msg = str(e) if type(e).__name__ in ("UploadError", "PhotoError") else "bad parameter"
            return self._json({"error": msg}, 400)
        except Exception:
            log(traceback.format_exc())
            return self._json({"error": "internal error"}, 500)

    do_HEAD = do_GET

    def _photo_get(self, path: str, q: dict):
        ph = self.demo.photos  # loads its own small models; does not wait for the research demo
        job, find = q.get("id", ""), q.get("find", "")
        policy, budget = q.get("policy", "dqn"), q.get("budget", "0.25")
        if path == "/api/photo/info":
            return self._json(ph.info())
        if path == "/api/photo/result":
            return self._json(ph.result(job, find, policy, budget))
        if path == "/photo/image.png":
            return self._send(200, ph.image(job), "image/png")
        if path == "/photo/overlay.png":
            return self._send(200, ph.overlay(job, find, policy, budget), "image/png")
        return self._send(404, b"not found", "text/plain")

    def _photo_post(self, path: str, q: dict, length: int):
        ph = self.demo.photos
        if path != "/api/photo/upload":
            return self._send(404, b"not found", "text/plain")
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            raise PhotoError(f"Please choose a picture under {MAX_UPLOAD_BYTES // 2 ** 20} MB.")
        data = self.rfile.read(length)
        if len(data) != length:
            raise PhotoError("The upload stopped early. Please try again.")
        return self._json(ph.add(data, q.get("km")))

    def _upload_get(self, path: str, q: dict):
        d = self.demo
        if not d.ready:
            return self._json({"ready": False, "stage": d.stage, "error": d.error}, 503)
        up = d.uploads
        if path == "/sample.npz":
            return self._send(200, up.sample_npz(), "application/octet-stream")
        if path == "/api/upload/result":
            return self._json(up.result(q.get("job", ""), float(q.get("budget", 0.25))))
        name, pol = Path(path).stem, q.get("policy", "dqn")
        if name not in ("base", "coarse", "fine", "merged"):
            return self._send(404, b"not found", "text/plain")
        if pol not in POLICY_ORDER or pol == "oracle":
            return self._send(400, b"unknown policy", "text/plain")
        return self._send(200, up.layer(q.get("job", ""), name, pol, float(q.get("budget", 0.25))), "image/png")

    def do_POST(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        d = self.demo
        self.close_connection = True  # an unread request body must not be taken for the next request
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if u.path.startswith("/api/photo/"):
                return self._photo_post(u.path, q, length)
            if u.path not in ("/api/upload/file", "/api/upload/analyze", "/api/upload/sample"):
                return self._send(404, b"not found", "text/plain")
            if not d.ready:
                return self._json({"error": "The demo is still loading. Try again in a moment."}, 503)
            up = d.uploads
            if u.path == "/api/upload/file":
                return self._json(up.save_file(q.get("job", ""), q.get("name", ""), self.rfile, length))
            if u.path == "/api/upload/analyze":
                return self._json(up.analyze(q.get("job", ""), subtract_offset=q.get("offset") == "1"))
            return self._json(up.analyze(q.get("job", ""), sample=True))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except ValueError as e:  # UploadError: a message meant for the user
            return self._json({"error": str(e)}, 400)
        except MemoryError:
            return self._json({"error": "Not enough memory for this image. Upload a smaller crop."}, 500)
        except Exception:
            log(traceback.format_exc())
            return self._json({"error": "internal error"}, 500)


class QuietServer(ThreadingHTTPServer):
    """A browser that closes a connection mid-response is normal; do not print a traceback for it."""

    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("DATA_DIR", "/data"))
    ap.add_argument("--models", default=str(APP / "models"))
    ap.add_argument("--assets", default=str(APP / "assets"))
    ap.add_argument("--cache", default=os.environ.get("DEMO_CACHE", str(APP / "cache" / "demo_cache.npz")))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--build-cache", action="store_true", help="compute and store the U-Net predictions, then exit")
    a = ap.parse_args()

    demo = Demo(a)
    if a.build_cache:
        demo.load()
        if demo.error:
            return 1
        return 0
    Handler.demo = demo
    srv = QuietServer((a.host, a.port), Handler)
    log(f"web demo listening on {a.host}:{a.port} (python {platform.python_version()}, numpy {np.__version__})")
    threading.Thread(target=demo.load, daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
