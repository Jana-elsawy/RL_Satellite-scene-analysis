"""The front page of the web demo: upload an ordinary picture, choose what to look for, get a simple report.

Pictures are read from memory and never written to disk. The last few results are kept so that changing the
choices does not re-read the picture.
"""
from __future__ import annotations

import io
import json
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np

MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MAX_PIXELS = 60_000_000
MAX_SIDE, MIN_SIDE = 1536, 128
KEEP = 3
POLICIES = ("dqn", "greedy")  # who picks the squares that get the closer look
MIN_BUDGET, MAX_BUDGET = 0.05, 1.0  # share of the squares
# class id -> (key, label shown to people, colour)
KINDS = {1: ("urban", "Buildings & roads", (214, 64, 138)),
         2: ("vegetation", "Plants & farmland", (0, 138, 23)),
         3: ("water", "Water", (51, 140, 237)),
         4: ("bare", "Bare land & desert", (210, 142, 5))}
BY_KEY = {v[0]: k for k, v in KINDS.items()}


class PhotoError(ValueError):
    """A problem with the request, in words meant for the person using the page."""


def read_picture(data: bytes) -> tuple[np.ndarray, list[str]]:
    """Any common picture file -> (H, W, 3) uint8, shrunk if very large, plus notes for the person."""
    from PIL import Image, ImageOps

    try:
        im = Image.open(io.BytesIO(data))
        if im.width * im.height > MAX_PIXELS:
            raise PhotoError("That picture is too big. Please upload one under 60 megapixels.")
        if im.mode in ("I", "I;16", "I;16B", "F"):
            raise PhotoError("That looks like a raw data file. Please upload a normal colour picture (JPG or PNG).")
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            back = Image.new("RGBA", im.size, (0, 0, 0, 255))
            im = Image.alpha_composite(back, im)
        im = im.convert("RGB")
    except PhotoError:
        raise
    except Exception:
        raise PhotoError("We couldn't open that file. Please upload a JPG or PNG picture.") from None
    if min(im.size) < MIN_SIDE:
        raise PhotoError(f"That picture is too small. Please use one at least {MIN_SIDE} pixels on each side.")
    notes = []
    if max(im.size) > MAX_SIDE:
        s = MAX_SIDE / max(im.size)
        im = im.resize((max(MIN_SIDE, round(im.width * s)), max(MIN_SIDE, round(im.height * s))), Image.LANCZOS)
        notes.append("Your picture was very large, so we made it smaller before looking at it.")
    return np.asarray(im, dtype=np.uint8).copy(), notes


def png(arr: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def take_turns(orders: list[list[int]], limit: int) -> list[int]:
    """One square from each category's list in turn (skipping repeats) until the budget is used."""
    picked: list[int] = []
    for rank in range(max((len(o) for o in orders), default=0)):
        for order in orders:
            if len(picked) < limit and rank < len(order) and order[rank] not in picked:
                picked.append(order[rank])
    return picked


def to_model_scale(rgb: np.ndarray, width_km) -> tuple[np.ndarray, list[str]]:
    """Shrink a zoomed-in picture to about 10 m per pixel, the level of detail the models learned from.

    width_km is the person's rough answer to "how much ground does it show"; empty means leave the picture alone.
    Pictures are only ever shrunk, and never below MIN_SIDE.
    """
    if width_km in (None, ""):
        return rgb, []
    try:
        km = float(width_km)
    except (TypeError, ValueError):
        raise PhotoError("The width of the area must be a number.") from None
    if not 0.2 <= km <= 500:
        raise PhotoError("The width of the area must be between 0.2 and 500 km.")
    h, w = rgb.shape[:2]
    scale = max(km * 100 / w, MIN_SIDE / min(h, w))
    if scale >= 1:
        return rgb, []
    from PIL import Image

    size = (max(MIN_SIDE, round(w * scale)), max(MIN_SIDE, round(h * scale)))
    small = np.asarray(Image.fromarray(rgb).resize(size, Image.BOX), dtype=np.uint8).copy()
    return small, ["We scaled your zoomed-in picture to match the detail our models learned from."]


class Photos:
    def __init__(self, models: Path):
        self.dir = Path(models) / "rgb"
        self.jobs: OrderedDict = OrderedDict()
        self.lock = threading.Lock()  # one picture at a time: the PC is small
        self.nets = None

    # ------------------------------------------------------------------ models
    def _load(self):
        if self.nets is not None:
            return self.nets
        import torch

        from rltiles.dqn import DQNPolicy, TileQNet
        from rltiles.rgb import N_CLASSES
        from rltiles.unet import UNet

        def unet(name):
            ck = torch.load(self.dir / f"{name}.pt", map_location="cpu", weights_only=True)
            m = UNet(3, N_CLASSES, ck["base"], ck["depth"])
            m.load_state_dict(ck["state"])
            return m.eval()

        ck = torch.load(self.dir / "agent_seed0.pt", map_location="cpu", weights_only=True)
        net = TileQNet(ck["n"], ck["d"], ck["hidden"])
        net.load_state_dict(ck["state"])
        sc = np.load(self.dir / "scaler.npz")
        cfg = json.loads((self.dir / "agent_config.json").read_text())
        self.nets = dict(coarse=unet("coarse"), fine=unet("fine"), agent=DQNPolicy(net),
                         mean=sc["mean"], std=sc["std"], cfg=cfg)
        return self.nets

    def info(self) -> dict:
        """What can be looked for, and how far each answer can be trusted (measured on ground not trained on)."""
        iou = {}
        if (self.dir / "report.json").is_file():
            iou = json.loads((self.dir / "report.json").read_text())["iou"]
        kinds = []
        for k, (key, name, colour) in KINDS.items():
            score = iou.get(key, {}).get("fine", 0.0)
            trust = "good" if score >= 0.7 else "fair" if score >= 0.45 else "rough"
            kinds.append({"key": key, "name": name, "colour": "#%02x%02x%02x" % colour, "trust": trust})
        return {"kinds": kinds, "policies": list(POLICIES), "max_mb": MAX_UPLOAD_BYTES // 2 ** 20}

    # ------------------------------------------------------------------ pictures
    def add(self, data: bytes, width_km=None) -> dict:
        from rltiles.rgb import TILE, probabilities

        shown, notes = read_picture(data)
        rgb, more = to_model_scale(shown, width_km)  # what the models see; the person sees `shown`
        notes += more
        h, w = rgb.shape[:2]
        with self.lock:
            t = time.time()
            nets = self._load()
            padded = np.pad(rgb, ((0, -h % TILE), (0, -w % TILE), (0, 0)), mode="reflect").transpose(2, 0, 1)
            coarse_p, fine_p = probabilities(np.ascontiguousarray(padded), nets["coarse"], nets["fine"])
            job = uuid.uuid4().hex
            self.jobs[job] = dict(rgb=shown, size=(h, w), padded=padded, coarse=(coarse_p * 255).round().astype(np.uint8),
                                  fine=(fine_p * 255).round().astype(np.uint8), maps={},
                                  seconds=round(time.time() - t, 1))
            while len(self.jobs) > KEEP:
                self.jobs.popitem(last=False)
        return {"id": job, "width": shown.shape[1], "height": shown.shape[0], "notes": notes, "seconds": self.jobs[job]["seconds"]}

    def _job(self, job: str) -> dict:
        if job not in self.jobs:
            raise PhotoError("We no longer have that picture. Please choose it again.")
        return self.jobs[job]

    # ------------------------------------------------------------------ analysis
    @staticmethod
    def _choices(find: str, policy: str, budget) -> tuple[tuple[int, ...], str, float]:
        ids = tuple(sorted({BY_KEY[k] for k in (find or "").split(",") if k in BY_KEY}))
        if not ids:
            raise PhotoError("Choose at least one thing to look for.")
        if policy not in POLICIES:
            raise PhotoError("Choose who decides where to look: DQN or Greedy.")
        try:
            b = float(budget)
        except (TypeError, ValueError):
            raise PhotoError("The budget must be a number.") from None
        if not MIN_BUDGET <= b <= MAX_BUDGET:
            raise PhotoError("The budget must be between 5% and 100%.")
        return ids, policy, round(b, 2)

    def _map(self, j: dict, ids: tuple, policy: str, budget: float):
        """(class map at picture size, picked squares, grid) for one set of choices."""
        key = (ids, policy, budget)
        if key in j["maps"]:
            return j["maps"][key]
        from rltiles.baselines import rollout, uncertainty_policy
        from rltiles.env import TileSelectionEnv
        from rltiles.evaluate import window_budget
        from rltiles.rgb import merge, tile_table
        from rltiles.scene import apply_scaler, split_into_windows
        from rltiles.system import selection_to_global

        with self.lock:
            nets = self._load()
            coarse_p, fine_p = (j[n].astype(np.float32) / 255 for n in ("coarse", "fine"))
            cfg = nets["cfg"]
            # greedy: always take the square the quick glance is least sure about
            chooser = nets["agent"] if policy == "dqn" else uncertainty_policy()
            orders = []  # per category: that is the question the agent was trained to answer
            for k in ids:
                scene = tile_table("picture", j["padded"], coarse_p, fine_p, (k,))
                wins = [apply_scaler(w, nets["mean"], nets["std"]) for w in split_into_windows(scene, 8, 1)]
                env = TileSelectionEnv(wins, budget_fracs=(budget,), lam=cfg["lam"], alpha=cfg["alpha"], beta=cfg["beta"])
                orders.append([rollout(env, chooser, scene_index=i, budget=window_budget(w, budget))["order"]
                               for i, w in enumerate(wins)])
            picks = [take_turns([o[i] for o in orders], window_budget(w, budget)) for i, w in enumerate(wins)]
            selected = selection_to_global(wins, picks, scene.grid, 8)
            h, w = j["size"]
            m = merge(coarse_p, fine_p, selected, scene.grid)[:h, :w]
        if len(j["maps"]) > 24:
            j["maps"].clear()
        j["maps"][key] = (m, selected, scene.grid)
        return j["maps"][key]

    def result(self, job: str, find: str, policy: str, budget) -> dict:
        ids, policy, budget = self._choices(find, policy, budget)
        j = self._job(job)
        m, selected, grid = self._map(j, ids, policy, budget)
        found = []
        for k in ids:
            hit = m == k
            zones = [[round(float(cell.mean()), 4) for cell in np.array_split(row, 3, axis=1)]
                     for row in np.array_split(hit, 3, axis=0)]
            found.append({"key": KINDS[k][0], "share": round(float(hit.mean()), 4), "zones": zones})
        squares = [list(divmod(int(i), grid[1])) for i in np.flatnonzero(selected)]
        return {"found": found, "other": round(max(0.0, 1.0 - sum(f["share"] for f in found)), 4),
                "squares": squares, "squares_total": grid[0] * grid[1], "square_px": 64,
                "policy": policy, "budget": budget,
                "width": int(m.shape[1]), "height": int(m.shape[0])}

    def image(self, job: str) -> bytes:
        return png(self._job(job)["rgb"])

    def overlay(self, job: str, find: str, policy: str, budget) -> bytes:
        ids, policy, budget = self._choices(find, policy, budget)
        m = self._map(self._job(job), ids, policy, budget)[0]
        rgba = np.zeros(m.shape + (4,), dtype=np.uint8)
        for k in ids:
            rgba[m == k] = (*KINDS[k][2], 170)
        return png(rgba)
