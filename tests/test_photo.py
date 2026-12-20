"""The simple front page: reading ordinary pictures, and the whole path from picture to percentages over HTTP."""
import io
import json
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

web_app = pytest.importorskip("web_app")
Image = pytest.importorskip("PIL.Image")

from web_photo import MAX_SIDE, MIN_SIDE, PhotoError, Photos, read_picture, to_model_scale  # noqa: E402

MODELS = web_app.APP / "models"


def picture(w, h, mode="RGB", fmt="PNG"):
    buf = io.BytesIO()
    Image.new(mode, (w, h)).save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize("mode,fmt", [("RGB", "JPEG"), ("RGBA", "PNG"), ("L", "PNG"), ("P", "PNG")])
def test_common_pictures_become_rgb(mode, fmt):
    rgb, notes = read_picture(picture(300, 200, mode, fmt))
    assert rgb.shape == (200, 300, 3) and rgb.dtype == np.uint8 and notes == []


def test_large_pictures_are_shrunk_and_say_so():
    rgb, notes = read_picture(picture(MAX_SIDE * 2, 600))
    assert rgb.shape == (300, MAX_SIDE, 3) and notes


@pytest.mark.parametrize("data", [b"", b"not a picture", picture(60, 400)])
def test_unusable_files_are_refused_in_plain_words(data):
    with pytest.raises(PhotoError):
        read_picture(data)


def test_zoomed_in_pictures_are_shrunk_to_the_learned_detail():
    rgb = np.zeros((600, 900, 3), dtype=np.uint8)
    assert to_model_scale(rgb, "")[0].shape == (600, 900, 3)
    assert to_model_scale(rgb, "3")[0].shape == (200, 300, 3)
    assert to_model_scale(rgb, "20")[0].shape == (600, 900, 3)          # never enlarged
    assert min(to_model_scale(rgb, "0.5")[0].shape[:2]) == MIN_SIDE     # never too small to look at
    for bad in ("abc", "-1", "9999"):
        with pytest.raises(PhotoError):
            to_model_scale(rgb, bad)


def test_front_page_is_self_contained():
    html = (web_app.APP / "src" / "web" / "photo.html").read_text(encoding="utf-8")
    assert "https://" not in html and "http://" not in html.replace("http://www.w3.org/2000/svg", "")
    assert "/research" not in html


def study_picture():
    """A 512 x 512 RGB picture cut from the study area."""
    from rltiles.rgb import to_rgb8

    path = web_app.APP / "assets" / "study_area.npz"
    if not path.is_file():
        pytest.skip("study area not joined from its parts")
    with np.load(path) as z:
        rgb = to_rgb8(z["bands"][:, 1024:1536, 1536:2048])
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb.transpose(1, 2, 0))).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def server():
    if not (MODELS / "rgb" / "agent_seed0.pt").is_file():
        pytest.skip("photo models not trained")
    # the front page must work while the research demo is still loading
    demo = SimpleNamespace(ready=False, error=None, stage="loading", t0=time.time(), photos=Photos(MODELS))
    web_app.Handler.demo = demo
    srv = web_app.QuietServer(("127.0.0.1", 0), web_app.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def call(srv, path, data=None):
    req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}{path}", data=data,
                                 method="GET" if data is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_picture_to_percentages(server):
    rng = np.random.default_rng(0)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (330, 450, 3), dtype=np.uint8)).save(buf, format="PNG")
    code, body = call(server, "/api/photo/upload", buf.getvalue())
    assert code == 200
    up = json.loads(body)
    assert (up["width"], up["height"]) == (450, 330)

    q = f"id={up['id']}&find=urban,vegetation,water,bare&policy=dqn&budget=0.25"
    code, body = call(server, f"/api/photo/result?{q}")
    assert code == 200
    r = json.loads(body)
    assert [f["key"] for f in r["found"]] == ["urban", "vegetation", "water", "bare"]
    assert sum(f["share"] for f in r["found"]) + r["other"] == pytest.approx(1.0, abs=0.01)
    assert r["squares_total"] == 6 * 8 and len(r["squares"]) <= r["squares_total"]
    assert all(len(f["zones"]) == 3 and len(f["zones"][0]) == 3 for f in r["found"])

    for path in (f"/photo/image.png?id={up['id']}", f"/photo/overlay.png?{q}"):
        code, body = call(server, path)
        assert code == 200 and Image.open(io.BytesIO(body)).size == (450, 330)


@pytest.mark.parametrize("policy", ["dqn", "greedy"])
def test_policy_and_budget(server, policy):
    code, body = call(server, "/api/photo/upload", study_picture())
    job = json.loads(body)["id"]
    seen = []
    for budget in (0.1, 0.5, 1.0):
        code, body = call(server, f"/api/photo/result?id={job}&find=urban&policy={policy}&budget={budget}")
        assert code == 200
        r = json.loads(body)
        assert r["policy"] == policy and r["squares_total"] == 64
        seen.append(len(r["squares"]))
        assert seen[-1] <= round(budget * 64)
    assert seen == sorted(seen)
    if policy == "greedy":  # greedy never stops early
        assert seen == [6, 32, 64]
    for bad in ("policy=oracle&budget=0.2", f"policy={policy}&budget=7", f"policy={policy}&budget=abc"):
        code, body = call(server, f"/api/photo/result?id={job}&find=urban&{bad}")
        assert code == 400 and json.loads(body)["error"]


@pytest.mark.parametrize("policy", ["dqn", "greedy"])
def test_all_categories_together_still_looks_closer(server, policy):
    """The page's default. Asked as one yes/no question it is true almost everywhere and the agent stopped at once."""
    job = json.loads(call(server, "/api/photo/upload", study_picture())[1])["id"]
    q = f"id={job}&find=urban,vegetation,water,bare&policy={policy}&budget=0.25"
    r = json.loads(call(server, f"/api/photo/result?{q}")[1])
    assert len(r["squares"]) == 16


def test_width_of_the_area_keeps_the_picture_shown_at_full_size(server):
    code, body = call(server, "/api/photo/upload?km=2", picture(800, 600))
    up = json.loads(body)
    assert code == 200 and (up["width"], up["height"]) == (800, 600) and up["notes"]
    r = json.loads(call(server, f"/api/photo/result?id={up['id']}&find=water&policy=greedy&budget=1")[1])
    assert (r["width"], r["height"]) == (200, 150)
    code, body = call(server, f"/photo/image.png?id={up['id']}")
    assert Image.open(io.BytesIO(body)).size == (800, 600)


def test_bad_requests_get_a_readable_message(server):
    for path, data in (("/api/photo/upload", b"hello"), ("/api/photo/result?id=nope&find=urban", None)):
        code, body = call(server, path, data)
        assert code == 400 and json.loads(body)["error"]
    assert call(server, "/api/photo/nothing", b"x")[0] == 404
