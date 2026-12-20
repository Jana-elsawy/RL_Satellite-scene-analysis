"""The web demo's HTTP layer: it must answer straight away (the course rules allow 120 s to start serving),
report 503 while the models are still loading, and refuse bad requests cleanly. No models are loaded here."""
import json
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

web_app = pytest.importorskip("web_app")


@pytest.fixture()
def server():
    demo = SimpleNamespace(ready=False, error=None, stage="loading the models", t0=time.time())
    web_app.Handler.demo = demo
    srv = web_app.QuietServer(("127.0.0.1", 0), web_app.Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv, demo
    srv.shutdown()
    srv.server_close()


def get(srv, path):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}{path}", timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_health_and_page_answer_before_the_models_are_loaded(server):
    srv, _ = server
    code, body = get(srv, "/healthz")
    assert code == 200 and json.loads(body)["ready"] is False
    code, body = get(srv, "/")
    assert code == 200 and b"<title>" in body


def test_data_endpoints_say_503_until_ready(server):
    srv, demo = server
    for path in ("/api/info", "/api/run?budget=0.25", "/layer/base.png"):
        assert get(srv, path)[0] == 503
    code, body = get(srv, "/api/status")
    assert code == 200 and json.loads(body)["stage"] == "loading the models"


def test_unknown_paths_and_traversal_are_404(server):
    srv, demo = server
    assert get(srv, "/nope")[0] == 404
    assert get(srv, "/static/..%2f..%2fREADME.md")[0] == 404
    assert get(srv, "/static/not_there.png")[0] == 404


def test_page_is_self_contained():
    html = (web_app.APP / "src" / "web" / "index.html").read_text(encoding="utf-8")
    assert "http://" not in html.replace("http://127", "") and "https://" not in html  # no CDN, works offline
