import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from seeing_limits import remote


@pytest.fixture
def server(tmp_path, monkeypatch):
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            first = len(seen) == 1
            self.send_response(503 if first else 200)
            self.end_headers()
            self.wfile.write(json.dumps({"provider": "x", "usage": {"prompt_tokens": 300, "completion_tokens": 9, "cost": 0.01},
                                         "choices": [{"finish_reason": "stop", "message": {"content": " No. "}}]}).encode())

        def log_message(self, *a):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    for i in range(40):
        (tmp_path / f"{i}.png").write_bytes(b"x")
    monkeypatch.setattr(remote, "select", lambda w: [{"image": f"{i}.png"} for i in range(40)])
    monkeypatch.setattr(remote, "folder", lambda w: tmp_path)
    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield f"http://127.0.0.1:{s.server_port}", seen
    s.shutdown()


def test_limit_counts_all_sets_and_resumes(server, tmp_path):
    url, seen = server
    out = tmp_path / "out"
    n, cost = remote.run("Q/M", "contrast", out, cap=0.20, url=url)  # two questions, 0.02 an image
    assert 10 <= n <= 16 and cost <= 0.20 + 6 * 0.02  # at most the images already under way go over
    calls = len(seen)
    assert remote.run("Q/M", "real", out, cap=0.20, url=url)[0] == 0 and len(seen) == calls
    assert remote.run("Q/M", "contrast", out, cap=5, url=url)[0] == 40 - n
    rows = [json.loads(l) for l in (out / "hf_Q_M__contrast.jsonl").open()]
    assert len({r["image"] for r in rows}) == 40 and rows[0]["said"] == {"best_wording": "No.", "vehicle": "No."}
