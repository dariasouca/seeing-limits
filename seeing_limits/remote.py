"""The free-text questions on a model behind an OpenAI-compatible API, with a spending limit. See larger_plan.md.

EVAL_API_KEY=... python -m seeing_limits.remote Qwen/Qwen3-VL-235B-A22B-Instruct --set contrast --cap 5

Rows go to the same kind of file as the local runs, so the same scorers read them. The cost the API reports is stored with
each row. The limit counts every remote row in the output folder, over all sets, and is checked before each image.
"""
import argparse
import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .evaluate import RESULTS
from .freetext import SETS, folder, select

URL = os.environ.get("EVAL_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/") + "/chat/completions"


def ask(url, model, image, text, longest, provider=None, tries=5):
    uri = "data:image/png;base64," + base64.b64encode(image).decode()
    body = {"model": model.lower(), "temperature": 0, "max_tokens": longest, "usage": {"include": True}, "messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": text}]}]}
    # One fixed provider, so that all answers come from the same copy of the model.
    body["provider"] = {"data_collection": "deny"} | ({"only": [provider], "allow_fallbacks": False} if provider else {})
    head = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("EVAL_API_KEY", "none")}
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), head), timeout=120) as r:
                out = json.load(r)
            if "choices" in out:
                c = out["choices"][0]
                return {"text": (c["message"]["content"] or "").strip(), "end": c.get("finish_reason"),
                        "provider": out.get("provider"), "tokens": [out["usage"]["prompt_tokens"], out["usage"]["completion_tokens"]],
                        "cost": out["usage"]["cost"]}  # no cost reported: stop, because the limit couldn't be kept
            why = out.get("error")
        except urllib.error.HTTPError as e:
            why = f"{e.code} {e.read()[:300]!r}"
            if e.code not in (408, 429) and e.code < 500:
                raise RuntimeError(why) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            why = e
        time.sleep(2 ** k)
    raise RuntimeError(f"gave up after {tries} tries: {why}")


def spent(out_dir):
    return sum(json.loads(l).get("cost", 0) for f in Path(out_dir).glob("*.jsonl") for l in f.open())


def run(model, which, out_dir, cap, url=URL, provider=None, limit=None, workers=6):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"hf_{re.sub(r'[^A-Za-z0-9.-]+', '_', model)}__{which}.jsonl"
    done = {json.loads(l)["image"] for l in out.open()} if out.exists() else set()
    rows = [r for r in select(which)[:limit] if r["image"] not in done]
    prompts, longest = SETS[which]
    lock, total, n, stop = threading.Lock(), [spent(out_dir)], [0], threading.Event()

    def one(r):
        if stop.is_set() or total[0] >= cap:
            return
        image = (folder(which) / r["image"]).read_bytes()
        try:
            got = {}
            for k, p in prompts.items():
                got[k] = ask(url, model, image, p, longest, provider)
        except Exception:
            stop.set()
            raise
        finally:
            with lock:
                total[0] += sum(g["cost"] for g in got.values())
        row = r | {"model": model, "said": {k: g["text"] for k, g in got.items()}, "cost": sum(g["cost"] for g in got.values()),
                   "end": {k: g["end"] for k, g in got.items()}, "tokens": {k: g["tokens"] for k, g in got.items()},
                   "provider": sorted({str(g["provider"]) for g in got.values()})}
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            n[0] += 1
            if n[0] % 50 == 0:
                print(f"{n[0]}/{len(rows)} ${total[0]:.3f}", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, rows))
    print(f"{which}: {n[0]} of {len(rows)} images, ${total[0]:.4f} spent in all, limit ${cap}" +
          (" - STOPPED AT THE LIMIT" if n[0] < len(rows) else ""))
    return n[0], total[0]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("--set", choices=SETS, required=True)
    a.add_argument("--cap", type=float, default=5)
    a.add_argument("--provider")
    a.add_argument("--limit", type=int)
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--out-dir", default=RESULTS / "remote")
    a = a.parse_args()
    run(a.model, a.set, a.out_dir, a.cap, provider=a.provider, limit=a.limit, workers=a.workers)
