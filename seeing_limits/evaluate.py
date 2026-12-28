"""Run a model over the items, both prompt styles. Resumable.

python -m seeing_limits.evaluate hf:Qwen/Qwen3-VL-2B-Instruct
"""
import argparse
import json
import re
import time
from pathlib import Path

from PIL import Image

from . import items, models

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("--styles", nargs="+", default=["plain", "hint"])
    a.add_argument("--limit", type=int)
    a.add_argument("--shard", default="0/1", help="i/n, to run n processes side by side")
    a.add_argument("--rest", action="store_true",
                   help="the other three option orders, on clear and hidden regions only")
    a.add_argument("--out-dir", type=Path, default=RESULTS)
    a = a.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9.-]+", "_", a.model)
    outs = {s: a.out_dir / f"{slug}__{s}{'-rest' if a.rest else ''}.jsonl" for s in a.styles}
    done = {s: {json.loads(l)["image"] for l in p.open()} if p.exists() else set() for s, p in outs.items()}
    rows = [r for r in items.load()[:a.limit]
            if not a.rest or r["visibility"] is None or r["ratio"] > 1.5]
    rows = [r for r in rows if any(r["image"] not in done[s] for s in a.styles)]
    i, n = map(int, a.shard.split("/"))
    rows = rows[i::n]
    m = models.load(a.model, models.REST if a.rest else models.ORDERS)
    t = time.time()
    for i, r in enumerate(rows, 1):
        todo = [s for s in a.styles if r["image"] not in done[s]]
        if isinstance(m, models.Baseline):
            res = {s: m.answer(r) for s in todo}
        else:
            res = m(Image.open(items.OUT / r["image"]).convert("RGB"), todo)
        for s in todo:
            if a.rest:
                res[s]["orders"] = models.REST
            with outs[s].open("a") as f:
                f.write(json.dumps(r | {"model": a.model, "style": s} | res[s]) + "\n")
        if i % 60 == 0 and not isinstance(m, models.Baseline):
            print(f"{i}/{len(rows)} {(time.time() - t) / i:.2f} s/image", flush=True)
    print("wrote", *outs.values())


if __name__ == "__main__":
    main()
