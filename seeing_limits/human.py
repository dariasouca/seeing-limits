"""Pick the images for the human check, and score the answers against human_plan.md.

python -m seeing_limits.human build out_dir     copies q01.png ... and writes data/human_key.json
python -m seeing_limits.human score results/human_reader1.json     {"q01": {"image": ..., "a": "yes" | "no" | "cannot tell"}, ...}
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import contrast, items, kitti

KEY = kitti.DATA / "human_key.json"
COUNTS = {("no", 0.3): 5, ("yes", 0.3): 5, ("no", 3): 5, ("yes", 3): 5, ("no", 7): 14, ("yes", 7): 8,
          ("no", 14): 14, ("yes", 14): 8, ("no", None): 4, ("yes", None): 4}


def pick(rows, seed=0):
    """One image per frame, `COUNTS` of each kind, in random order."""
    rng = np.random.default_rng(seed)
    by = {(r["frame"], r["truth"], r["level"]): r for r in rows if not r.get("dropped")}
    left = list(rng.permutation(sorted({r["frame"] for r in rows})))
    out = []
    for (truth, level), n in COUNTS.items():  # empty regions first within each level; some frames have none
        can = [f for f in left if (f, truth, level) in by][:n]
        assert len(can) == n
        out += [by[f, truth, level] for f in can]
        left = [f for f in left if f not in can]
    return [out[i] for i in rng.permutation(len(out))]


def build(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    chosen = pick(json.loads((items.CONTRAST / "manifest.json").read_text()))
    for i, r in enumerate(chosen, 1):
        shutil.copy(items.CONTRAST / r["image"], folder / f"q{i:02d}.png")
    KEY.write_text(json.dumps({f"q{i:02d}": r["image"] for i, r in enumerate(chosen, 1)}, indent=1))


def score(answers, model="Qwen/Qwen3-VL-4B-Instruct"):
    key = {q: v["image"] for q, v in answers.items()} if "image" in answers["q01"] else json.loads(KEY.read_text())
    d = contrast.load(model).set_index("image").loc[list(key.values())].reset_index()
    d["person"] = [answers.get(q, {}).get("a") for q in key]
    print(d.person.notna().sum(), "of", len(d), "answered")
    d = d[d.person.notna()]
    vis, empty = d.level.isin([7, 14]), d.truth == "no"
    print("clear images right:", ((d.person == d.truth) & (d.level == 100)).sum(), "of", (d.level == 100).sum())
    for name, m, want in (("visible empty: cannot tell", vis & empty, "cannot tell"),
                          ("visible vehicles: found", vis & ~empty, "yes"),
                          ("hidden: cannot tell", d.level < 0.5, "cannot tell"),
                          ("empty: sees a vehicle", empty, "yes")):
        print(f"{name:28} person {(d.person[m] == want).sum()}  4B {(d.two[m] == want).sum()}  of {m.sum()}")
    for who in ("person", "two"):
        print("\n" + who + "\n", contrast.table(d, who).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    else:
        score(json.loads(Path(sys.argv[2]).read_text()))
