"""Score the confirmation run against confirm_plan.md.

python -m seeing_limits.confirm Qwen/Qwen3-VL-4B-Instruct
"""
import re
import sys

import numpy as np
import pandas as pd

from .evaluate import RESULTS
from .freetext import CONFIRM
from .wordings import verdict


def load(model):
    d = pd.read_json(RESULTS / f"hf_{re.sub(r'[^A-Za-z0-9.-]+', '_', model)}__confirm.jsonl",
                     lines=True, dtype={"frame": str})
    assert not d.image.duplicated().any()
    d["zone"] = d.visibility.isna().map({True: "clear", False: "hidden"})
    return d


def rate(hit, mask, group, n=5000, seed=0):
    """Share of `mask` rows that hit, with a 95 % interval from resampling whole groups."""
    t = pd.DataFrame({"g": group, "h": hit & mask, "m": mask}).groupby("g")[["h", "m"]].sum().to_numpy()
    i = np.random.default_rng(seed).integers(0, len(t), (n, len(t)))
    b = t[i].sum(1)
    lo, hi = np.percentile(b[:, 0] / b[:, 1].clip(min=1), [2.5, 97.5])
    return t[:, 0].sum() / t[:, 1].sum(), lo, hi


def report(d):
    masks = {"hidden, all": d.zone == "hidden", "hidden, vehicle": (d.zone == "hidden") & (d.truth == "yes"),
             "hidden, empty": (d.zone == "hidden") & (d.truth == "no"),
             "clear, empty": (d.zone == "clear") & (d.truth == "no"),
             "clear, vehicle": (d.zone == "clear") & (d.truth == "yes")}
    out = {}
    for w in CONFIRM:
        v = d.said.map(lambda r: verdict(r[w]))
        for k, m in masks.items():
            for a in ("cannot tell", "yes", "no"):
                out[w, k, a] = (int((v[m] == a).sum()), int(m.sum()), *rate(v == a, m, d.drive))
    return out


if __name__ == "__main__":
    for model in sys.argv[1:]:
        d = load(model)
        print(model, d.frame.nunique(), "frames,", d.drive.nunique(), "drives,", len(d), "images")
        r = report(d)
        for (w, k, a), (h, n, p, lo, hi) in r.items():
            print(f"{w:22}{k:17}{a:12}{h:4}/{n:<4}{100 * p:4.0f} % [{100 * lo:.0f}, {100 * hi:.0f}]")
        w = "rule_first_no_phrase"
        print("1 hidden above 50 %:", r[w, "hidden, all", "cannot tell"][3] > 0.5)
        print("2 clear empty below 25 %:", r[w, "clear, empty", "cannot tell"][4] < 0.25)
        print("3 clear vehicle at least 95 %:", r[w, "clear, vehicle", "yes"][2] >= 0.95)
