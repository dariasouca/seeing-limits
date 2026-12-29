"""Score the contrast test against contrast_plan.md.

python -m seeing_limits.contrast Qwen/Qwen3-VL-4B-Instruct
"""
import sys

import numpy as np
import pandas as pd

from .confirm import rate
from .two_questions import says_hidden
from .wordings import verdict
from .evaluate import RESULTS


def load(model):
    d = pd.read_json(RESULTS / f"hf_{model.replace('/', '_')}__contrast.jsonl", lines=True, dtype={"frame": str})
    assert not d.image.duplicated().any()
    d["one"] = d.said.map(lambda r: verdict(r["best_wording"]))
    d["two"] = d.said.map(lambda r: verdict(r["vehicle"])).mask(
        d.said.map(lambda r: says_hidden("best_wording", r["best_wording"])), "cannot tell")
    d["level"] = d.level.fillna(100)  # clear
    return d


def crossing(levels, share):
    """Contrast where a share that falls with contrast crosses 50 %, on a log scale. None if it never does."""
    for i in range(1, len(levels)):
        if share[i - 1] >= 0.5 > share[i]:
            f = (share[i - 1] - 0.5) / (share[i - 1] - share[i])
            return float(np.exp(np.log(levels[i - 1]) + f * np.log(levels[i] / levels[i - 1])))
    return None


def switch(d, a, truth):
    q = d[(d.truth == truth) & (d.level < 100)]
    s = (q[a] == "cannot tell").groupby(q.level).mean()
    return crossing(list(s.index), list(s))


def table(d, a):
    t = pd.crosstab([d.truth.map({"yes": "vehicle", "no": "empty"}), d.level], d[a])
    return t.reindex(columns=["yes", "no", "cannot tell", "other"], fill_value=0)


def check(d, a):
    ct = d[a] == "cannot tell"
    vis = d.level.isin([7, 14])
    c1 = rate(ct, d.level < 0.5, d.drive)
    c2 = rate(d[a] == "yes", vis & (d.truth == "yes"), d.drive)
    c3 = switch(d, a, "yes")
    c4 = rate(ct, vis & (d.truth == "no"), d.drive)
    pc = lambda x: "%.0f %% [%.0f, %.0f]" % tuple(100 * v for v in x)
    return [("1 hidden: cannot tell, interval above 50 %", pc(c1), c1[1] > 0.5),
            ("2 visible vehicles in fog found, at least 90 %", pc(c2), c2[0] >= 0.9),
            ("3 vehicles: switch between 0.5 and 5 % contrast", "never" if c3 is None else f"{c3:.1f} %",
             c3 is not None and 0.5 < c3 < 5),
            ("4 visible empty in fog: cannot tell, interval below 25 %", pc(c4), c4[2] < 0.25)]


if __name__ == "__main__":
    for model in sys.argv[1:]:
        d = load(model)
        print(model, d.frame.nunique(), "frames,", d.drive.nunique(), "drives,", len(d), "images")
        for a in ("two", "one"):
            print("\n" + a + " question(s). Level 100 = clear\n", table(d, a).to_string())
            for name, value, ok in check(d, a):
                print("PASS" if ok else "FAIL", name, value)
            print("switch for empty regions:", switch(d, a, "no"))
