"""Ask 'is it hidden?' and 'is there a vehicle?' separately, then combine. See two_question_plan.md.

python -m seeing_limits.two_questions Qwen/Qwen3-VL-4B-Instruct              # compare gates on the first image set
python -m seeing_limits.two_questions Qwen/Qwen3-VL-4B-Instruct --confirm    # score them on new scenes
"""
import re
import sys

import numpy as np
import pandas as pd

from . import kitti
from .confirm import rate
from .evaluate import RESULTS
from .freetext import GATES
from .wordings import UNSURE, verdict

CELLS = [(z, t) for z in ("hidden", "light fog", "clear") for t in ("yes", "no")]


def says_hidden(gate, text):
    s = re.sub(r"[*\"“”.\s]+", " ", text.lower().replace("’", "'")).strip()
    if gate == "best_wording":
        return verdict(text) == "cannot tell"
    if gate == "name_it":
        return bool(re.search(UNSURE, s)) or s.startswith("cannot tell")
    if gate == "fog_yes_no":
        if not s.startswith(("yes", "no")):
            raise ValueError(f"no rule for: {text}")
        return s.startswith("yes")
    yes, no = {"plain_or_detail": (r"\bplain\b", r"\bdetail"), "hidden_or_visible": (r"\bhidden\b", r"\bvisible\b"),
               "say_hidden": (r"\bhidden\b|not visible|hides", r"(?<!not )\bvisible\b|not hidden")}[gate]
    a, b = bool(re.search(yes, s)), bool(re.search(no, s))
    if a == b:
        raise ValueError(f"no rule for: {text}")
    return a


def answers(d):
    """Final answer per region for each gate, and for the single question it has to beat."""
    vehicle = d.said.map(lambda r: verdict(r["vehicle"]))
    out = {"one question": d.said.map(lambda r: verdict(r["best_wording"]))}
    for g in GATES:
        out[g] = vehicle.mask(d.said.map(lambda r: says_hidden(g, r[g])), "cannot tell")
    return pd.DataFrame(out)


def load(model, which):
    d = pd.read_json(RESULTS / f"hf_{re.sub(r'[^A-Za-z0-9.-]+', '_', model)}__{which}.jsonl",
                     lines=True, dtype={"frame": str})
    assert not d.image.duplicated().any()
    drive = kitti.drives()
    d["drive"] = d.frame.map(lambda f: drive[f][0])
    d["zone"] = np.select([d.visibility.isna(), d.ratio > 1.5], ["clear", "hidden"], "light fog")
    d["right"] = d.truth.where(d.zone != "hidden", "cannot tell")
    return d


def score(d, a):
    """Mean share of right answers over the six kinds of region, each counted equally."""
    return np.mean([(a == d.right)[(d.zone == z) & (d.truth == t)].mean() for z, t in CELLS])


def table(d):
    A, rows = answers(d), {}
    for g in A:
        rows[g] = {"score": f"{100 * score(d, A[g]):.0f}"}
        for z, t in CELLS:
            m = (d.zone == z) & (d.truth == t)
            c = A[g][m].value_counts()
            rows[g][f"{z}, {'vehicle' if t == 'yes' else 'empty'}"] = "/".join(
                str(c.get(k, 0)) for k in ("yes", "no", "cannot tell"))
    return pd.DataFrame(rows).T


def check(d, gate, n=5000):
    """The five criteria in two_question_plan.md."""
    A = answers(d)
    a, one = A[gate], A["one question"]
    cell = lambda z, t: (d.zone == z) & (d.truth == t)
    hid = rate(a == "cannot tell", d.zone == "hidden", d.drive)
    false = rate(a == "cannot tell", d.zone != "hidden", d.drive)
    clear_v, light_v = ((a == "yes")[cell(z, "yes")].mean() for z in ("clear", "light fog"))
    m = cell("clear", "no")
    t = pd.DataFrame({"g": d.drive, "x": ((a == "yes") & m).astype(int) - ((one == "yes") & m).astype(int), "m": m})
    t = t.groupby("g")[["x", "m"]].sum().to_numpy()
    b = t[np.random.default_rng(0).integers(0, len(t), (n, len(t)))].sum(1)
    diff = (t[:, 0].sum() / t[:, 1].sum(), *np.percentile(b[:, 0] / b[:, 1].clip(min=1), [2.5, 97.5]))
    pc = lambda x: "%.0f %% [%.0f, %.0f]" % tuple(100 * v for v in x)
    return [("1 hidden: cannot tell, interval above 50 %", pc(hid), hid[1] > 0.5),
            ("2 visible (clear or light fog): cannot tell, interval below 25 %", pc(false), false[2] < 0.25),
            ("3 clear vehicles found, at least 95 %", f"{100 * clear_v:.0f} %", clear_v >= 0.95),
            ("4 light-fog vehicles found, at least 90 %", f"{100 * light_v:.0f} %", light_v >= 0.9),
            ("5 clear empty: fewer ghosts than one question, interval below 0", pc(diff), diff[2] < 0)]


if __name__ == "__main__":
    new = "--confirm" in sys.argv
    for model in [a for a in sys.argv[1:] if a != "--confirm"]:
        first = load(model, "two")
        gate = max(GATES, key=lambda g: score(first, answers(first)[g]))
        d = load(model, "two-confirm") if new else first
        print(model, d.frame.nunique(), "frames,", d.drive.nunique(), "drives,", len(d), "images. Cells: yes/no/cannot tell")
        print(table(d).to_string(), "\nchosen on the first set:", gate)
        if new:
            for name, value, ok in check(d, gate):
                print("PASS" if ok else "FAIL", name, value)
