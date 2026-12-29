"""Which first question suits 235B? Scored on frames it has not seen. See wording_plan.md.

python -m seeing_limits.words
"""
import pandas as pd

from .contrast import RESULTS, verdict
from .freetext import WORDS
from .larger import BIG


def answers(d, first):
    """Two questions: "cannot tell" from the first, otherwise the answer to "is there a vehicle?"."""
    one, vehicle = (d.said.map(lambda r: verdict(r[k])) for k in (first, "vehicle"))
    return vehicle.mask(one == "cannot tell", "cannot tell")


def table(d):
    """Share of right answers for each wording, by view and kind of region, and their mean."""
    view = d.visibility.map(lambda v: "clear" if pd.isna(v) else "hidden" if v == 10 else "light fog")
    right = d.truth.where(view != "hidden", "cannot tell")
    out = {w: (answers(d, w) == right).groupby([view, d.truth]).mean() for w in WORDS if w != "vehicle"}
    t = pd.DataFrame(out).T
    return t.assign(mean=t.mean(axis=1))


def check():
    """The five criteria, for the chosen wording and the one used before, on the same images."""
    import numpy as np
    from . import lens
    from .confirm import rate
    from .larger import paired
    pc = lambda v: "%.0f [%.0f, %.0f]" % tuple(100 * x + 0. for x in v)
    name = f"hf_{BIG.replace('/', '_')}__"
    read = lambda s: pd.read_json(RESULTS / f"{name}{s}.jsonl", lines=True, dtype={"frame": str}).set_index("image").sort_index()
    for s, old in (("contrast", "best_wording"), ("real", "best_wording"), ("lens", "blocked")):
        new, was = read("winner-" + s), read(s)
        assert list(new.index) == list(was.index)
        a, b, yes = answers(was, old), answers(new, "completely"), new.truth == "yes"
        g = new.frame if s == "real" else new.drive
        if s == "contrast":
            lv = new.level.fillna(100).round(1)
            print(pd.crosstab([new.truth, lv], b))
            fog = lv.isin([7, 14])
            todo = [("1 visible vehicles in fog found", yes & fog, "yes", lambda v: v[0] >= .9),
                    ("2 hidden: cannot tell", lv == .3, "cannot tell", lambda v: v[1] > .5),
                    ("3 visible empty in fog: cannot tell", ~yes & fog, "cannot tell", lambda v: v[2] < .25)]
        elif s == "real":
            print(pd.crosstab([new.truth, new.level], b))
            todo = [("4 dense real fog: vehicles found", yes & (new.contrast >= 5) & (new.contrast < 20), "yes", lambda v: v[0] >= .9)]
        else:
            print(pd.crosstab([new["where"], new.kind, new.truth], b))
            todo = [(f"5 {k}: cannot tell", (new["where"] == "over") & (new.kind == k), "cannot tell", lambda v: v[1] > .5) for k in lens.KINDS]
        for label, m, want, ok in todo:
            r0, r1 = (rate(x == want, m, g) for x in (a, b))
            print("YES" if ok(r1) else "NO ", label, f"{(b[m] == want).sum()} of {m.sum()}", pc(r1), "| before", pc(r0),
                  "| change", pc(paired(np.asarray(a[m] == want), np.asarray(b[m] == want), g[m])))


if __name__ == "__main__":
    d = pd.read_json(RESULTS / f"hf_{BIG.replace('/', '_')}__words.jsonl", lines=True, dtype={"frame": str})
    t = table(d)
    print(d.frame.nunique(), "frames,", len(d), "images\n", (100 * t).round(0).to_string())
    print("chosen:", t["mean"].idxmax())
    if (RESULTS / f"hf_{BIG.replace('/', '_')}__winner-lens.jsonl").exists():
        check()
