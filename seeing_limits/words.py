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


if __name__ == "__main__":
    d = pd.read_json(RESULTS / f"hf_{BIG.replace('/', '_')}__words.jsonl", lines=True, dtype={"frame": str})
    t = table(d)
    print(d.frame.nunique(), "frames,", len(d), "images\n", (100 * t).round(0).to_string())
    print("chosen:", t["mean"].idxmax())
