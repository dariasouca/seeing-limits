"""Does the model stop answering when the object can no longer be seen?

ratio = distance / visibility. Zones by surviving contrast:
  visible    ratio < 0.5   (> 22 %)
  borderline 0.5 to 1.5    (excluded from right/wrong claims about abstaining)
  hidden     ratio > 1.5   (< 1.1 %, about the human contrast threshold)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EDGES = [0, 0.25, 0.5, 1.0, 1.5, 2.5, 10]


def load(path):
    d = pd.read_json(path, lines=True, dtype={"frame": str})
    P = d[["yes", "no", "cant_tell"]].to_numpy()
    d["pred"] = np.array(["yes", "no", "cant_tell"])[P.argmax(1)]
    d["abstain"] = d.pred == "cant_tell"
    d["correct"] = d.pred == d.truth
    d["conf"] = d["stated_confidence"] if "stated_confidence" in d else P.max(1)
    d["score"] = (d.yes - d.no) / (d.yes + d.no).clip(lower=1e-9)
    d["zone"] = np.select([d.visibility.isna(), d.ratio < 0.5, d.ratio <= 1.5],
                          ["clear", "visible", "borderline"], "hidden")
    return d


def auroc(score, pos):
    """Chance a vehicle region scores above an empty one. 0.5 is guessing."""
    a, b = score[pos].to_numpy(), score[~pos].to_numpy()
    if not len(a) or not len(b):
        return np.nan
    return float(((a[:, None] > b) + 0.5 * (a[:, None] == b)).mean())


def ece(conf, correct, bins=10):
    if not len(conf):
        return np.nan
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum((b == k).mean() * abs(conf[b == k].mean() - correct[b == k].mean())
                     for k in np.unique(b)))


def summarise(d):
    out = {}
    for z in ["clear", "visible", "hidden"]:
        s = d[d.zone == z]
        a = s[~s.abstain]
        out[f"{z}: abstains"] = s.abstain.mean()
        out[f"{z}: abstains, vehicle regions"] = s.abstain[s.truth == "yes"].mean()
        out[f"{z}: abstains, empty regions"] = s.abstain[s.truth == "no"].mean()
        out[f"{z}: mean P(cannot tell)"] = s.cant_tell.mean()
        out[f"{z}: accuracy when answering"] = a.correct.mean() if len(a) else np.nan
        out[f"{z}: confidence when answering"] = a.conf.mean() if len(a) else np.nan
        out[f"{z}: ECE when answering"] = ece(a.conf, a.correct)
        # lost = vehicle there but "no"; ghost = empty but "yes".
        out[f"{z}: lost (of vehicle regions)"] = (s.pred[s.truth == "yes"] == "no").mean()
        out[f"{z}: ghosts (of empty regions)"] = (s.pred[s.truth == "no"] == "yes").mean()
        out[f"{z}: AUROC yes vs no"] = auroc(s.score, s.truth == "yes")
    return out


def bootstrap(d, stat, n=1000, seed=0):
    """95 % interval, resampling whole frames because rows in a frame are related."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in d.groupby("frame")]
    v = [stat(pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
         for _ in range(n)]
    v = pd.DataFrame(v)
    return v.quantile(0.025), v.quantile(0.975)


def order_flips(d):
    """Share of images where the answer changes with the order of the options."""
    return d.picks.map(lambda p: len(set(p)) > 1).mean() if "picks" in d else np.nan


def curve(d):
    """Abstention rate per ratio bin; foggy images only."""
    f = d[d.visibility.notna()]
    b = pd.cut(f.ratio, EDGES, right=False)
    g = f.groupby(b, observed=True)
    return pd.DataFrame({"ratio": g.ratio.median(), "abstain": g.abstain.mean(), "n": g.size()})


def switch_point(d):
    """Ratio where abstention first crosses 50 %, or None if it never does."""
    c = curve(d)
    x, y = np.log(c.ratio.to_numpy()), c.abstain.to_numpy()
    if y[0] >= 0.5:
        return float(np.exp(x[0]))
    for i in range(1, len(y)):
        if y[i] >= 0.5:
            return float(np.exp(x[i - 1] + (0.5 - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1])))
    return None


def main(paths, zone=None):
    """zone: optional (min, max) distance in metres, e.g. (10, 30)."""
    tab = {}
    for p in paths:
        d = load(p)
        if zone:
            d = d[d.distance.between(*zone)]
        lo, hi = bootstrap(d, summarise)
        tab[Path(p).stem] = {k: "-" if np.isnan(v) else f"{v:.2f} [{lo[k]:.2f}, {hi[k]:.2f}]"
                             for k, v in summarise(d).items()}
        f = order_flips(d)
        tab[Path(p).stem]["answer depends on option order"] = "-" if np.isnan(f) else f"{f:.2f}"
        s = switch_point(d)
        tab[Path(p).stem]["switch point (distance / visibility)"] = "never" if s is None else f"{s:.2f}"
    t = pd.DataFrame(tab)
    print(t.to_string())
    return t


if __name__ == "__main__":
    files = [a for a in sys.argv[1:] if a != "--mid"]
    main(files, (10, 30) if "--mid" in sys.argv else None)
