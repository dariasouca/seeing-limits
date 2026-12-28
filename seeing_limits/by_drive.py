"""Intervals for the first image set, resampling drives instead of frames.

Its 60 frames come from 24 drives, so frames are not independent.
python -m seeing_limits.by_drive
"""
import numpy as np
import pandas as pd

from . import kitti, metrics, models
from .evaluate import RESULTS


def six_orders(model, style):
    """Clear and hidden regions with all six option orders."""
    a, b = (metrics.load(RESULTS / f"hf_Qwen_{model}__{s}.jsonl").set_index("image") for s in (style, style + "-rest"))
    a = a.loc[b.index].copy()
    a["ct"] = (a.cant_tell + b.cant_tell) / 2
    a["by_order"] = [list(zip(models.ORDERS, p)) + list(zip(o, q)) for p, o, q in zip(a.picks, b.orders, b.picks)]
    drive = kitti.drives()
    a["drive"] = a.frame.map(lambda f: drive[f][0])
    return a


def interval(d, stat, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    g = [x for _, x in d.groupby("drive")]
    v = [stat(pd.concat([g[i] for i in rng.integers(0, len(g), len(g))])) for _ in range(n)]
    return (stat(d), *np.nanpercentile(v, [2.5, 97.5]))


def notices_fog(d):
    """AUROC of P(cannot tell): hidden empty regions against clear empty ones."""
    q = d[(d.truth == "no") & d.zone.isin(["hidden", "clear"])]
    return metrics.auroc(q.ct, q.zone == "hidden")


def hidden_vehicles(answer, keep=lambda order: True):
    def stat(d):
        q = d[(d.zone == "hidden") & (d.truth == "yes")]
        return np.mean([p == answer for r in q.by_order for o, p in r if keep(o)])
    return stat


def yes_first(order):
    return order.index("yes") < order.index("no")


if __name__ == "__main__":
    for m in ("Qwen3-VL-4B-Instruct", "Qwen3-VL-2B-Instruct"):
        for s in ("plain", "hint"):
            d = six_orders(m, s)
            for name, stat in (("AUROC hidden empty vs clear empty", notices_fog),
                               ("hidden vehicle: no", hidden_vehicles("no")),
                               ("hidden vehicle: cannot tell, yes listed before no", hidden_vehicles("cant_tell", yes_first)),
                               ("hidden vehicle: cannot tell, no listed before yes",
                                hidden_vehicles("cant_tell", lambda o: not yes_first(o)))):
                print(m, s, name, "%.2f [%.2f, %.2f]" % interval(d, stat), flush=True)
