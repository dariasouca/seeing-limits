"""Answers per single option order, before averaging. Shows what the average hides."""
import sys

import pandas as pd

from . import metrics, models


def table(path):
    d = metrics.load(path)
    rows = [dict(zone=r.zone, truth=r.truth, order="/".join(o), pick=p)
            for r in d.itertuples() for o, p in zip(models.ORDERS, r.picks)]
    t = pd.DataFrame(rows)
    return pd.crosstab([t.zone, t.truth, t.order], t.pick, normalize="index").round(2)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, table(p), sep="\n")
