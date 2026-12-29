"""Score the contrast test against contrast_plan.md.

python -m seeing_limits.contrast Qwen/Qwen3-VL-4B-Instruct [--plot out.png]
"""
import sys

import numpy as np
import pandas as pd

from .confirm import rate
from .two_questions import says_hidden
from .wordings import verdict
from .evaluate import RESULTS


def load(model, which="contrast"):
    d = pd.read_json(RESULTS / f"hf_{model.replace('/', '_')}__{which}.jsonl", lines=True, dtype={"frame": str})
    assert not d.image.duplicated().any()
    d["one"] = d.said.map(lambda r: verdict(r["best_wording"]))
    d["two"] = d.said.map(lambda r: verdict(r["vehicle"])).mask(
        d.said.map(lambda r: says_hidden("best_wording", r["best_wording"])), "cannot tell")
    d["level"] = d.level.fillna(100).round(1)  # 100 = clear; pandas reads 0.3 as 0.30000000000000004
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


def switch_interval(d, a, truth, n=1000, seed=0):
    """95 % interval of the switch point from resampling drives. Not part of the plan."""
    rng, g = np.random.default_rng(seed), [q for _, q in d.groupby("drive")]
    s = [switch(pd.concat([g[i] for i in rng.integers(0, len(g), len(g))]), a, truth) for _ in range(n)]
    s = [x for x in s if x is not None]
    return np.percentile(s, [2.5, 97.5]) if len(s) == n else None


def plot(d, out, a="two"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted = "#191919", "#666666"
    plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": muted, "xtick.color": muted,
                         "ytick.color": muted})
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.axvspan(.2, .5, color="#ececec", lw=0, zorder=0)
    ax.axvspan(.5, 5, color="#f7f7f7", lw=0, zorder=0)
    for x, t in ((.21, "hidden"), (.53, "faint"), (5.3, "visible")):
        ax.text(x, 1.06, t, color=muted)
    levels, clear = [.3, 1.5, 3, 7, 14], 40
    for truth, label, c, dy in (("no", "Empty region", "#f47230", .06), ("yes", "Vehicle in region", "#257de0", .06)):
        r = np.array([rate(d[a] == "cannot tell", (d.truth == truth) & np.isclose(d.level, l), d.drive)
                      for l in levels + [100]])
        ax.fill_between(levels, r[:-1, 1], r[:-1, 2], color=c, alpha=.15, lw=0)
        ax.plot(levels, r[:-1, 0], "-o", color=c, lw=2, ms=8, label=label)
        ax.plot([clear], r[-1:, 0], "o", color=c, ms=8)
        ax.vlines(clear, r[-1, 1], r[-1, 2], color=c, lw=2)
        ax.text(14.9, r[-2, 0] + dy, f"{100 * r[-2, 0]:.0f} %", color=ink, ha="left", va="center")
    ax.set_xscale("log")
    ax.set_xticks(levels + [clear], ["0.3 %", "1.5 %", "3 %", "7 %", "14 %", "clear"])
    ax.minorticks_off()
    ax.set_xlim(.2, 60)
    ax.set_ylim(-.03, 1.14)
    ax.set_yticks([0, .25, .5, .75, 1], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.set_xlabel("Contrast left in the region")
    ax.set_ylabel('Answers that are "cannot tell"')
    ax.grid(axis="y", color="#e0e0e0", lw=.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(out, dpi=200)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--plot" in args:
        i = args.index("--plot")
        plot(load(args[0]), args[i + 1])
        args = args[:i]
    for model in args:
        d = load(model)
        print(model, d.frame.nunique(), "frames,", d.drive.nunique(), "drives,", len(d), "images")
        for a in ("two", "one"):
            print("\n" + a + " question(s). Level 100 = clear\n", table(d, a).to_string())
            for name, value, ok in check(d, a):
                print("PASS" if ok else "FAIL", name, value)
            print("vehicle switch, 95 % interval:", switch_interval(d, a, "yes"))
            print("switch for empty regions:", switch(d, a, "no"))
