"""python -m seeing_limits.plot out.png "Label=results/a.jsonl" ["Label=results/b.jsonl"] (max 3)"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import metrics

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = ["#257de0", "#f47230", "#00b894"]


def auroc_curve(d):
    f = d[d.visibility.notna()]
    b = metrics.pd.cut(f.ratio, metrics.EDGES, right=False)
    return metrics.pd.DataFrame({k: {"ratio": g.ratio.median(),
                                     "value": metrics.auroc(g.score, g.truth == "yes")}
                                 for k, g in f.groupby(b, observed=True)}).T


def main(out, specs):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    for (label, path), c in zip((s.split("=", 1) for s in specs), COLORS):
        d = metrics.load(path)
        k = metrics.curve(d)
        lo, hi = metrics.bootstrap(d, lambda q: dict(metrics.curve(q).abstain), n=400)
        a = auroc_curve(d)
        axes[0].fill_between(k.ratio, lo.reindex(k.index), hi.reindex(k.index), color=c, alpha=.15, lw=0)
        axes[0].plot(k.ratio, k.abstain, "-o", color=c, lw=2, ms=6, label=label)
        axes[1].plot(a.ratio, a.value, "-o", color=c, lw=2, ms=6, label=label)
    axes[0].set_title("How often it says it cannot tell", loc="left", color=INK)
    axes[1].set_title("Can it still tell vehicle from empty?  (AUROC, 0.5 = guessing)", loc="left", color=INK)
    axes[1].axhline(0.5, color=MUTED, lw=1, ls=":")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([.125, .25, .5, 1, 2, 4], ["0.125", "0.25", "0.5", "1", "2", "4"])
        ax.minorticks_off()
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("Distance to region ÷ fog visibility")
        ax.axvspan(1.5, 6, color="#f2f2f2", zorder=0, lw=0)
        ax.set_xlim(0.1, 6)
        ax.text(1.6, 1.0, "hidden", color=MUTED, va="top")
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(out, dpi=200)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
