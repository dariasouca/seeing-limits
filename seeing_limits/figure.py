"""Does "cannot tell" follow visibility, or just the absence of a visible vehicle?

python -m seeing_limits.figure out.png results/<model>__plain.jsonl results/<model>__hint.jsonl
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import metrics

INK, MUTED = "#191919", "#666666"
X0 = 0.07  # where clear images are drawn on the log axis


def votes(d):
    """Share of the three option orders that picked 'cannot tell'; no averaging artefact."""
    return d.assign(vote=d.picks.map(lambda p: np.mean([k == "cant_tell" for k in p])))


def line(d):
    b = pd.cut(d.ratio.where(d.visibility.notna()), metrics.EDGES, right=False)
    out = {"clear": (X0, d.vote[d.visibility.isna()].mean())}
    out |= {str(k): (g.ratio.median(), g.vote.mean()) for k, g in d.groupby(b, observed=True)}
    return pd.DataFrame(out, index=["x", "y"]).T


def main(out, paths):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, len(paths), figsize=(11, 4.8), sharey=True)
    for ax, p in zip(axes, paths):
        d = votes(metrics.load(p))
        for truth, label, c in (("yes", "Vehicle in region", "#257de0"), ("no", "Empty region", "#f47230")):
            s = d[d.truth == truth]
            k = line(s)
            lo, hi = metrics.bootstrap(s, lambda q: dict(line(q).y), n=300)
            ax.fill_between(k.x[1:], lo.reindex(k.index)[1:], hi.reindex(k.index)[1:], color=c, alpha=.15, lw=0)
            ax.plot(k.x[1:], k.y[1:], "-o", color=c, lw=2, ms=7, label=label)
            ax.plot(k.x[:1], k.y[:1], "o", color=c, ms=7)
            ax.errorbar(k.x[:1], k.y[:1], yerr=[[k.y["clear"] - lo["clear"]], [hi["clear"] - k.y["clear"]]],
                        color=c, lw=2)
        ax.axvspan(1.5, 6, color="#f2f2f2", zorder=0, lw=0)
        ax.text(1.6, 1.07, "hidden", color=MUTED)
        ax.set_xscale("log")
        ax.set_xticks([X0, .125, .25, .5, 1, 2, 4], ["clear", "0.125", "0.25", "0.5", "1", "2", "4"])
        ax.minorticks_off()
        ax.set_xlim(.055, 6)
        ax.set_ylim(-.03, 1.14)
        ax.set_yticks([0, .25, .5, .75, 1], ["0 %", "25 %", "50 %", "75 %", "100 %"])
        ax.set_xlabel("Distance to region ÷ fog visibility")
        ax.set_title("Neutral prompt" if "plain" in p else "Told to say so if fog hides it", loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel('Answers that are "cannot tell"')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(out, dpi=200)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
