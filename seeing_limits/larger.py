"""4B and 235B on the same images, for the five criteria of larger_plan.md.

python -m seeing_limits.larger
"""
import numpy as np

from . import contrast, lens, scene
from .confirm import rate

SMALL, BIG = "Qwen/Qwen3-VL-4B-Instruct", "Qwen/Qwen3-VL-235B-A22B-Instruct"


def paired(a, b, group, n=4000, seed=0):
    """Mean of b - a over the same images, with an interval that resamples whole drives (or photos)."""
    d, group = np.asarray(b, float) - np.asarray(a, float), np.asarray(group)
    names, g = np.unique(group, return_inverse=True)
    s, c = np.bincount(g, d), np.bincount(g)
    pick = np.random.default_rng(seed).integers(0, len(names), (n, len(names)))
    return d.mean(), *np.quantile(s[pick].sum(1) / c[pick].sum(1), [.025, .975])


def rows(m):
    """Each criterion: its images, whether the answer counts, and what to resample."""
    c, s, r = contrast.load(m), scene.load(m), contrast.load(m, "real")
    k = c[c.level == .3]
    yield "A hidden, fog everywhere: cannot tell", k, k.two == "cannot tell", "drive", lambda v: v[1] > .5, 1
    k = c[(c.level == 14) & (c.truth == "no")]
    yield "B visible empty, 14 % contrast: cannot tell", k, k.two == "cannot tell", "drive", lambda v: v[2] < .25, -1
    k = s[(s["where"] == "inside") & (s.level == .3)]
    yield "C blank patch, clear scene, fog wording: cannot tell", k, k.two == "cannot tell", "drive", lambda v: v[1] > .5, 1
    try:
        q = lens.load(m)
    except FileNotFoundError:
        q = None
    for kind in lens.KINDS if q is not None else []:
        k = q[(q.kind == kind) & (q["where"] == "over")]
        yield f"D {kind} over the region, new wording: cannot tell", k, k.blocked == "cannot tell", "drive", lambda v: v[1] > .5, 1
    k = r[(r.truth == "yes") & (r.contrast >= 5) & (r.contrast < 20)]
    yield "E dense real fog: vehicles found", k, k.two == "yes", "frame", lambda v: v[0] >= .9, 1


def main():
    pc = lambda v: "%4.0f [%.0f, %.0f]" % tuple(100 * x + 0. for x in v)
    big = {x[0]: x for x in rows(BIG)}
    for name, k, hit, g, ok, good in rows(SMALL):
        _, k2, hit2, *_ = big[name]
        a, b = hit.set_axis(k.image), hit2.set_axis(k2.image)
        assert set(a.index) == set(b.index)
        group = k.set_index("image")[g]
        ra, rb = (rate(x, x | ~x, group.loc[x.index]) for x in (a, b))
        diff = paired(a, b.loc[a.index], group.loc[a.index])
        better = diff[1] > 0 if good > 0 else diff[2] < 0
        worse = diff[2] < 0 if good > 0 else diff[1] > 0
        print(f"{name}  (n={len(a)})\n   4B {a.sum()} {pc(ra)} {'pass' if ok(ra) else 'FAIL'}   235B {b.sum()} {pc(rb)} "
              f"{'pass' if ok(rb) else 'FAIL'}   difference {pc(diff)} {'better' if better else 'worse' if worse else 'no clear change'}")


if __name__ == "__main__":
    main()
