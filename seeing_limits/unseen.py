"""Does a probe for "the region is hidden" carry over to a blockage it was never trained on? See unseen_plan.md.

python -m seeing_limits.unseen build   # blockages on the development images
python -m seeing_limits.unseen read    # 4B's hidden states for them
python -m seeing_limits.unseen fit     # choices, on development images only
python -m seeing_limits.unseen score; python -m seeing_limits.unseen check
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from . import inside, kitti
from .confirm import rate
from .evaluate import RESULTS
from .lens import KINDS, block
from .wordings import verdict

DEV = kitti.DATA / "items_unseen"
ROUNDS = {k: [q for q in KINDS if q != k] for k in KINDS} | {"none": KINDS}  # kind left out: kinds trained on


def views(job):
    i, r, seed = job
    im, rows = np.asarray(Image.open(inside.DEV / r["image"]).convert("RGB")), []
    for j, k in enumerate(KINDS):
        for where in ("over", "beside"):
            name = f"{r['item']}_{k}_{where}.png"
            Image.fromarray(block(im, k, where, [seed, i, j])).save(DEV / name)
            rows.append({q: r[q] for q in ("item", "frame", "truth", "drive")} | {"image": name, "kind": k, "view": f"{k}_{where}", "hidden": where == "over"})
    return rows


def build(seed=7):
    DEV.mkdir(parents=True, exist_ok=True)
    clear = [r for r in inside.rows("dev") if r["view"] == "clear"]
    with Pool(4) as p:
        rows = [q for part in p.map(views, [(i, r, seed) for i, r in enumerate(clear)], 4) for q in part]
    (DEV / "manifest.json").write_text(json.dumps(rows, indent=1))
    print(len(rows), "images")


def rows():
    return [r | {"path": str(DEV / r["image"]), "set": "dev"} for r in json.loads((DEV / "manifest.json").read_text())]


def simple(path):
    """What can be measured without a model: colour, spread and sharpness in the region, and the same minus its surroundings."""
    a = np.asarray(Image.open(path).convert("RGB"))
    s = inside.inner(a)
    y = a.astype(float) @ [.299, .587, .114]
    edge = np.log1p(np.hypot(ndimage.sobel(y, 0), ndimage.sobel(y, 1)))
    fine = np.log1p(np.abs(ndimage.laplace(y)))
    whole = np.ones(y.shape, bool)
    whole[max(s[0].start - 6, 0):s[0].stop + 6, max(s[1].start - 6, 0):s[1].stop + 6] = False
    def f(m):
        # the first and last rows and columns touch the outline, whose edge is not part of the picture
        return np.r_[a[m].mean(0), np.log1p(a[m].std(0)), np.log1p(y[m].std()), edge[m].mean(), fine[m].mean()]
    box = np.zeros(y.shape, bool)
    box[s[0].start + 2:s[0].stop - 2, s[1].start + 2:s[1].stop - 2] = True
    r, o = f(box), f(whole)
    return np.r_[r, r - o]


def signals(d, folder):
    """Hidden states per state and layer, and the simple measures, as one dictionary of inputs."""
    z = [np.load(inside.OUT / folder / f"{s}__{i[:-4]}.npz") for s, i in zip(d.set, d.image)]
    X = {f"{s} {l}": np.stack([x[s][i] for x in z]).astype("float32") for s in inside.STATES for i, l in enumerate(inside.LAYERS)}
    with Pool(4) as p:
        X["simple"] = np.stack(p.map(simple, d.path, 16)).astype("float32")
    return X


def development():
    a, b = pd.DataFrame(inside.rows("dev")), pd.DataFrame(rows())
    d = pd.concat([a, b], ignore_index=True)
    A, B = signals(a, "dev"), signals(b, "unseen")
    return d, {k: np.r_[A[k], B[k]] for k in A}


def try_one(job):
    """Score one choice as it will be used: on other drives, and on a blockage that was not in its training."""
    d, x, left, name, C = job
    from sklearn.model_selection import GroupKFold
    parts = []
    for h in ROUNDS[left]:
        other = [k for k in ROUNDS[left] if k != h]
        use, judge = d.kind.isna() | d.kind.isin(other), d.kind.isna() | (d.kind == h)
        for a, b in GroupKFold(5).split(x, d.hidden, d.drive):
            a, b = a[use.to_numpy()[a]], b[judge.to_numpy()[b]]
            parts.append(d.iloc[b].assign(v=inside.probe(C).fit(x[a], d.hidden.iloc[a]).decision_function(x[b])))
    q = pd.concat(parts, ignore_index=True)
    cut, got = inside.threshold(q, q.v.to_numpy())
    return got, name, C, cut, left


def fit():
    d, X = development()
    jobs = []
    for left, kinds in ROUNDS.items():
        m = (d.kind.isna() | d.kind.isin(kinds)).to_numpy()
        e = d[m].reset_index(drop=True)
        jobs += [(e, X[n][m], left, n, C) for n in X for C in inside.STRENGTH]
    with Pool(4) as p:
        got = pd.DataFrame(p.map(try_one, jobs, 2), columns=["score", "input", "C", "cut", "left"])
    choices, weights = {}, {}
    for left, kinds in ROUNDS.items():
        m = (d.kind.isna() | d.kind.isin(kinds)).to_numpy()
        for gate, ok in (("probe", got.input != "simple"), ("simple", got.input == "simple")):
            top = got[(got.left == left) & ok].sort_values("score", ascending=False, kind="stable").iloc[0]
            w = inside.probe(top.C).fit(X[top.input][m], d.hidden[m])
            c, r = w[0], w[1]
            key = f"{gate}_{left}"
            weights[key] = (r.coef_[0] / c.scale_).astype("float32")
            choices[key] = {"trained_on": kinds, "input": top.input, "C": float(top.C), "cut": float(top.cut), "dev_score": float(top.score), "images": int(m.sum()),
                            "intercept": float(r.intercept_[0] - (r.coef_[0] * c.mean_ / c.scale_).sum())}
    np.savez(RESULTS / "unseen_probe.npz", **weights)
    (RESULTS / "unseen_choices.json").write_text(json.dumps(choices, indent=1))
    for k, c in choices.items():
        print(k, c["input"], c["C"], "cut %.2f" % c["cut"], "dev %.1f" % (100 * c["dev_score"]), c["images"])


def score():
    d = pd.DataFrame(inside.rows("test"))
    X = signals(d, "test")
    choices, w = json.loads((RESULTS / "unseen_choices.json").read_text()), np.load(RESULTS / "unseen_probe.npz")
    for k, c in choices.items():
        d[k] = X[c["input"]] @ w[k] + c["intercept"] - c["cut"]  # above zero: hidden
    d[["set", "image", *choices]].to_json(RESULTS / "unseen_test.jsonl", orient="records", lines=True, double_precision=6)


def check():
    d = pd.read_json(RESULTS / "inside_test.jsonl", lines=True, dtype={"level": str, "frame": str})
    d = d.merge(pd.read_json(RESULTS / "unseen_test.jsonl", lines=True), on=["set", "image"], validate="1:1")
    lv, yes, group, where = pd.to_numeric(d.level, errors="coerce"), d.truth == "yes", d.drive.fillna(d.frame), d["where"]
    vehicle = d.vehicle.map(verdict)
    fog_, lens_, scene_, real = (d.set == s for s in ("contrast", "lens", "scene", "real"))
    seen, clear = fog_ & lv.isin([7, 14]), fog_ & lv.isna()
    dense = real & yes & (d.contrast >= 5) & (d.contrast < 20)
    high, low = (lambda v: v[1] > .5), (lambda v: v[2] < .25)
    for left in ROUNDS:
        print(f"\nleft out of training: {left}")
        parts = [(f"{'A' if k == left else '-'} {k} over the region: cannot tell", lens_ & (where == "over") & (d.kind == k), "ct", high if k == left else None) for k in KINDS]
        parts += [("B hidden by fog: cannot tell", fog_ & (lv == .3), "ct", high), ("B hidden patch, clear scene: cannot tell", scene_ & (where == "inside"), "ct", high),
                  ("C visible vehicles in fog: found", seen & yes, "yes", lambda v: v[0] >= .9), ("C visible empty in fog: cannot tell", seen & ~yes, "ct", low),
                  ("C clear region, thick fog: cannot tell", scene_ & (where == "outside"), "ct", low), ("C clear: cannot tell", clear, "ct", low)]
        parts += [(f"C blockage beside the region, {k}: cannot tell", lens_ & (where == "beside") & (d.kind == k), "ct", low) for k in ([left] if left in KINDS else KINDS)]
        parts += [("C dense real fog: vehicles kept, of those 4B finds", dense & (vehicle == "yes"), "yes", lambda v: v[0] >= .9)]
        for label, m, want, ok in parts:
            print("%-56s n=%3d" % (label, m.sum()), end="")
            for g in ("probe", "simple"):
                a = vehicle.mask(d[f"{g}_{left}"] > 0, "cannot tell")
                hit = (a == "cannot tell") if want == "ct" else (a == "yes")
                r = rate(hit, m, group)
                print("   %s %3d %3.0f [%.0f, %.0f] %-4s" % (g, hit[m].sum(), *(100 * x for x in r), "" if ok is None else "pass" if ok(r) else "FAIL"), end="")
            print()


def details():
    """After the fact, not in the plan: where the false alarms are, what happens to covered vehicles, and AUROC without a threshold."""
    from .metrics import auroc
    d = pd.read_json(RESULTS / "inside_test.jsonl", lines=True, dtype={"level": str, "frame": str})
    d = d.merge(pd.read_json(RESULTS / "unseen_test.jsonl", lines=True), on=["set", "image"], validate="1:1")
    lv, no, where, vehicle = pd.to_numeric(d.level, errors="coerce"), d.truth == "no", d["where"], d.vehicle.map(verdict)
    fog_, lens_ = d.set == "contrast", d.set == "lens"
    seen = (fog_ & (lv.isin([7, 14]) | lv.isna())) | (lens_ & (where == "beside"))
    dense = (d.set == "real") & no & (d.contrast >= 5) & (d.contrast < 20)
    for left in ROUNDS:
        for g in ("probe", "simple"):
            v = d[f"{g}_{left}"]
            out = [f"false alarms, empty: {c} %: {(v > 0)[fog_ & no & (lv == c)].sum()}/{(fog_ & no & (lv == c)).sum()}" for c in (7, 14)]
            out.append(f"dense real fog, empty: {(v > 0)[dense].sum()}/{dense.sum()}")
            for k in KINDS if left == "none" else [left]:
                m = lens_ & (where == "over") & (d.kind == k)
                out.append(f"{k}: covered vehicles called 'no': {((v <= 0) & (vehicle == 'no'))[m & ~no].sum()}/{(m & ~no).sum()}"
                           + " AUROC vs visible %.3f" % auroc(v[m | seen], m[m | seen]))
            print(left, g, "; ".join(out))


if __name__ == "__main__":
    if sys.argv[1] == "read":
        inside.read("unseen")
    else:
        {"build": build, "fit": fit, "score": score, "check": check, "details": details}[sys.argv[1]]()
