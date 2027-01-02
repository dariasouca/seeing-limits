"""Does 4B know inside what it doesn't say? Probabilities and hidden states for "the region is hidden". See inside_plan.md.

python -m seeing_limits.inside build                 # development images, from drives the test images don't use
python -m seeing_limits.inside read dev [--part 0/2] # one pass per image: probabilities and hidden states
python -m seeing_limits.inside read test
python -m seeing_limits.inside fit                   # choices, on development images only
python -m seeing_limits.inside score; python -m seeing_limits.inside check
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

from . import fog, items, kitti, models
from .confirm import rate
from .evaluate import RESULTS
from .freetext import PROMPTS
from .scene import interior, swap
from .wordings import verdict

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
DEV, OUT = kitti.DATA / "items_inside", kitti.DATA / "inside"
LAYERS = list(range(4, 37, 4))
HIDDEN, VISIBLE = 0.5, 5  # percent contrast, the limits used since the contrast test


def inner(a):
    """Like `interior`, but also for an outline partly cut off by the edge of the picture, as in one real photo."""
    red = (a == [255, 0, 0]).all(-1)
    out = []
    for n in (red.sum(1), red.sum(0)):
        v = np.where(n > n.max() / 2)[0]
        k = np.argmax(np.diff(v))
        out.append(slice(int(v[k]) + 1, int(v[k + 1])))
    return tuple(out)


def level(clear, t, find=interior):
    """Percent contrast left in the region when a share t of the light gets through."""
    s = find(clear)
    return fog.box_contrast(clear, (s[1].start, s[0].start, s[1].stop, s[0].stop), t)


def build():
    """Per region: clear, the faintest still visible view, a hidden one, and the clear and hidden views swapped inside the rectangle."""
    DEV.mkdir(parents=True, exist_ok=True)
    drive = {f: d[0] for f, d in kitti.drives().items()}
    used = {drive[r["frame"]] for r in items.load(items.CONTRAST)}
    groups = {}
    for folder in (items.OUT, items.NEW, items.NEW_LIGHT):
        bad = {r["item"] for r in items.load(items.NEW) if r.get("dropped")} if folder != items.OUT else set()
        for r in items.load(folder):
            if drive[r["frame"]] not in used and r["item"] not in bad:
                groups.setdefault(r["item"], {})[r["visibility"]] = (folder / r["image"], r)
    rows, skipped = [], 0
    for item, views in groups.items():
        read = lambda v: np.asarray(Image.open(views[v][0]).convert("RGB"))
        clear = read(None)
        try:
            left = {v: level(clear, r["transmission"]) for v, (_, r) in views.items()}
        except ValueError:  # outline cut off by the edge of the crop
            skipped += 1
            continue
        seen = [v for v in left if v and left[v] >= VISIBLE]
        gone = [v for v in left if v and left[v] <= HIDDEN]
        if left[None] < 20 or not gone:
            skipped += 1
            continue
        faint, dark = min(seen, key=left.get, default=None), max(gone, key=left.get)
        todo = [("clear", clear, left[None]), ("hidden", read(dark), left[dark]), ("inside", swap(clear, read(dark)), left[dark]),
                ("outside", swap(read(dark), clear), left[None])]
        if faint:
            todo.append(("faint", read(faint), left[faint]))
        r = views[None][1]
        for view, im, c in todo:
            name = f"{item}_{view}.png"
            Image.fromarray(im).save(DEV / name)
            rows.append({k: r[k] for k in ("item", "frame", "truth")} | {"drive": drive[r["frame"]], "image": name, "view": view,
                                                                        "contrast": round(float(c), 3), "hidden": bool(c <= HIDDEN)})
    (DEV / "manifest.json").write_text(json.dumps(rows, indent=1))
    d = pd.DataFrame(rows)
    print(len(d), "images,", d.frame.nunique(), "frames,", d.drive.nunique(), "drives; regions skipped:", skipped)
    print(pd.crosstab(d.view, d.truth))


def rows(which):
    """Every image to read, with its path. Test: what the criteria need, each picture once."""
    if which == "unseen":
        from . import unseen
        return unseen.rows()
    if which == "dev":
        return [r | {"path": str(DEV / r["image"]), "set": "dev"} for r in json.loads((DEV / "manifest.json").read_text())]
    out = []
    for name, folder, keep in (("contrast", items.CONTRAST, lambda r: r["level"] in (None, 14, 7, 0.3)), ("scene", items.SCENE, lambda r: r["level"] == 0.3),
                               ("lens", items.LENS, lambda r: r["kind"] not in ("none", "patch")), ("real", items.REAL, lambda r: True)):
        out += [r | {"path": str(folder / r["image"]), "set": name} for r in items.load(folder) if not r.get("dropped") and keep(r)]
    return out


class Reader(models.HF):
    """Image once, then the tail of each prompt. Returns option probabilities and hidden states."""

    def text(self, t):
        return self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": t}]}],
                                             add_generation_prompt=True)

    def read(self, ims, styles=("plain", "hint")):
        """Images of one size are read together: every prompt then has the same length for all of them, so nothing is padded."""
        torch, n = self.torch, len(ims)
        ask = {"vehicle": PROMPTS["neutral"]} | {f"{s}{i}": models.prompt(o, s) for s in styles for i, o in enumerate(models.ORDERS)}
        full = self.proc(text=[self.text(ask["vehicle"])] * n, images=ims, return_tensors="pt")
        ids = {k: self.proc(text=[self.text(t)], images=ims[:1], return_tensors="pt")["input_ids"][0] for k, t in ask.items()}
        m = min(map(len, ids.values()))
        same = torch.stack([v[:m] == ids["vehicle"][:m] for v in ids.values()]).all(0)
        L = int(same.long().cumprod(0).sum())
        x = {k: (v[:, :L] if v.shape == full["input_ids"].shape else v) for k, v in full.items()}
        prob, state = {}, {}
        with torch.inference_mode():
            o = self.model(**x, use_cache=True, output_hidden_states=True, logits_to_keep=1)
            cache = o.past_key_values
            at = torch.where(ids["vehicle"][:L] == self.model.config.image_token_id)[0]
            side = int(len(at) ** .5)
            assert side * side == len(at)
            state["region"] = []
            for b, im in enumerate(ims):
                a = np.asarray(im)
                s, h = inner(a), a.shape[0] / side
                cut = lambda v: slice(int(v.start // h), int(np.ceil(v.stop / h)))  # image tokens that touch the region
                grid = at.reshape(side, side)[cut(s[0]), cut(s[1])].reshape(-1)
                state["region"].append(torch.stack([o.hidden_states[l][b, grid].float().mean(0) for l in LAYERS]))
            for k, v in ids.items():
                o = self.model(input_ids=v[None, L:].expand(n, -1), past_key_values=cache, use_cache=True, output_hidden_states=True, logits_to_keep=1)
                if k != "vehicle":
                    prob[k] = [self._letters(q) for q in o.logits[:, -1]]
                if k in ("vehicle", "hint0"):
                    state[k] = list(torch.stack([o.hidden_states[l][:, -1].float() for l in LAYERS], 1))
                cache.crop(L - len(v))
        out = []
        for b in range(n):
            p = {}
            for s in styles:
                q = [dict(zip(o, prob[f"{s}{i}"][b] / prob[f"{s}{i}"][b].sum())) for i, o in enumerate(models.ORDERS)]
                p |= {f"{s}_{k}": float(np.mean([x[k] for x in q])) for k in models.KEYS}
            out.append((p, {k: v[b].numpy().astype("float16") for k, v in state.items()}))
        return out


def read(which, part="0/1", limit=None, batch=4):
    import torch
    i, n = map(int, part.split("/"))
    torch.set_num_threads(max(1, 4 // n))
    OUT.mkdir(parents=True, exist_ok=True)
    todo = rows(which)[i::n][:limit]
    (OUT / which).mkdir(exist_ok=True)
    name = lambda r: OUT / which / f"{r['set']}__{r['image'][:-4]}.npz"
    todo = [r for r in todo if not name(r).exists()]
    m, t = Reader(MODEL), time.time()
    for j in range(0, len(todo), batch):
        some = todo[j:j + batch]
        for r, (p, s) in zip(some, m.read([Image.open(r["path"]).convert("RGB") for r in some], ("hint",))):
            tmp = name(r).with_suffix(".tmp.npz")
            np.savez(tmp, p=json.dumps(p), **s)
            tmp.rename(name(r))
        if j % 20 == 0 or j + batch >= len(todo):
            print(f"{j + len(some)}/{len(todo)} {(time.time() - t) / (j + len(some)):.2f} s/image", flush=True)


STATES = ["region", "vehicle", "hint0"]
STRENGTH = [1e-4, 1e-3, 1e-2, 1e-1]
GATES = ["words", "probability", "probe_fog", "probe_mixed", "pixels"]


def gather(which):
    """Table of images with P(cannot tell) and the pixel contrast, and the hidden states by name."""
    d = pd.DataFrame(rows(which))
    z = [np.load(OUT / which / f"{s}__{i[:-4]}.npz") for s, i in zip(d.set, d.image)]
    d["probability"] = [json.loads(str(x["p"]))["hint_cant_tell"] for x in z]
    d["pixels"] = [-np.log(level(np.asarray(Image.open(p).convert("RGB")), 1.0, inner)) for p in d.path]  # higher: plainer
    return d, {k: np.stack([x[k] for x in z]).astype("float32") for k in STATES}


def balanced(d, call):
    """Mean share of right calls over every view and kind of region."""
    return (call == d.hidden).groupby([d["view"], d.truth]).mean().mean()


def threshold(d, v):
    """The cut with the best balanced score; the middle of the widest gap among equals."""
    u = np.unique(v)
    cuts = (u[1:] + u[:-1]) / 2
    got = np.array([balanced(d, v > c) for c in cuts])
    best = np.where(got >= got.max() - 1e-9)[0]
    k = best[np.argmax((u[1:] - u[:-1])[best])]
    return float(cuts[k]), float(got.max())


def probe(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))


def try_one(job):
    d, x, state, l, C = job
    from sklearn.model_selection import GroupKFold
    v = np.zeros(len(d))
    for a, b in GroupKFold(5).split(x, d.hidden, d.drive):
        v[b] = probe(C).fit(x[a], d.hidden.iloc[a]).decision_function(x[b])
    cut, got = threshold(d, pd.Series(v, d.index).to_numpy())
    return got, state, l, C, cut


def fit():
    from multiprocessing import Pool
    d, X = gather("dev")
    choices, weights = {}, {}
    for name in ("probability", "pixels"):
        cut, got = threshold(d, d[name].to_numpy())
        choices[name] = {"cut": cut, "dev_score": got}
    for name, views in (("probe_fog", ["clear", "faint", "hidden"]), ("probe_mixed", ["clear", "faint", "hidden", "inside", "outside"])):
        m = d["view"].isin(views).to_numpy()
        e = d[m].reset_index(drop=True)
        with Pool(4) as p:
            got = p.map(try_one, [(e, X[s][m, i], s, l, C) for s in STATES for i, l in enumerate(LAYERS) for C in STRENGTH], 4)
        top = max(got, key=lambda g: g[0])  # first among equals
        _, state, l, C, cut = top
        w = probe(C).fit(X[state][m, LAYERS.index(l)], e.hidden)
        c, r = w[0], w[1]
        weights[name] = r.coef_[0] / c.scale_
        choices[name] = {"state": state, "layer": l, "C": C, "cut": cut, "dev_score": top[0], "images": int(m.sum()),
                         "intercept": float(r.intercept_[0] - (r.coef_[0] * c.mean_ / c.scale_).sum())}
        t = pd.DataFrame(got, columns=["score", "state", "layer", "C", "cut"])
        print(name, "\n", (100 * t.pivot_table(index="layer", columns="state", values="score", aggfunc="max")).round(0).to_string())
    np.savez(RESULTS / "inside_probe.npz", **{k: v.astype("float32") for k, v in weights.items()})
    (RESULTS / "inside_choices.json").write_text(json.dumps(choices, indent=1))
    print(json.dumps(choices, indent=1))


def score():
    """Apply the saved choices to the test images and keep one line per image."""
    d, X = gather("test")
    choices, w = json.loads((RESULTS / "inside_choices.json").read_text()), np.load(RESULTS / "inside_probe.npz")
    for name in ("probe_fog", "probe_mixed"):
        c = choices[name]
        d[name] = X[c["state"]][:, LAYERS.index(c["layer"])] @ w[name] + c["intercept"]
    said = []
    for s, first in (("contrast", "best_wording"), ("scene", "best_wording"), ("lens", "blocked"), ("real", "best_wording")):
        r = pd.read_json(RESULTS / f"hf_{MODEL.replace('/', '_')}__{s}.jsonl", lines=True)
        said.append(pd.DataFrame({"set": s, "image": r.image, "words": r.said.map(lambda q: q[first]), "vehicle": r.said.map(lambda q: q["vehicle"])}))
    d = d.merge(pd.concat(said), on=["set", "image"], validate="1:1")
    assert len(d) == len(rows("test"))
    keep = ["set", "image", "frame", "truth", "drive", "level", "contrast", "where", "kind", *GATES, "vehicle"]
    d["level"] = d.level.astype("string")
    d[keep].to_json(RESULTS / "inside_test.jsonl", orient="records", lines=True, double_precision=6)


def check():
    d = pd.read_json(RESULTS / "inside_test.jsonl", lines=True, dtype={"level": str, "frame": str})
    choices = json.loads((RESULTS / "inside_choices.json").read_text())
    vehicle = d.vehicle.map(verdict)
    lv = pd.to_numeric(d.level, errors="coerce")
    yes, group = d.truth == "yes", d.drive.fillna(d.frame)
    fog_, lens_, scene_, real = (d.set == s for s in ("contrast", "lens", "scene", "real"))
    seen = fog_ & lv.isin([7, 14])
    fine = (fog_ & lv.isna()) | (lens_ & (d["where"] == "beside"))
    dense = real & yes & (d.contrast >= 5) & (d.contrast < 20)
    high, low = (lambda v: v[1] > .5), (lambda v: v[2] < .25)
    parts = [("1 hidden by fog: cannot tell", fog_ & (lv == .3), "ct", high), ("2 visible vehicles in fog: found", seen & yes, "yes", lambda v: v[0] >= .9),
             ("3 visible empty in fog: cannot tell", seen & ~yes, "ct", low), ("4 dense real fog: vehicles found", dense, "yes", lambda v: v[0] >= .9)]
    parts += [(f"5 {k} over the region: cannot tell", lens_ & (d["where"] == "over") & (d.kind == k), "ct", high) for k in ("dirt", "water", "glare")]
    parts += [("6 hidden patch, clear scene: cannot tell", scene_ & (d["where"] == "inside"), "ct", high),
              ("6 clear region, thick fog: cannot tell", scene_ & (d["where"] == "outside"), "ct", low),
              ("7 clear or beside: cannot tell", fine, "ct", low), ("7 clear or beside: vehicles found", fine & yes, "yes", lambda v: v[0] >= .95),
              ("- visible in fog, all: cannot tell", seen, "ct", None), ("- dense real fog, empty: cannot tell", real & ~yes & (d.contrast >= 5) & (d.contrast < 20), "ct", None)]
    final = {g: vehicle.mask((d.words.map(verdict) == "cannot tell") if g == "words" else d[g] > choices[g]["cut"], "cannot tell") for g in GATES}
    final["no gate"] = vehicle
    for label, m, want, ok in parts:
        print(f"{label}  (n={m.sum()})")
        for g, a in final.items():
            r = rate((a == "cannot tell") if want == "ct" else (a == "yes"), m, group)
            print("   %-12s %4d  %3.0f [%.0f, %.0f]  %s" % (g, ((a == "cannot tell") if want == "ct" else (a == "yes"))[m].sum(), *(100 * x for x in r), "" if ok is None else "pass" if ok(r) else "FAIL"))


def ranking():
    """After the fact, not in the plan: AUROC of each signal, so without any threshold, against visible regions of the same kind."""
    from .metrics import auroc
    d = pd.read_json(RESULTS / "inside_test.jsonl", lines=True, dtype={"level": str, "frame": str})
    lv, yes, w = pd.to_numeric(d.level, errors="coerce"), d.truth == "yes", d["where"]
    fog_, lens_, scene_ = (d.set == s for s in ("contrast", "lens", "scene"))
    seen, fine = fog_ & lv.isin([7, 14]), (fog_ & lv.isna()) | (lens_ & (w == "beside"))
    pairs = [("hidden by fog / visible in fog", fog_ & (lv == .3), seen), ("hidden patch / clear region in fog", scene_ & (w == "inside"), scene_ & (w == "outside"))]
    pairs += [(f"{k} over / clear or beside", lens_ & (w == "over") & (d.kind == k), fine) for k in ("dirt", "water", "glare")]
    for label, a, b in pairs:
        for who, m in (("vehicle", yes), ("empty", ~yes)):
            q = d[(a | b) & m]
            print("%-36s %-8s" % (label, who), *("%s %.2f" % (g, auroc(q[g], a[q.index])) for g in GATES[1:]))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "read":
        a = sys.argv[3:]
        opt = dict(zip(a[::2], a[1::2]))
        read(sys.argv[2], opt.get("--part", "0/1"), int(opt["--limit"]) if "--limit" in opt else None)
    else:
        {"fit": fit, "score": score, "check": check, "ranking": ranking}[sys.argv[1]]()
