"""Fog in the scene or in the region? Swap the inside of the rectangle between clear and foggy views. See scene_plan.md.

python -m seeing_limits.scene build
python -m seeing_limits.scene score Qwen/Qwen3-VL-4B-Instruct
"""
import json
import sys

import numpy as np
import pandas as pd
from PIL import Image

from . import contrast, items
from .confirm import rate

LEVELS = [14, 0.3]  # percent contrast the fog leaves in the region
LINE = 3  # width of the red outline


def interior(a):
    """Slice inside the red outline, which has to be fully in view."""
    red = (a == [255, 0, 0]).all(-1)
    rows, cols = red.sum(1), red.sum(0)
    out = []
    for v in (np.where(rows > rows.max() / 2)[0], np.where(cols > cols.max() / 2)[0]):
        if len(v) != 2 * LINE:
            raise ValueError("the outline is not fully in view")
        out.append(slice(v[0] + LINE, v[-1] - LINE + 1))
    return tuple(out)


def swap(outside, inside):
    out, s = outside.copy(), interior(outside)
    out[s] = inside[s]
    return out


def build():
    items.SCENE.mkdir(parents=True, exist_ok=True)
    by = {(r["item"], r["level"]): r for r in items.load(items.CONTRAST) if not r.get("dropped")}
    read = lambda r: np.asarray(Image.open(items.CONTRAST / r["image"]).convert("RGB"))
    rows = []
    for (item, level), r in by.items():
        if level not in LEVELS:
            continue
        clear, foggy = read(by[item, None]), read(r)
        for where, im in (("outside", swap(foggy, clear)), ("inside", swap(clear, foggy))):
            name = f"{item}_{where}_{level}.png"
            Image.fromarray(im).save(items.SCENE / name)
            rows.append({k: r[k] for k in ("item", "frame", "truth", "drive", "visibility", "level")}
                        | {"image": name, "where": where})
    (items.SCENE / "manifest.json").write_text(json.dumps(rows, indent=1))
    print(len(rows), "images")


def load(model):
    """New answers together with the earlier ones for fog nowhere and fog everywhere."""
    new = contrast.load(model, "scene")
    old = contrast.load(model)
    clear = [old[old.level == 100].assign(where="nowhere", level=v) for v in LEVELS]
    return pd.concat([new, old[old.level.isin(LEVELS)].assign(where="everywhere"), *clear], ignore_index=True)


def change(d, hit, a, b, n=5000, seed=0):
    """Share of hits under mask a minus under mask b, resampling drives."""
    t = pd.DataFrame({"g": d.drive, "ah": hit & a, "a": a, "bh": hit & b, "b": b}).groupby("g").sum().to_numpy()
    f = lambda s: s[..., 0] / s[..., 1] - s[..., 2] / s[..., 3]
    b = f(t[np.random.default_rng(seed).integers(0, len(t), (n, len(t)))].sum(1))
    return f(t.sum(0)), *np.percentile(b, [2.5, 97.5])


def together(d, a, level=14, n=5000, seed=0):
    """Rise in "cannot tell" for empty regions with fog everywhere, beyond the two separate rises added up. Not in the plan."""
    q = d[(d.truth == "no") & (d.level == level)]
    t = (q[a] == "cannot tell").groupby([q.drive, q["where"]]).agg(["sum", "size"]).unstack().fillna(0)
    w = ["everywhere", "outside", "inside", "nowhere"]
    h, m = t["sum"][w].to_numpy(), t["size"][w].to_numpy()
    f = lambda h, m: (h / m) @ [1, -1, -1, 1]
    i = np.random.default_rng(seed).integers(0, len(h), (n, len(h)))
    return f(h.sum(0), m.sum(0)), *np.percentile(f(h[i].sum(1), m[i].sum(1)), [2.5, 97.5])


def check(d, a):
    ct, empty = d[a] == "cannot tell", d.truth == "no"
    at = lambda w, l: (d["where"] == w) & (d.level == l)
    s = change(d, ct, empty & at("outside", 14), empty & at("nowhere", 14))
    r = change(d, ct, empty & at("inside", 14), empty & at("nowhere", 14))
    b = change(d, ct, empty & at("outside", 14), empty & at("inside", 14))
    i, o = rate(ct, at("inside", .3), d.drive), rate(ct, at("outside", .3), d.drive)
    pc = lambda x: "%.0f [%.0f, %.0f]" % tuple(100 * v for v in x)
    return [("1 scene: visible empty, fog outside only minus clear, interval above 25 points", pc(s), s[1] > .25),
            ("2 region: visible empty, fog inside only minus clear, interval above 25 points", pc(r), r[1] > .25),
            ("  outside only minus inside only", pc(b), b[1] > 0 or b[2] < 0),
            ("3 own view, hidden inside only: cannot tell, interval above 50 %", pc(i), i[1] > .5),
            ("4 own view, thick fog outside only: cannot tell, interval below 25 %", pc(o), o[2] < .25)]


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        d = load(sys.argv[2])
        order = ["nowhere", "outside", "inside", "everywhere"]
        for a in ("two", "one"):
            t = pd.crosstab([d.level, d.truth.map({"yes": "vehicle", "no": "empty"}), pd.Categorical(d["where"], order)], d[a])
            print("\n" + a + " question(s)\n", t.reindex(columns=["yes", "no", "cannot tell", "other"], fill_value=0))
            for name, value, ok in check(d, a):
                print("YES" if ok else "NO ", name, value)
            print("beyond the sum of both: %.0f [%.0f, %.0f]" % tuple(100 * v for v in together(d, a)))
