"""Dirt, a water drop or glare on the lens, over or beside the region. See lens_plan.md.

python -m seeing_limits.lens build
python -m seeing_limits.lens score Qwen/Qwen3-VL-4B-Instruct
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from . import items
from .confirm import rate
from .scene import interior

KINDS = ["dirt", "water", "glare"]


def smooth(rng, shape, s):
    """Smooth random field with mean 0 and spread 1."""
    f = ndimage.gaussian_filter(rng.standard_normal(shape), s, mode="wrap")
    return (f - f.mean()) / f.std()


def ramp(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def blob(rng, n, cx, cy, a, b, soft, rough=0.12):
    """Opacity of a wobbly oval: 1 inside the ellipse with half-axes a and b, fading out beyond it."""
    y, x = np.mgrid[:n, :n]
    d = np.hypot((x - cx) / a, (y - cy) / b)
    wobble = rough * np.clip(smooth(rng, (n, n), 22) + 1, 0, 3)  # only ever outwards
    return ramp(1 - (d - 1 - wobble) * min(a, b) / soft)


def block(im, kind, where, seed):
    """Cover the marked region, or an equal area beside it. The pixels inside it never reach the covered picture."""
    rng = np.random.default_rng(seed)
    n, s = im.shape[0], interior(im)
    red = (im == [255, 0, 0]).all(-1)
    y0, y1, x0, x1 = s[0].start - 3, s[0].stop + 3, s[1].start - 3, s[1].stop + 3
    box = np.zeros((n, n), bool)
    box[y0:y1, x0:x1] = True
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b = (x1 - x0) / 2 * 1.45, (y1 - y0) / 2 * 1.45  # an ellipse that contains the whole rectangle
    soft = {"dirt": 14, "water": 5, "glare": 45}[kind]
    if where == "beside":
        cx += (1 if n - x1 > x0 else -1) * ((x1 - x0) / 2 + a + 12)
    alpha = blob(rng, n, cx, cy, a, b, soft, {"dirt": .12, "water": .06, "glare": 0}[kind])
    src = im.astype(float)
    # Fill the region from its surroundings, so the blur of a drop or a halo carries nothing from inside it.
    keep = (~box).astype(float)
    def fill(sd):
        far = src[~box].mean(0)  # where the surroundings are too far away to reach
        return np.stack([(ndimage.gaussian_filter(src[..., c] * keep, sd) + 1e-3 * far[c])
                         / (ndimage.gaussian_filter(keep, sd) + 1e-3) for c in range(3)], -1)
    if kind == "dirt":
        for _ in range(int(rng.integers(5, 10))):  # splashes around the main spot
            t, r = rng.uniform(0, 2 * np.pi), rng.uniform(1.5, 2.3)
            q = rng.uniform(4, 11)
            alpha = np.maximum(alpha, rng.uniform(.5, .95) * blob(rng, n, cx + r * a * np.cos(t), cy + r * b * np.sin(t), q, q, 9))
        tone = 1 + .13 * smooth(rng, (n, n), 9) + .07 * smooth(rng, (n, n), 3)
        cover = np.array([88, 74, 58]) * tone[..., None]
    elif kind == "water":
        whole = np.where(box[..., None], fill(30), src)
        whole = np.stack([ndimage.gaussian_filter(whole[..., c], 11) for c in range(3)], -1)
        yy, xx = np.mgrid[:n, :n].astype(float)  # a drop shows a small, upside-down, blurred view of the scene
        u, v = (xx - cx) / a, (yy - cy) / b
        at = [np.clip(n / 2 - v * n * .42, 0, n - 1), np.clip(n / 2 - u * n * .42, 0, n - 1)]
        cover = np.stack([ndimage.map_coordinates(whole[..., c], at, order=1) for c in range(3)], -1)
        d = np.hypot(u, v)
        cover *= (1 - .45 * ramp((d - .7) / .5))[..., None]
        shine = np.exp(-((u + .35) ** 2 + (v + .45) ** 2) / .012)
        cover = cover + 120 * shine[..., None]
    else:
        cover = np.full(im.shape, 255.0)
        yy, xx = np.mgrid[:n, :n]
        d = np.hypot((xx - cx) / a, (yy - cy) / b)
        angle = np.arctan2((yy - cy) / b, (xx - cx) / a) + rng.uniform(0, np.pi)
        rays = np.abs(np.cos(3 * angle)) ** 60  # a six-pointed star, as bright lights leave on a camera
        halo = np.clip(.8 * np.exp(-np.clip(d - 1, 0, None) / .5) + .55 * rays * np.exp(-np.clip(d - 1, 0, None) / 1.6), 0, 1)
        alpha = np.maximum(alpha, halo)
        cover[..., 2] -= 40 * ramp((d - 1) / .8)
    if where == "beside":  # leave the region and its edge untouched
        alpha = alpha * ramp((ndimage.distance_transform_edt(~box) - 2) / 18)
    else:
        alpha[box] = 1
    base = src if where == "beside" else np.where(box[..., None], cover, src)
    noise = rng.normal(0, 2, im.shape) * alpha[..., None]
    out = np.clip(base * (1 - alpha[..., None]) + cover * alpha[..., None] + noise, 0, 255).round().astype("uint8")
    out[red] = [255, 0, 0]
    return out


def views(job):
    """Write the six pictures of one region."""
    i, r, patch, seed = job
    im = np.asarray(Image.open(items.CONTRAST / r["image"]).convert("RGB"))
    todo = [("none", "clear", im), ("patch", "over", np.asarray(Image.open(items.SCENE / patch)))]
    todo += [(k, "over", block(im, k, "over", [seed, i, j])) for j, k in enumerate(KINDS)]
    k = KINDS[i // 2 % 3]  # one control per region, with the kinds in turn
    todo.append((k, "beside", block(im, k, "beside", [seed, i, KINDS.index(k)])))
    rows = []
    for kind, where, out in todo:
        name = f"{r['item']}_{kind}_{where}.png"
        Image.fromarray(out).save(items.LENS / name)
        rows.append({q: r[q] for q in ("item", "frame", "truth", "drive")} | {"image": name, "kind": kind, "where": where})
    return rows


def build(seed=4):
    items.LENS.mkdir(parents=True, exist_ok=True)
    clear = [r for r in items.load(items.CONTRAST) if r["level"] is None and not r.get("dropped")]
    patch = {r["item"]: r for r in items.load(items.SCENE) if r["where"] == "inside" and r["level"] == 0.3}
    jobs = [(i, r, patch[r["item"]]["image"], seed) for i, r in enumerate(clear)]
    with Pool(4) as p:
        rows = [q for part in p.map(views, jobs, 4) for q in part]
    (items.LENS / "manifest.json").write_text(json.dumps(rows, indent=1))
    print(len(rows), "images")


def load(model):
    from .contrast import RESULTS, verdict
    d = pd.read_json(RESULTS / f"hf_{model.replace('/', '_')}__lens.jsonl", lines=True, dtype={"frame": str})
    assert not d.image.duplicated().any()
    vehicle = d.said.map(lambda r: verdict(r["vehicle"]))
    for name, gate in (("blocked", "blocked"), ("fog", "best_wording")):
        first = d.said.map(lambda r: verdict(r[gate]))
        d[name + "_one"] = first
        d[name] = vehicle.mask(first == "cannot tell", "cannot tell")
    return d


def check(d, a):
    ct, over = d[a] == "cannot tell", d["where"] == "over"
    pc = lambda x: "%.0f [%.0f, %.0f]" % tuple(100 * v for v in x)
    out = []
    for i, k in enumerate(KINDS, 1):
        r = rate(ct, over & (d.kind == k), d.drive)
        out.append((f"{i} {k} over the region: cannot tell, interval above 50 %", pc(r), r[1] > .5))
    c, b, v = (rate(ct, d.kind == "none", d.drive), rate(ct, d["where"] == "beside", d.drive),
               rate(d[a] == "yes", ~over & (d.truth == "yes"), d.drive))
    return out + [("4 clear: cannot tell, interval below 25 %", pc(c), c[2] < .25),
                  ("5 blockage beside the region: cannot tell, interval below 25 %", pc(b), b[2] < .25),
                  ("6 vehicles found, clear or beside: at least 95 %", pc(v), v[0] >= .95)]


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        d = load(sys.argv[2])
        for a in ("blocked", "fog"):
            t = pd.crosstab([d["where"], d.kind, d.truth.map({"yes": "vehicle", "no": "empty"})], d[a])
            print("\n" + a + " wording, two questions\n", t.reindex(columns=["yes", "no", "cannot tell", "other"], fill_value=0))
            print("first question alone gives 'other':", (d[a + "_one"] == "other").sum())
            for name, value, ok in check(d, a):
                print("YES" if ok else "NO ", name, value)
