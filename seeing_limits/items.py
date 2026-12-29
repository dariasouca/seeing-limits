"""Choose matched regions and render them at each fog level.

Positive: one unoccluded vehicle. Negative: the same box moved sideways in the
same frame, onto background at a similar range with no labelled object. Pairs
share size, height, frame and range, so none of those reveals the answer.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import fog, kitti

TARGETS = [0.3, 1.5, 3, 7, 14]  # percent contrast left in the region
VEHICLES = {"Car", "Van", "Truck", "Tram"}
VISIBILITIES = [None, 200, 80, 40, 20, 10]
BINS = [(8, 15), (15, 25), (25, 40), (40, 60)]
OUT = kitti.DATA / "items"
NEW = kitti.DATA / "items_new"
CONTRAST = kitti.DATA / "items_contrast"
NEW_LIGHT = kitti.DATA / "items_new_light"  # the same regions, with light fog as well
LENS = kitti.DATA / "items_lens"  # dirt, water or glare on the lens, built by lens.py
SCENE = kitti.DATA / "items_scene"  # fog only outside or only inside the region, built by scene.py
REAL = kitti.DATA / "items_real"  # real fog, built by realfog.py
SIDE = 448


def overlaps(a, b, pad=4):
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def region_range(sparse, box):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    v = sparse[max(y0, 0):y1, max(x0, 0):x1]
    v = v[v > 0]
    return float(np.median(v)) if len(v) >= 5 else None


def find_negative(box, dist, labs, sparse, rng, tol=0.3):
    w = box[2] - box[0]
    xs = np.arange(5, sparse.shape[1] - w - 5, 8.0)
    rng.shuffle(xs)
    for x in xs:
        b = [x, box[1], x + w, box[3]]
        if any(overlaps(b, l["box"]) for l in labs):
            continue
        r = region_range(sparse, b)
        if r and abs(r - dist) <= tol * dist:
            return b, r
    return None


def crop(rgb8, box):
    """Square context crop with the region outlined in red, drawn after the fog."""
    h, w = rgb8.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    side = int(min(h, max(3 * bw, 3 * bh, 160)))
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x = int(np.clip(cx - side / 2, 0, w - side))
    y = int(np.clip(cy - side / 2, 0, h - side))
    s = SIDE / side
    im = Image.fromarray(rgb8[y:y + side, x:x + side]).resize((SIDE, SIDE), Image.BICUBIC)
    p = 5
    ImageDraw.Draw(im).rectangle([(box[0] - x) * s - p, (box[1] - y) * s - p,
                                  (box[2] - x) * s + p, (box[3] - y) * s + p],
                                 outline=(255, 0, 0), width=3)
    return im


def flatten(dense, box, dist):
    """One range across the marked region, feathered at its edge.

    LiDAR passes through windows and frays at outlines, so per-pixel depth would
    print an object-shaped pattern into the fog. Same treatment for both classes.
    """
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    m = np.zeros(dense.shape)
    m[max(y0 - 6, 0):y1 + 6, max(x0 - 6, 0):x1 + 6] = 1
    m = np.clip(2 * ndimage.gaussian_filter(m, 3), 0, 1)
    m[max(y0, 0):y1, max(x0, 0):x1] = 1
    return dense * (1 - m) + dist * m


def build(per_bin=10, seed=0, max_frames=2000, out=OUT, bins=BINS, visibilities=VISIBILITIES, allowed=None,
          targets=None, min_contrast=20):
    """allowed(fid, chosen) can refuse a frame, given the frames chosen so far.

    With `targets`, each region gets its own fog, set to leave those contrasts, and plain regions are skipped.
    """
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    need = {b: per_bin for b in bins}
    rows = []
    for n in rng.permutation(7481)[:max_frames]:
        if not any(need.values()):
            break
        fid = f"{n:06d}"
        if allowed and not allowed(fid, list(dict.fromkeys(r["frame"] for r in rows))):
            continue
        labs = kitti.labels(fid)
        cands = []
        for l in labs:
            x0, y0, x1, y1 = l["box"]
            d = float(np.linalg.norm(l["xyz"]))
            b = next((b for b in bins if b[0] <= d < b[1]), None)
            if (l["cls"] in VEHICLES and l["occ"] == 0 and l["trunc"] == 0 and b and need[b]
                    and y1 - y0 >= 18 and x1 - x0 < 350
                    and not any(o is not l and overlaps(l["box"], o["box"], 0) for o in labs)):
                cands.append((l, d, b))
        if not cands:
            continue
        # One pair per frame, from the emptiest bin, keeps frames independent.
        cands.sort(key=lambda c: -need[c[2]])
        l, d, b = cands[0]
        rgb = kitti.image(fid)
        sparse = kitti.sparse_range(fid, rgb.shape[:2])
        r = region_range(sparse, l["box"])
        if r is None or abs(r - d) > 0.2 * d:
            continue
        neg = find_negative(l["box"], r, labs, sparse, rng)
        if neg is None:
            continue
        if targets and min(fog.box_contrast(rgb, l["box"]), fog.box_contrast(rgb, neg[0])) < min_contrast:
            continue
        dense = kitti.dense_range(sparse, rgb)
        need[b] -= 1
        for level in [None, *targets] if targets else visibilities:
            for truth, box, dist in (("yes", l["box"], r), ("no", *neg)):
                v = fog.visibility_for_contrast(rgb, box, dist, level) if targets and level else level
                foggy = fog.add_fog(rgb, flatten(dense, box, dist), v, seed=int(n))
                name = f"{fid}_{truth}_{level or 'clear'}.png"
                crop(foggy, box).save(out / name)
                rows.append(dict(item=f"{fid}_{truth}", frame=fid, truth=truth,
                                 image=name, distance=round(dist, 2), visibility=v,
                                 ratio=round(dist / v, 4) if v else 0.0,
                                 transmission=round(float(fog.transmission(dist, v)), 5),
                                 height_px=round(box[3] - box[1], 1)))
                if targets:
                    c = fog.box_contrast(rgb, box, float(fog.transmission(dist, v)))
                    rows[-1] |= dict(level=level, contrast=round(c, 3))
        print(f"{fid} {l['cls']} {r:.0f} m, still needed {list(need.values())}", flush=True)
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))
    return rows


def build_new(per_bin=30, seed=1, cap=6, gap=50, out=NEW, visibilities=(None, 10)):
    """Confirmation set: only drives the first set never used, at most `cap` frames per drive, `gap` frames apart."""
    drive = kitti.drives()
    used = {drive[r["frame"]][0] for r in load()}

    def allowed(fid, chosen):
        d, t = drive[fid]
        same = [drive[c][1] for c in chosen if drive[c][0] == d]
        return d not in used and len(same) < cap and all(abs(t - s) >= gap for s in same)

    # From 15 m, because nearer regions are not fully hidden at 10 m visibility.
    rows = build(per_bin, seed, 7481, out, BINS[1:], visibilities, allowed)
    rows = [r | {"drive": drive[r["frame"]][0]} for r in rows]
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))
    return rows


def build_contrast(per_bin=40, seed=2, cap=6, gap=50):
    """Contrast test: frames never used before and at least `gap` recording frames from any that were."""
    drive = kitti.drives()
    before = {r["frame"] for r in load()} | {r["frame"] for r in load(NEW)}

    def allowed(fid, chosen):
        d, t = drive[fid]
        near = [drive[c][1] for c in [*before, *chosen] if drive[c][0] == d]
        return sum(drive[c][0] == d for c in chosen) < cap and all(abs(t - s) >= gap for s in near)

    rows = build(per_bin, seed, 7481, CONTRAST, BINS, None, allowed, TARGETS)
    rows = [r | {"drive": drive[r["frame"]][0]} for r in rows]
    (CONTRAST / "manifest.json").write_text(json.dumps(rows, indent=1))
    return rows


def load(folder=OUT):
    return json.loads((folder / "manifest.json").read_text())
