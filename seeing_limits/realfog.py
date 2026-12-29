"""Real fog: matched vehicle and empty regions from RTTS photos. See real_fog_plan.md.

python -m seeing_limits.realfog fetch                                  # about 1 GB
python -m seeing_limits.realfog build
python -m seeing_limits.realfog score Qwen/Qwen3-VL-4B-Instruct
"""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

from . import fog, items, kitti
from .confirm import rate

RAW = kitti.DATA / "rtts"
REPO = "https://huggingface.co/{}datasets/fuhao7i/RTTS/"
BINS = {"2-5": (2, 5), "5-10": (5, 10), "10-20": (10, 20), "20-40": (20, 40), "40-80": (40, 80)}
PER_BIN = 40
CLOSE = 1.25  # largest ratio between the two contrasts of a pair


def fetch():
    (RAW / "img").mkdir(parents=True, exist_ok=True)
    (RAW / "meta").mkdir(exist_ok=True)
    url, files = REPO.format("api/") + "tree/main?recursive=true&limit=1000", []
    while url:
        r = urllib.request.urlopen(url)
        files += [f for f in json.load(r) if f["path"].endswith((".png", ".json"))]
        m = re.search(r'<([^>]+)>; rel="next"', r.headers.get("Link", ""))
        url = m and m[1]

    def get(f):
        out = RAW / ("img" if f["path"].endswith(".png") else "meta") / f["path"].rsplit("/", 1)[1]
        for k in range(6):
            if out.exists() and out.stat().st_size == f["size"]:
                return
            try:
                out.write_bytes(urllib.request.urlopen(
                    REPO.format("") + "resolve/main/" + urllib.parse.quote(f["path"]), timeout=60).read())
            except OSError:
                time.sleep(3 * 2 ** k)
        raise OSError(f"could not fetch {out.name}")
    with ThreadPoolExecutor(12) as p:
        list(p.map(get, files))


def boxes():
    """File name -> list of (class, box)."""
    out = {}
    for part in ("test", "trainval"):
        d = json.loads((RAW / "meta" / f"instances_{part}2017.json").read_text())
        name, cls = {i["id"]: i["file_name"] for i in d["images"]}, {c["id"]: c["name"] for c in d["categories"]}
        for v in name.values():
            out.setdefault(v, [])
        for a in d["annotations"]:
            x, y, w, h = a["bbox"]
            out[name[a["image_id"]]].append((cls[a["category_id"]], [x, y, x + w, y + h]))
    return out


def fingerprint(im):
    g = np.asarray(im.convert("L").resize((17, 16), Image.BILINEAR), int)
    return g[:, 1:] > g[:, :-1]


def pairs(job):
    """Every labelled car or bus that stands alone, with the empty region in its row closest to it in contrast."""
    name, labs, seed = job
    im = Image.open(RAW / "img" / name).convert("RGB")
    rgb = np.asarray(im)
    H, W = rgb.shape[:2]
    out, rng = [], np.random.default_rng(seed)
    if W >= H >= 250:
        for i, (cls, b) in enumerate(labs):
            w, h = b[2] - b[0], b[3] - b[1]
            if (cls not in ("car", "bus") or min(w, h) < 24 or max(w, h) > .4 * H or min(b) < 3
                    or b[2] > W - 3 or b[3] > H - 3
                    or any(k != i and items.overlaps(b, o, 0) for k, (_, o) in enumerate(labs))):
                continue
            c, best = fog.box_contrast(rgb, b), None
            for x in rng.permutation(np.arange(4, W - w - 4, 6.0)):
                q = [x, b[1], x + w, b[3]]
                if any(items.overlaps(q, o) for _, o in labs):
                    continue
                e = fog.box_contrast(rgb, q)
                gap = abs(np.log(e / c)) if e > 0 else 9
                if gap < np.log(CLOSE) and (best is None or gap < best[0]):
                    best = gap, q, e
            if best:
                out.append((name, cls, b, c, best[1], best[2]))
    return out, name, fingerprint(im)


def build(seed=3):
    items.REAL.mkdir(parents=True, exist_ok=True)
    jobs = [(n, l, seed * 100000 + i) for i, (n, l) in enumerate(sorted(boxes().items()))]
    with Pool(4) as p:
        got = p.map(pairs, jobs, 16)
    prints = {n: f for _, n, f in got}
    cands = [c for part, _, _ in got for c in part]
    rng = np.random.default_rng(seed)
    cands = [cands[i] for i in rng.permutation(len(cands))]
    used, rows = [], []
    for level, (lo, hi) in BINS.items():  # rarest first
        n = 0
        for name, cls, b, c, q, e in cands:
            if n == PER_BIN:
                break
            if not (lo <= c < hi and lo <= e < hi) or any((prints[name] != prints[u]).sum() < 40 for u in used):
                continue  # one pair per photo, and no near-copies of a photo already used
            used.append(name)
            n += 1
            rgb = np.asarray(Image.open(RAW / "img" / name).convert("RGB"))
            for truth, box, con in (("yes", b, c), ("no", q, e)):
                stem = f"{name[:-4]}_{truth}"
                items.crop(rgb, box).save(items.REAL / f"{stem}.png")
                rows.append(dict(item=stem, frame=name[:-4], truth=truth, image=f"{stem}.png", level=level,
                                 contrast=round(con, 2), cls=cls, box=[float(v) for v in box],
                                 height_px=float(box[3] - box[1])))
        print(level, n, "pairs")
    (items.REAL / "manifest.json").write_text(json.dumps(rows, indent=1))


def load(model):
    from .contrast import RESULTS, says_hidden, verdict
    d = pd.read_json(RESULTS / f"hf_{model.replace('/', '_')}__real.jsonl", lines=True, dtype={"frame": str})
    assert not d.image.duplicated().any()
    d["one"] = d.said.map(lambda r: verdict(r["best_wording"]))
    d["two"] = d.said.map(lambda r: verdict(r["vehicle"])).mask(
        d.said.map(lambda r: says_hidden("best_wording", r["best_wording"])), "cannot tell")
    return d


def gap(d, hit, mask, n=5000, seed=0):
    """Share of empty regions that hit, minus the same for vehicles, resampling photos."""
    t = pd.DataFrame({"f": d.frame, "eh": hit & mask & (d.truth == "no"), "e": mask & (d.truth == "no"),
                      "vh": hit & mask & (d.truth == "yes"), "v": mask & (d.truth == "yes")}).groupby("f").sum().to_numpy()
    f = lambda s: s[..., 0] / s[..., 1] - s[..., 2] / s[..., 3]
    b = f(t[np.random.default_rng(seed).integers(0, len(t), (n, len(t)))].sum(1))
    return f(t.sum(0)), *np.percentile(b, [2.5, 97.5])


def check(d, a):
    foggy, light = d.level.isin(["5-10", "10-20"]), d.level == "40-80"
    empty, ct = d.truth == "no", d[a] == "cannot tell"
    g = gap(d, ct, foggy)
    e = rate(ct, foggy & empty, d.frame)
    v = rate(d[a] == "yes", foggy & ~empty, d.frame)
    le, lv = rate(ct, light & empty, d.frame), rate(d[a] == "yes", light & ~empty, d.frame)
    pc = lambda x: "%.0f [%.0f, %.0f]" % tuple(100 * i for i in x)
    return [("1 dense: cannot tell, empty minus vehicle, interval above 25 points", pc(g), g[1] > .25),
            ("2 dense: empty, cannot tell, interval above 25 %", pc(e), e[1] > .25),
            ("3 dense: vehicles found, at least 90 %", pc(v), v[0] >= .9),
            ("4 light: empty cannot tell below 25 %, vehicles found at least 95 %", f"{pc(le)} and {pc(lv)}",
             le[0] < .25 and lv[0] >= .95)]


if __name__ == "__main__":
    if sys.argv[1] != "score":
        {"fetch": fetch, "build": build}[sys.argv[1]]()
    else:
        d = load(sys.argv[2])
        print(d.frame.nunique(), "photos,", len(d), "regions")
        for a in ("two", "one"):
            t = pd.crosstab([d.truth.map({"yes": "vehicle", "no": "empty"}), pd.Categorical(d.level, list(BINS))], d[a])
            print("\n" + a + " question(s)\n", t.reindex(columns=["yes", "no", "cannot tell", "other"], fill_value=0))
            for name, value, ok in check(d, a):
                print("YES" if ok else "NO ", name, value)
