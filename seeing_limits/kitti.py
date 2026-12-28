"""Fetch single KITTI object-detection frames without the full ~40 GB archives.

Uses HTTP range requests on the official zips. KITTI is CC BY-NC-SA 3.0:
non-commercial use, cite Geiger et al., CVPR 2012.
"""
import io
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
DATA = Path(__file__).resolve().parent.parent / "data"
FAR = 1000.0  # metres, stands in for sky


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP, with one read-ahead block."""

    def __init__(self, url, block=1 << 18):
        self.url, self.block, self.pos = url, block, 0
        self.start, self.buf = 0, b""
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def _get(self, a, b):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b - 1}"})
        for k in range(4):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if r.status != 206 or len(data) != b - a:
                    raise OSError(f"bad range reply {r.status}, {len(data)} bytes")
                return data
            except OSError:
                if k == 3:
                    raise
                time.sleep(2 ** k)

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.start <= self.pos and self.pos + n <= self.start + len(self.buf)):
            self.start = self.pos
            self.buf = self._get(self.pos, min(self.size, self.pos + max(n, self.block)))
        o = self.pos - self.start
        self.pos += n
        return self.buf[o:o + n]


_zips = {}


def member(archive, name):
    """Bytes of one archive member, cached in data/."""
    p = DATA / name
    if not p.exists():
        if archive not in _zips:
            _zips[archive] = zipfile.ZipFile(RangeFile(BASE + archive))
        raw = _zips[archive].read(name)  # zipfile checks the CRC
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        tmp.write_bytes(raw)
        tmp.rename(p)
    return p.read_bytes()


def drives():
    """Recording and position in it for each frame: neighbouring frames of one drive look alike."""
    rows = member("devkit_object.zip", "mapping/train_mapping.txt").decode().splitlines()
    order = member("devkit_object.zip", "mapping/train_rand.txt").decode().replace("\n", " ").split(",")
    out = {}
    for n, i in enumerate(order):
        _, drive, frame = rows[int(i) - 1].split()
        out[f"{n:06d}"] = (drive, int(frame))
    return out


def labels(fid):
    out = []
    for line in member("data_object_label_2.zip", f"training/label_2/{fid}.txt").decode().splitlines():
        f = line.split()
        out.append(dict(cls=f[0], trunc=float(f[1]), occ=int(f[2]),
                        box=[float(v) for v in f[4:8]],
                        xyz=[float(v) for v in f[11:14]]))
    return out


def calib(fid):
    m = {}
    for line in member("data_object_calib.zip", f"training/calib/{fid}.txt").decode().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            m[k] = np.array(v.split(), float)
    R = np.eye(4)
    R[:3, :3] = m["R0_rect"].reshape(3, 3)
    T = np.eye(4)
    T[:3] = m["Tr_velo_to_cam"].reshape(3, 4)
    return m["P2"].reshape(3, 4), R @ T


def image(fid):
    raw = member("data_object_image_2.zip", f"training/image_2/{fid}.png")
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def sparse_range(fid, shape):
    """HxW range in metres from LiDAR, 0 where there is no return."""
    raw = member("data_object_velodyne.zip", f"training/velodyne/{fid}.bin")
    pts = np.frombuffer(raw, np.float32).reshape(-1, 4).copy()
    pts[:, 3] = 1
    P, T = calib(fid)
    cam = T @ pts.T
    keep = cam[2] > 1
    cam = cam[:, keep]
    uvw = P @ cam
    u, v = np.rint(uvw[:2] / uvw[2]).astype(int)
    r = np.linalg.norm(cam[:3], axis=0)
    h, w = shape
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    out = np.full((h, w), np.inf)
    np.minimum.at(out, (v[ok], u[ok]), r[ok])
    out[np.isinf(out)] = 0
    return out


def dense_range(sparse, rgb8):
    """Fill gaps with the nearest return; bright pixels above the scan are sky."""
    idx = ndimage.distance_transform_edt(sparse == 0, return_distances=False, return_indices=True)
    d = ndimage.median_filter(sparse[tuple(idx)], size=5)
    has = sparse > 0
    top = np.where(has.any(0), has.argmax(0), sparse.shape[0])
    top = ndimage.minimum_filter1d(top, 15)
    above = np.arange(sparse.shape[0])[:, None] < top[None]
    lum = rgb8.astype(float).mean(2)
    d[above & (ndimage.uniform_filter(lum, 5) > 170)] = FAR
    return ndimage.gaussian_filter(d, 1.0)
