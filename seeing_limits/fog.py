"""Homogeneous fog (Koschmieder model), applied in linear light.

    I(x) = J(x) * t(x) + A * (1 - t(x)),   t(x) = exp(-beta * range(x))

Visibility V is the meteorological optical range: the distance at which
contrast falls to 5 %, so beta = -ln(0.05) / V.
"""
import numpy as np

K = -np.log(0.05)


def beta_from_visibility(v):
    return K / v


def transmission(distance, visibility):
    """Fraction of the original contrast that survives. visibility=None is clear."""
    if visibility is None:
        return np.ones_like(np.asarray(distance, dtype=float))
    return np.exp(-beta_from_visibility(visibility) * np.asarray(distance, dtype=float))


def to_linear(s):
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def to_srgb(l):
    l = np.clip(l, 0, 1)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * l ** (1 / 2.4) - 0.055)


def box_contrast(rgb8, box, t=1.0, airlight=0.65):
    """Percent RMS contrast (spread / mean) of linear luminance inside a box, without noise, if a share t gets through."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    lum = to_linear(rgb8[max(y0, 0):y1, max(x0, 0):x1] / 255.0) @ [0.2126, 0.7152, 0.0722]
    return 100 * t * lum.std() / (t * lum.mean() + airlight * (1 - t))


def visibility_for_contrast(rgb8, box, dist, target, airlight=0.65):
    """Fog visibility in metres that leaves `target` percent contrast in a box at this distance."""
    lo, hi = 0.0, 1.0  # contrast grows with t
    for _ in range(60):
        t = (lo + hi) / 2
        lo, hi = (t, hi) if box_contrast(rgb8, box, t, airlight) < target else (lo, t)
    return float(K * dist / -np.log(t))


def add_fog(rgb8, range_m, visibility, airlight=0.65, noise=2.0, seed=0):
    """rgb8: HxWx3 uint8, range_m: HxW metres. noise: sensor noise, 8-bit levels.

    Noise is added to clear images as well, so it is not a cue for fog.
    """
    J = to_linear(rgb8.astype(np.float64) / 255)
    t = transmission(range_m, visibility)[..., None]
    out = to_srgb(J * t + airlight * (1 - t)) * 255
    out += np.random.default_rng(seed).normal(0, noise, out.shape)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
