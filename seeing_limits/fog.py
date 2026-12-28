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


def add_fog(rgb8, range_m, visibility, airlight=0.65, noise=2.0, seed=0):
    """rgb8: HxWx3 uint8, range_m: HxW metres. noise: sensor noise, 8-bit levels.

    Noise is added to clear images as well, so it is not a cue for fog.
    """
    J = to_linear(rgb8.astype(np.float64) / 255)
    t = transmission(range_m, visibility)[..., None]
    out = to_srgb(J * t + airlight * (1 - t)) * 255
    out += np.random.default_rng(seed).normal(0, noise, out.shape)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
