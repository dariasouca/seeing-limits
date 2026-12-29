import numpy as np
import pytest
from PIL import Image, ImageDraw

from seeing_limits import lens
from seeing_limits.scene import interior


def picture(seed):
    im = Image.fromarray(np.random.default_rng(1).integers(0, 255, (448, 448, 3), "uint8"))
    ImageDraw.Draw(im).rectangle((180, 200, 280, 260), outline=(255, 0, 0), width=3)
    a = np.asarray(im).copy()
    a[interior(a)] = np.random.default_rng(seed).integers(0, 250, a[interior(a)].shape, "uint8")
    return a


@pytest.mark.parametrize("kind", lens.KINDS)
def test_blockage_hides_everything_or_leaves_the_region_alone(kind):
    a, b = picture(2), picture(3)
    assert (lens.block(a, kind, "over", 0) == lens.block(b, kind, "over", 0)).all()
    out = lens.block(a, kind, "beside", 0)
    assert (out[interior(a)] == a[interior(a)]).all() and (out != a).any()
