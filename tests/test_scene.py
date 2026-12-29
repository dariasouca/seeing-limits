import numpy as np
import pytest
from PIL import Image, ImageDraw

from seeing_limits import scene


def framed(grey, box):
    im = Image.new("RGB", (100, 100), (grey,) * 3)
    ImageDraw.Draw(im).rectangle(box, outline=(255, 0, 0), width=3)
    return np.asarray(im)


def test_swap_changes_only_the_inside():
    a, b = framed(10, (20, 30, 70, 60)), framed(200, (20, 30, 70, 60))
    out = scene.swap(a, b)
    rest = np.ones((100, 100), bool)
    rest[33:58, 23:68] = False
    assert (out[~rest] == 200).all() and (out[rest] == a[rest]).all()


def test_outline_must_be_in_view():
    with pytest.raises(ValueError):
        scene.interior(framed(10, (-9, 30, 40, 60)))


def test_every_condition_is_scored():
    d = scene.load("Qwen/Qwen3-VL-4B-Instruct")
    n = d.groupby(["level", "where"]).size()
    assert len(n) == 8 and (n == 149).all()
