import json

from seeing_limits import inside, items


def test_development_drives_are_not_in_the_test_images():
    if not (inside.DEV / "manifest.json").exists():
        return
    test = {r["drive"] for r in items.load(items.CONTRAST)}
    dev = json.loads((inside.DEV / "manifest.json").read_text())
    assert not {r["drive"] for r in dev} & test
    assert all(r["hidden"] == (r["view"] in ("hidden", "inside")) for r in dev)


def test_threshold_weighs_views_equally():
    import numpy as np
    import pandas as pd
    d = pd.DataFrame({"view": ["clear"] * 90 + ["hidden"] * 10, "truth": "no", "hidden": [False] * 90 + [True] * 10})
    v = np.r_[np.linspace(0, 1, 90), .96, np.linspace(1.1, 2, 9)]
    cut, got = inside.threshold(d, v)
    assert .94 < cut < .96 and got > .95  # one hidden view weighs more than the four clear ones it costs


def test_region_inside_a_cut_off_outline():
    import numpy as np
    from seeing_limits.scene import interior
    a = np.zeros((60, 60, 3), "uint8")
    a[10:40, 20:50] = [255, 0, 0]
    a[13:37, 23:47] = 0
    assert inside.inner(a) == interior(a) == (slice(13, 37), slice(23, 47))
    assert inside.inner(a[:, 22:]) == (slice(13, 37), slice(1, 25))
