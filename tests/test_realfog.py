import pandas as pd

from seeing_limits import realfog


def test_gap_is_empty_minus_vehicle():
    d = pd.DataFrame({"frame": list("aabbccdd"), "truth": ["yes", "no"] * 4})
    hit = pd.Series([False, True, False, True, True, True, False, False])
    g, lo, hi = realfog.gap(d, hit, pd.Series([True] * 8))
    assert g == .5 and lo <= g <= hi
