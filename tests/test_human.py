from collections import Counter

from seeing_limits import human


def test_pick_shows_each_frame_once_with_planned_counts():
    levels = [None, 0.3, 1.5, 3, 7, 14]
    rows = [{"frame": f"{i:06d}", "truth": t, "level": l, "dropped": i < 7 and t == "no"}
            for i in range(78) for t in ("yes", "no") for l in levels]
    got = human.pick(rows)
    assert len({r["frame"] for r in got}) == len(got) == 72
    assert Counter((r["truth"], r["level"]) for r in got) == human.COUNTS
    assert not any(r["dropped"] for r in got)
