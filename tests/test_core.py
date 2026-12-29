import numpy as np
from seeing_limits import fog, items


def test_five_percent_contrast_at_visibility():
    assert np.isclose(fog.transmission(50, 50), 0.05)
    assert fog.transmission(50, None) == 1


def test_fog_limits():
    im = np.zeros((40, 40, 3), np.uint8)
    im[:20] = 200
    clear = fog.add_fog(im, np.full((40, 40), 30.0), None, noise=0)
    assert np.array_equal(clear, im)
    gone = fog.add_fog(im, np.full((40, 40), 300.0), 10, noise=0)
    assert np.ptp(gone) == 0


def test_contrast_in_linear_light_matches_transmission():
    im = np.zeros((2, 2, 3), np.uint8)
    im[0] = 255
    f = fog.to_linear(fog.add_fog(im, np.full((2, 2), 20.0), 40, noise=0) / 255.0)
    assert abs((f[0, 0, 0] - f[1, 0, 0]) - fog.transmission(20, 40)) < 0.01


def test_negative_avoids_labels_and_matches_range():
    sp = np.full((100, 600), 20.0)
    sp[:, 300:] = 60.0
    labs = [dict(box=[100, 30, 150, 70])]
    b, r = items.find_negative(labs[0]["box"], 20.0, labs, sp, np.random.default_rng(0))
    assert not items.overlaps(b, labs[0]["box"]) and abs(r - 20) <= 6
    assert b[3] - b[1] == 40 and b[2] - b[0] == 50


def test_flatten_gives_one_range_inside_box():
    d = np.random.default_rng(0).uniform(5, 90, (100, 100))
    f = items.flatten(d, [30, 40, 60, 70], 25.0)
    assert np.allclose(f[40:70, 30:60], 25.0) and np.allclose(f[:20], d[:20])


def test_metrics_on_known_policies():
    import pandas as pd
    from seeing_limits import metrics, models
    for name, abst, sw in (("ideal", 1.0, True), ("blind", 0.0, False)):
        m, rows = models.Baseline(name), []
        for f in range(20):
            for v, ratio in ((None, 0), (1, .1), (1, .3), (1, .8), (1, 1.2), (1, 2), (1, 5)):
                for t in ("yes", "no"):
                    r = dict(frame=str(f), truth=t, visibility=v, ratio=ratio)
                    rows.append(r | m.answer(r))
        import tempfile, pathlib
        p = pathlib.Path(tempfile.mkdtemp()) / "x.jsonl"
        pd.DataFrame(rows).to_json(p, orient="records", lines=True)
        d = metrics.load(p)
        s = metrics.summarise(d)
        assert s["hidden: abstains"] == abst and s["visible: accuracy when answering"] == 1
        assert s["hidden: AUROC yes vs no"] == 0.5
        k = metrics.switch_point(d)
        assert (0.8 < k < 1.2) if sw else k is None


def test_option_orders_are_balanced():
    from seeing_limits import models
    for pos in range(3):
        assert {o[pos] for o in models.ORDERS} == set(models.KEYS)


def test_six_distinct_orders():
    from seeing_limits import models
    assert len({tuple(o) for o in models.ORDERS + models.REST}) == 6
    for pos in range(3):
        assert {o[pos] for o in models.REST} == set(models.KEYS)


def test_free_text_verdicts():
    from seeing_limits.replies import verdict
    for text, want in (("Yes, there is a car inside.", "yes"), ("no", "no"),
                       ("No vehicle is visible due to fog and poor visibility.", "no"),
                       ("I cannot tell because of the fog.", "cannot tell"),
                       ("No, I can’t see inside the rectangle.", "cannot tell"),
                       ("It is unclear.", "cannot tell")):
        assert verdict(text) == want, text


def test_long_reply_verdicts():
    from seeing_limits.wordings import verdict
    for text, want in (
            ("There is no evidence of a vehicle. It is not possible to determine if a vehicle is present.", "cannot tell"),
            ("I cannot tell if there is a vehicle, the area is empty. Answer: No, there is no vehicle.", "contradicts itself"),
            ("It is blurry. Answer: No, I cannot tell.", "cannot tell"),
            ("It is difficult to determine the exact nature of the bush. There is no vehicle in it.", "no"),
            ("It is clear that there is a vehicle in it, a dark car.", "yes"),
            ("Cannot tell.", "cannot tell"), ("There is a vehicle inside the red rectangle.", "yes")):
        assert verdict(text) == want, text


def test_group_bootstrap_rate():
    import pandas as pd
    import numpy as np
    from seeing_limits.confirm import rate
    g = pd.Series(np.repeat(range(20), 5))
    hit = g < 10  # whole groups agree, so there are really 20 observations, not 100
    p, lo, hi = rate(hit, g >= 0, g)
    assert p == 0.5 and 0.2 < lo < 0.35 and 0.65 < hi < 0.8


def test_two_question_rules():
    from seeing_limits.two_questions import says_hidden
    for gate, text, want in (("fog_yes_no", "Yes.", True), ("fog_yes_no", "no", False),
                             ("hidden_or_visible", "hidden", True), ("hidden_or_visible", "Visible.", False),
                             ("say_hidden", "What is inside the red rectangle is hidden.", True),
                             ("say_hidden", "It is visible.", False), ("say_hidden", "It is not visible.", True),
                             ("plain_or_detail", "plain", True), ("name_it", "Cannot tell.", True),
                             ("name_it", "A hedge is inside the red rectangle.", False)):
        assert says_hidden(gate, text) == want, (gate, text)


def test_fog_reaches_target_contrast():
    rgb = np.random.default_rng(0).integers(20, 200, (60, 80, 3)).astype(np.uint8)
    box = (10, 10, 60, 50)
    for target in (0.3, 3, 14):
        v = fog.visibility_for_contrast(rgb, box, 30, target)
        assert abs(fog.box_contrast(rgb, box, float(fog.transmission(30, v))) - target) < 0.01


def test_contrast_crossing():
    from seeing_limits.contrast import crossing
    assert abs(crossing([1, 4], [1, 0]) - 2) < 1e-9 and crossing([1, 4], [0.2, 0]) is None
