import pandas as pd

from seeing_limits import words


def test_right_answer_depends_on_the_view():
    said = lambda first: {w: first for w in words.WORDS} | {"vehicle": "Yes, there is a vehicle."}
    d = pd.DataFrame([dict(visibility=v, truth="yes", said=said(s)) for v, s in
                      [(10, "I cannot tell."), (80, "I cannot tell."), (None, "There is a vehicle.")]])
    t = words.table(d).loc["completely"]
    assert (t["hidden", "yes"], t["light fog", "yes"], t["clear", "yes"]) == (1, 0, 1)
