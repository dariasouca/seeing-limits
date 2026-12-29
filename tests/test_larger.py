import numpy as np

from seeing_limits.larger import paired


def test_paired_difference_resamples_groups():
    a, b = np.zeros(40, bool), np.r_[np.ones(20, bool), np.zeros(20, bool)]
    m, lo, hi = paired(a, b, np.repeat([0, 1], 20))  # two groups that disagree fully: nothing can be concluded
    assert (m, lo, hi) == (.5, 0, 1)
    m, lo, hi = paired(a, b, np.arange(40))
    assert m == .5 and .3 < lo < .4 and .6 < hi < .7
