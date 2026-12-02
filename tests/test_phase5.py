import numpy as np

from grok.phase5_analysis import chi2_uniform, mean_jaccard


def test_chi2_zero_for_uniform_and_large_for_peaked():
    assert chi2_uniform(np.array([3, 3, 3, 3])) == 0
    assert chi2_uniform(np.array([12, 0, 0, 0])) > 30


def test_jaccard():
    assert mean_jaccard([{1, 2}, {1, 2}]) == 1
    assert mean_jaccard([{1, 2}, {3, 4}]) == 0
    assert abs(mean_jaccard([{1, 2}, {2, 3}]) - 1 / 3) < 1e-12
