import numpy as np

from experiments.runner import _holm


def test_holm_step_down_and_monotone():
    # p triées 0.01, 0.03, 0.04, 0.5 -> x4, x3, x2, x1 = 0.04, 0.09, 0.08, 0.5 -> max cumulé 0.04, 0.09, 0.09, 0.5
    np.testing.assert_allclose(_holm([0.01, 0.04, 0.03, 0.5]), [0.04, 0.09, 0.09, 0.5])
    assert _holm([0.9, 0.8]).max() <= 1
