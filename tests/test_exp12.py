"""Exp. 12 : détection des seuils d'IC (passage durable au-dessus de 0, interpolé) et adressage des features."""
import numpy as np
import pytest

from experiments.exp12_ic_breadth import crossing, sustained_from

IC = [0.0, 0.05, 0.10, 0.20]


def test_sustained_from_ignores_isolated_early_success():
    assert sustained_from(IC, [True, False, True, True]) == 0.10
    assert sustained_from(IC, [True] * 4) == 0.0
    assert np.isnan(sustained_from(IC, [False, True, True, False]))  # perdu au dernier IC : pas de seuil


def test_crossing_interpolates_last_sign_change():
    assert crossing(IC, [-0.2, -0.1, 0.1, 0.3]) == pytest.approx(0.075)
    assert crossing(IC, [-0.1, 0.1, -0.1, 0.1]) == pytest.approx(0.15)  # bruit : on garde le passage durable
    assert crossing(IC, [0.1, 0.2, 0.3, 0.4]) == 0.0
    assert np.isnan(crossing(IC, [-0.3, -0.2, -0.1, -0.05]))


def test_feature_functions_are_addressable():
    import experiments.exp12_ic_breadth as m
    assert m.h21_ic100.keywords == {"ic": 0.10, "horizon": 21}


def test_holm_nan_excludes_undefined_pvalues_from_family():
    from experiments.exp12_ic_breadth import holm_nan
    out = holm_nan([np.nan, 0.01, 0.04])
    assert np.isnan(out[0]) and out[1:].tolist() == pytest.approx([0.02, 0.04])
