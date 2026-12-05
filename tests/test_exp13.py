"""Exp. 13 : les facteurs n'utilisent que les prix connus à la clôture de t, et l'IC est bien défini."""
import numpy as np
import pytest

from experiments.exp13_factors import FACTORS, daily_ic, forward_returns, newey_west_t, zscore_cs


def _close(T=600, N=6, seed=0):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0))


@pytest.mark.parametrize("name", list(FACTORS))
def test_factor_has_no_look_ahead(name):
    close = _close()
    f0 = FACTORS[name](close)
    for t in (300, 450, 560):
        c = close.copy()
        c[t + 1:] *= np.random.default_rng(t).uniform(0.5, 2.0, c[t + 1:].shape)  # futur perturbé
        f1 = FACTORS[name](c)
        np.testing.assert_array_equal(f1[:t + 1], f0[:t + 1])
        assert not np.allclose(f1[t + 30:], f0[t + 30:])  # le facteur dépend bien des prix (test non vide)
    assert np.isfinite(f0[260:]).all()


def test_factor_values():
    close = _close()
    t = 400
    np.testing.assert_allclose(FACTORS["mom_12_1"](close)[t], close[t - 21] / close[t - 252] - 1)
    np.testing.assert_allclose(FACTORS["rev_1m"](close)[t], -(close[t] / close[t - 21] - 1))
    np.testing.assert_allclose(FACTORS["lowvol"](close)[t], -np.diff(np.log(close[t - 60:t + 1]), axis=0).std(0, ddof=1))
    np.testing.assert_allclose(FACTORS["high52"](close)[t], close[t] / close[t - 251:t + 1].max(0) - 1)


def test_ic_definition():
    opn = _close(seed=1)
    fwd = forward_returns(opn, 5)
    np.testing.assert_allclose(fwd[10], opn[16] / opn[11] - 1)  # Open[t+1] -> Open[t+1+h]
    assert np.isnan(fwd[-6:]).all()
    ic = daily_ic(fwd, fwd)
    np.testing.assert_allclose(ic[:-6], 1.0)
    np.testing.assert_allclose(daily_ic(-fwd, fwd)[:-6], -1.0)
    z = zscore_cs(FACTORS["mom_12_1"](opn))
    assert np.isfinite(z).all() and (z[:252] == 0).all()


def test_newey_west_reduces_to_iid_t_without_lags():
    x = np.random.default_rng(0).normal(0.1, 1, 500)
    assert newey_west_t(x, 0) == pytest.approx(x.mean() / x.std() * np.sqrt(len(x)))
    ma = np.convolve(np.random.default_rng(1).normal(0.05, 1, 2000), np.ones(10), "valid")  # MA(9) chevauchant
    assert abs(newey_west_t(ma, 10)) < abs(newey_west_t(ma, 0))
