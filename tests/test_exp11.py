"""Exp. 11 : le signal synthétique a exactement l'IC demandé, et le flag truncate ne change rien par défaut."""
import numpy as np
import pandas as pd
import pytest

from experiments.exp11_synthetic_ic import HORIZON, synthetic_signal
from src.envs.portfolio_env import PortfolioTradingEnv
from src.train import SPLITS, split_bounds


def _market(T=3000, N=3, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods=T)
    opn = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0))
    return opn, dates


@pytest.mark.parametrize("ic", [0.0, 0.02, 0.05, 0.10])
def test_signal_has_exact_ic_on_every_split_and_asset(ic):
    opn, dates = _market()
    sig, fwd = synthetic_signal(opn, dates, ic)
    assert sig.shape == opn.shape and np.isfinite(sig).all()
    # cible = rendement tradable Open[t+1] -> Open[t+1+H] (décision à la clôture de t)
    np.testing.assert_allclose(fwd[10], opn[11 + HORIZON] / opn[11] - 1)
    assert np.isnan(fwd[-HORIZON - 1:]).all() and (sig[-HORIZON - 1:] == 0).all()
    for split in SPLITS:
        a, b = split_bounds(dates, split)
        ok = np.isfinite(fwd[a:b, 0])
        for i in range(opn.shape[1]):
            assert np.corrcoef(sig[a:b][ok, i], fwd[a:b][ok, i])[0, 1] == pytest.approx(ic, abs=1e-6)  # exact au float32 près


def test_same_noise_across_ic_levels():
    opn, dates = _market()
    s0, _ = synthetic_signal(opn, dates, 0.0)
    s1, _ = synthetic_signal(opn, dates, 0.10)
    assert np.corrcoef(s0[:-10, 0], s1[:-10, 0])[0, 1] == pytest.approx(np.sqrt(1 - 0.1 ** 2), abs=1e-3)


def test_truncate_flag_only_changes_done_signal():
    rng = np.random.default_rng(1)
    T, N = 50, 2
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0))
    args = (close, close, np.zeros(T), rng.normal(size=(T, 3)))
    outs = []
    for trunc in (False, True):
        env = PortfolioTradingEnv(*args, truncate=trunc)
        env.reset()
        done, steps = False, []
        while not done:
            o, r, term, tr, _ = env.step(np.zeros(N + 1))
            steps.append((r, term, tr))
            done = term or tr
        outs.append(steps)
    assert [s[0] for s in outs[0]] == [s[0] for s in outs[1]]
    assert outs[0][-1][1:] == (True, False) and outs[1][-1][1:] == (False, True)
