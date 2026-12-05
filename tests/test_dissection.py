"""Dissection : règle VIX à 2 paramètres et OLS Newey-West."""
import numpy as np
import pytest

from src.envs.portfolio_env import PortfolioTradingEnv


def test_vix_cash_rule_and_newey_west_ols():
    from experiments.exp_dissection import ols_nw, vix_cash_rule
    from src.eval.baselines import run_policy
    T, N = 60, 2
    close = np.full((T, N), 100.0)
    vix = np.where(np.arange(T) >= 30, 40.0, 12.0)
    env = PortfolioTradingEnv(close, close, np.zeros(T), np.zeros((T, 1)))
    w = run_policy(env, vix_cash_rule(vix, 0.3, 25, N))["weights"]
    assert w[5, 0] == 0 and w[31, 0] == pytest.approx(0.3)  # bascule en cash le lendemain du dépassement
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    b, t, r2 = ols_nw(1 + 2 * X[:, 0] + 0.01 * rng.normal(size=500), X)
    assert b[1] == pytest.approx(2 * X[:, 0].std(), rel=1e-2) and abs(t[2]) < 4 and r2 > 0.99
