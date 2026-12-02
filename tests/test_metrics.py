import math

import matplotlib
import numpy as np

matplotlib.use("Agg")

from src.envs.portfolio_env import PortfolioTradingEnv
from src.eval.baselines import BASELINES, run_policy, run_random_baseline
from src.eval.metrics import compute_metrics, deflated_sharpe_ratio, drawdown
from src.eval.plots import plot_results, plot_weights


def test_constant_growth():
    v = 1.0004 ** np.arange(253)
    m = compute_metrics(v, np.zeros(253), turnover=np.full(253, 0.1))
    assert abs(m["CAGR"] - (1.0004**252 - 1)) < 1e-9
    assert m["Volatility"] < 1e-12 and m["Max Drawdown"] == 0
    assert math.isnan(m["Sortino"]) and math.isnan(m["Calmar"])
    assert abs(m["Turnover (daily)"] - 0.1) < 1e-12


def test_known_drawdown():
    v = np.array([1, 2, 1, 1.5, 3, 2.4])
    assert np.allclose(drawdown(v), [0, 0, -0.5, -0.25, 0, -0.2])
    assert compute_metrics(v, np.zeros(6))["Max Drawdown"] == -0.5


def test_sharpe_and_dsr():
    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.01, 2520)
    v = np.concatenate([[1], np.cumprod(1 + r)])
    m = compute_metrics(v, np.full(len(v), 0.001))  # rf == drift -> Sharpe ~ 0
    assert abs(m["Sharpe"]) < 0.5
    good = deflated_sharpe_ratio(r, 1)
    assert good > 0.99 and deflated_sharpe_ratio(r, 1000) < good
    assert deflated_sharpe_ratio(rng.normal(0, 0.01, 2520), 100) < 0.5


def _env(T=400, N=10, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(3e-4, 0.01, (T, N)), axis=0)
    open_ = close * (1 + rng.normal(0, 0.002, (T, N)))
    return PortfolioTradingEnv(open_, close, np.full(T, 1e-4), np.zeros((T, 3)), start=0), close


def test_baselines():
    env, close = _env()
    tickers = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "VNQ"]
    res = {}
    for name, factory in BASELINES.items():
        out = run_policy(env, factory(close, tickers))
        assert len(out["values"]) == len(close) and out["weights"].shape == (len(close), 11)
        res[name] = out
    assert np.allclose(res["Cash"]["values"][-1], 1.0001 ** (len(close) - 1))
    assert res["Buy&Hold SPY"]["turnover"][2:].max() == 0
    eq = res["1/N mensuel"]["turnover"]
    assert eq[1] > 0.9 and eq[2:22].max() == 0  # achat initial puis aucun ordre jusqu'au rééquilibrage
    # momentum : exactement 3 actifs une fois 252 jours d'historique disponibles
    assert (res["Momentum 12-1 top-3"]["weights"][253, 1:] > 0).sum() == 3
    plot_results({k: v["values"] for k, v in res.items()}, np.arange(len(close)))
    plot_weights(res["Risk parity inverse-vol 60j"]["weights"], np.arange(len(close)), ["Cash", *tickers])


def test_no_lookahead():
    env, close = _env()
    tickers = [f"A{i}" for i in range(10)]
    a = run_policy(env, BASELINES["Momentum 12-1 top-3"](close, tickers))["weights"]
    future = close.copy()
    future[301:] *= np.linspace(5, 0.2, 10)  # modifie le futur strictement après t=300
    env2, _ = _env()
    b = run_policy(env2, BASELINES["Momentum 12-1 top-3"](future, tickers))["weights"]
    assert np.allclose(a[:301], b[:301])


def test_min_variance_no_lookahead():
    env, close = _env()
    tickers = [f"A{i}" for i in range(10)]
    a = run_policy(env, BASELINES["Markowitz min-variance (Ledoit-Wolf)"](close, tickers))["weights"]
    assert np.allclose(a[253:, 1:].sum(1), 1) and not np.allclose(a[300, 1:], 0.1)  # vraie allocation, pas 1/N
    future = close.copy()
    future[301:] *= np.linspace(5, 0.2, 10)
    env2, _ = _env()
    b = run_policy(env2, BASELINES["Markowitz min-variance (Ledoit-Wolf)"](future, tickers))["weights"]
    assert np.allclose(a[:301], b[:301])


def test_random_baseline():
    m, o = run_random_baseline(lambda: _env()[0], n_seeds=3)
    assert len(o["values"]) == 400 and m["Turnover (daily)"] > 0.1
    m0, _ = run_random_baseline(lambda: _env()[0], n_seeds=3)
    assert m == m0  # seeds fixes -> reproductible
