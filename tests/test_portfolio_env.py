import numpy as np
from stable_baselines3.common.env_checker import check_env

from src.envs.portfolio_env import PortfolioTradingEnv

T, N, F = 60, 3, 4


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.005, (T, N)))
    rf = np.full(T, 0.0001) + rng.uniform(0, 1e-4, T)
    feats = rng.normal(size=(T, F))
    return open_, close, rf, feats


def run_constant(env, w):
    env.reset()
    done = False
    while not done:
        _, _, done, _, info = env.step_weights(w)
    return info["value"]


def test_check_env():
    check_env(PortfolioTradingEnv(*make_data()))
    check_env(PortfolioTradingEnv(*make_data(), reward="log_dd", dd_lambda=1.0, random_start=True, episode_len=20))


def test_all_cash():
    o, c, rf, f = make_data()
    env = PortfolioTradingEnv(o, c, rf, f, start=5, end=50)
    v = run_constant(env, np.eye(N + 1)[0])
    assert np.isclose(v, np.prod(1 + rf[5:49]), rtol=1e-12)


def test_buy_and_hold_single_asset():
    o, c, rf, f = make_data()
    s, e, i = 5, 50, 2
    env = PortfolioTradingEnv(o, c, rf, f, fee=0.0, start=s, end=e)
    v = run_constant(env, np.eye(N + 1)[i + 1])
    # 1er pas : cash rémunéré une nuit, achat à open[s+1], puis détention jusqu'à close[e-1]
    expected = (1 + rf[s]) * c[e - 1, i] / o[s + 1, i]
    assert np.isclose(v, expected, rtol=1e-12)
    assert np.isclose(env.history["value"][-1], expected, rtol=1e-12)


def test_fee_one_rebalance():
    o, c, rf, f = make_data()
    fee, s = 0.001, 5
    env = PortfolioTradingEnv(o, c, rf, f, fee=fee, start=s)
    env.reset()
    w = np.array([0.4, 0.3, 0.2, 0.1])
    _, r, _, _, info = env.step_weights(w)
    assert np.isclose(info["turnover"], 0.6)  # depuis 100 % cash, cash exclu du turnover
    assert np.isclose(info["cost"], fee * 0.6)
    expected = (1 + rf[s]) * (1 - fee * 0.6) * (w @ np.concatenate([[1], c[s + 1] / o[s + 1]]))
    assert np.isclose(info["value"], expected, rtol=1e-12)
    assert np.isclose(r, np.log(expected))
    # même cible au pas suivant : seul le drift est retradé, coût bien plus faible
    _, _, _, _, info2 = env.step_weights(w)
    assert 0 < info2["cost"] < info["cost"] / 10


def test_weights_sum_to_one_and_history():
    env = PortfolioTradingEnv(*make_data(), reward="log_dd", dd_lambda=2.0, random_start=True, episode_len=15)
    obs, _ = env.reset(seed=1)
    done, n = False, 0
    while not done:
        obs, r, done, _, _ = env.step(env.action_space.sample())
        assert np.isclose(obs[F:].sum(), 1, atol=1e-5) and (obs[F:] >= 0).all()
        assert np.isclose(env.history["weights"][-1].sum(), 1)
        n += 1
    assert n == 15 and len(env.history["value"]) == 16
    assert env.history["t"][-1] - env.history["t"][0] == 15


def test_phase2_options():
    o, c, rf, f = make_data()
    for reward in ("excess_1n", "diffsr"):
        check_env(PortfolioTradingEnv(o, c, rf, f, reward=reward))
    # fenêtre : l'observation empile `window` jours, et le départ est décalé d'autant
    env = PortfolioTradingEnv(o, c, rf, f, window=5)
    obs, _ = env.reset()
    assert obs.shape == (5 * f.shape[1] + c.shape[1] + 1,) and env.t == 4
    check_env(env)
    # bande de non-trading : une petite cible proche des poids actuels n'est pas exécutée
    env = PortfolioTradingEnv(o, c, rf, f, trade_band=0.5)
    env.reset()
    w = np.zeros(c.shape[1] + 1); w[0] = 0.8; w[1] = 0.2
    _, _, _, _, info = env.step_weights(w)
    assert info["turnover"] == 0 and env.w[0] == 1
    # pénalité de turnover : récompense = log-rendement - lambda * turnover
    env = PortfolioTradingEnv(o, c, rf, f, turnover_penalty=0.01)
    env.reset()
    w = np.zeros(c.shape[1] + 1); w[1] = 1
    _, r, _, _, info = env.step_weights(w)
    assert np.isclose(r, np.log(info["value"]) - 0.01 * info["turnover"])
