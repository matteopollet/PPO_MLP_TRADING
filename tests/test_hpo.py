import numpy as np
from stable_baselines3 import PPO

from experiments.exp8_hpo import flat, sample
from src.envs.portfolio_env import PortfolioTradingEnv


def test_sample_reproducible_and_in_bounds():
    a = [flat(sample(np.random.default_rng(0))) for _ in range(1)]
    b = [flat(sample(np.random.default_rng(0))) for _ in range(1)]
    assert a == b
    rng = np.random.default_rng(1)
    for _ in range(50):
        f = flat(sample(rng))
        assert 0.5 <= f["tau"] <= 5 and 0 <= f["trade_band"] <= 0.3 and -2 <= f["log_std_init"] <= 0
        assert 1e-5 <= f["learning_rate"] <= 1e-3 and f["n_steps"] % f["batch_size"] == 0
        assert f["reward"] == "log"  # la récompense reste celle de BASE


def test_sampled_configs_build_with_sb3():
    rng = np.random.default_rng(2)
    T, N = 300, 3
    env_args = (np.ones((T, N)), np.ones((T, N)), np.zeros(T), np.zeros((T, 4)))
    for _ in range(10):
        cfg = sample(rng)
        env = PortfolioTradingEnv(*env_args, **cfg["env_kwargs"])
        PPO("MlpPolicy", env, policy_kwargs=cfg["policy_kwargs"], **cfg["algo_kwargs"])
