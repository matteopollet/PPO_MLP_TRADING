"""Entraînement / évaluation d'agents SB3 sur PortfolioTradingEnv (split chronologique)."""
import numpy as np
import pandas as pd
from sb3_contrib import RecurrentPPO
from stable_baselines3 import A2C, PPO, SAC

from src.envs.portfolio_env import PortfolioTradingEnv

SPLITS = {"train": ("2010-01-01", "2018-12-31"),
          "val": ("2019-01-01", "2021-12-31"),
          "test": ("2022-01-01", "2100-01-01")}
ALGOS = {"PPO": PPO, "A2C": A2C, "SAC": SAC, "RecurrentPPO": RecurrentPPO}
# hyperparamètres par défaut (les mêmes pour toutes les expériences sauf mention contraire)
DEFAULT_KW = {"PPO": dict(n_steps=2048, batch_size=256, learning_rate=3e-4, gamma=0.99),
              "A2C": dict(n_steps=20, learning_rate=3e-4, gamma=0.99),
              "SAC": dict(learning_rate=3e-4, gamma=0.99, buffer_size=200_000, batch_size=256),
              "RecurrentPPO": dict(n_steps=2048, batch_size=256, learning_rate=3e-4, gamma=0.99)}


def split_bounds(dates, split, start=None, end=None):
    a, b = (start, end) if split is None else SPLITS[split]
    idx = np.where((dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b)))[0]
    return int(idx[0]), int(idx[-1]) + 1


def make_env(ds, split, period=None, **kw):
    """split in SPLITS, ou split=None et period=(date_debut, date_fin) (walk-forward)."""
    start, end = split_bounds(ds["dates"], split, *(period or (None, None)))
    return PortfolioTradingEnv(ds["open"], ds["close"], ds["rf"], ds["features"], start=start, end=end, **kw)


def train_agent(ds, algo="PPO", seed=0, timesteps=200_000, env_kwargs=None, policy_kwargs=None,
                algo_kwargs=None, train_period=None, verbose=0):
    # épisodes d'un an tirés au hasard dans le train : plus de diversité de régimes qu'un seul long épisode
    env = make_env(ds, None if train_period else "train", period=train_period,
                   random_start=True, episode_len=252, **(env_kwargs or {}))
    policy = "MlpLstmPolicy" if algo == "RecurrentPPO" else "MlpPolicy"
    kw = {**DEFAULT_KW[algo], **(algo_kwargs or {})}
    model = ALGOS[algo](policy, env, seed=seed, policy_kwargs=policy_kwargs or dict(net_arch=[64, 64]),
                        verbose=verbose, **kw)
    return model.learn(timesteps)


def train_ppo(ds, seed=0, timesteps=200_000, reward="log", dd_lambda=0.0, fee=0.001, verbose=0, **env_kwargs):
    return train_agent(ds, "PPO", seed, timesteps, dict(reward=reward, dd_lambda=dd_lambda, fee=fee, **env_kwargs),
                       verbose=verbose)


def run_agent(model, env):
    """Rollout déterministe sur toute la période de l'env ; même format que baselines.run_policy."""
    obs, _ = env.reset()
    state, start, done = None, np.ones(1, dtype=bool), False
    while not done:
        # state/episode_start ignorés par les politiques non récurrentes
        action, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
        obs, _, term, trunc, _ = env.step(action)
        start[:] = False
        done = term or trunc
    h = env.history
    return {"values": np.asarray(h["value"]), "weights": np.asarray(h["weights"]),
            "turnover": np.asarray(h["turnover"]), "t": np.asarray(h["t"])}
