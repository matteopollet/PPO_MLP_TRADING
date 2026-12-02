"""Entraînement / évaluation PPO-MLP sur PortfolioTradingEnv (split chronologique)."""
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from src.envs.portfolio_env import PortfolioTradingEnv

SPLITS = {"train": ("2010-01-01", "2018-12-31"),
          "val": ("2019-01-01", "2021-12-31"),
          "test": ("2022-01-01", "2100-01-01")}


def split_bounds(dates, split):
    a, b = SPLITS[split]
    idx = np.where((dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b)))[0]
    return int(idx[0]), int(idx[-1]) + 1


def make_env(ds, split, **kw):
    start, end = split_bounds(ds["dates"], split)
    return PortfolioTradingEnv(ds["open"], ds["close"], ds["rf"], ds["features"], start=start, end=end, **kw)


def train_ppo(ds, seed=0, timesteps=200_000, reward="log", dd_lambda=0.0, fee=0.001, verbose=0):
    # épisodes d'un an tirés au hasard dans le train : plus de diversité de régimes qu'un seul long épisode
    env = make_env(ds, "train", reward=reward, dd_lambda=dd_lambda, fee=fee, random_start=True, episode_len=252)
    model = PPO("MlpPolicy", env, seed=seed, n_steps=2048, batch_size=256, learning_rate=3e-4,
                gamma=0.99, ent_coef=0.0, policy_kwargs=dict(net_arch=[64, 64]), verbose=verbose)
    return model.learn(timesteps)


def run_agent(model, env):
    """Rollout déterministe sur toute la période de l'env ; même format que baselines.run_policy."""
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(action)
        done = term or trunc
    h = env.history
    return {"values": np.asarray(h["value"]), "weights": np.asarray(h["weights"]),
            "turnover": np.asarray(h["turnover"]), "t": np.asarray(h["t"])}
