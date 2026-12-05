"""Ensemble glissant de Yang et al. (2020) et pré-calcul causal des 5 stratégies de base (Exp. 10).

Les 5 stratégies de base (issues de src/eval/baselines.py) sont :
  0. Cash
  1. 1/N mensuel
  2. Risk Parity 60j (inverse-volatilité 60j)
  3. Min-Var Ledoit-Wolf (Markowitz min-variance long-only 252j)
  4. Momentum 12-1 top-3

Propriété stricte de causalité :
  À la clôture du jour t, les poids cibles w^{(k)}_t et les rendements réalisés r^{(k)}_{1..t}
  ne dépendent QUE des prix et taux sans risque jusqu'au jour t inclus (zéro look-ahead).
  L'exécution de « 1/5 statique » et de « Yang et al. (2020) » se fait dans PortfolioTradingEnv
  au niveau des actifs (ETFs + Cash) avec frais réels de 10 bps sur le turnover net.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.covariance import LedoitWolf

from src.envs.portfolio_env import PortfolioTradingEnv
from src.eval.baselines import (
    REBAL,
    cash,
    equal_weight,
    min_variance,
    momentum_12_1,
    risk_parity,
    run_policy,
)

META_STRATEGIES: tuple[str, ...] = (
    "Cash",
    "1/N mensuel",
    "Risk Parity 60j",
    "Min-Var Ledoit-Wolf",
    "Momentum 12-1 top-3",
)

_FACTORIES = (cash, equal_weight, risk_parity, min_variance, momentum_12_1)


def _alloc_risky(n: int, weights: np.ndarray) -> np.ndarray:
    w = np.zeros(n + 1, dtype=np.float64)
    s = float(np.sum(weights))
    if s > 0 and np.isfinite(s):
        w[1:] = weights / s
    else:
        w[1:] = 1.0 / n
    return w


def compute_causal_strategy_weights(
    close: np.ndarray,
    rp_win: int = 60,
    mv_win: int = 252,
    mom_win: int = 252,
    mom_skip: int = 21,
    mom_k: int = 3,
) -> np.ndarray:
    """Pré-calcule de manière strictement causale les poids cibles (T, 5, N+1) à chaque clôture t.

    Chaque ligne [t, k, :] n'utilise que close[:t+1] (aucune fuite future).
    """
    close = np.asarray(close, dtype=np.float64)
    T, N = close.shape
    K = len(META_STRATEGIES)
    weights = np.zeros((T, K, N + 1), dtype=np.float64)

    ew = _alloc_risky(N, np.ones(N, dtype=np.float64))
    w_cash = np.zeros(N + 1, dtype=np.float64)
    w_cash[0] = 1.0

    # Stratégies 0 (Cash) et 1 (1/N)
    weights[:, 0, :] = w_cash
    weights[:, 1, :] = ew

    lr = np.diff(np.log(close), axis=0)  # lr[i] = log(close[i+1] / close[i])
    ones_n = np.ones(N, dtype=np.float64)
    top_k = min(mom_k, N)

    for t in range(T):
        # 2. Risk Parity inverse-vol 60j : lr[t-rp_win : t] utilise close[t-rp_win : t+1]
        if t < rp_win:
            weights[t, 2, :] = ew
        else:
            sd = lr[t - rp_win: t].std(axis=0)
            inv = 1.0 / np.maximum(sd, 1e-12)
            weights[t, 2, :] = _alloc_risky(N, inv)

        # 3. Markowitz min-variance (Ledoit-Wolf) 252j
        if t < mv_win:
            weights[t, 3, :] = ew
        else:
            cov = LedoitWolf().fit(lr[t - mv_win: t]).covariance_
            try:
                raw_w = np.linalg.solve(cov, ones_n)
            except np.linalg.LinAlgError:
                raw_w = np.linalg.solve(cov + 1e-8 * np.eye(N), ones_n)
            raw_w = np.clip(raw_w, 0.0, None)
            weights[t, 3, :] = _alloc_risky(N, raw_w)

        # 4. Momentum 12-1 top-k
        if t < mom_win:
            weights[t, 4, :] = ew
        else:
            mom = close[t - mom_skip] / close[t - mom_win] - 1.0
            idx = np.argsort(mom)[-top_k:]
            w_mom = np.zeros(N, dtype=np.float64)
            w_mom[idx] = 1.0 / top_k
            weights[t, 4, :] = _alloc_risky(N, w_mom)

    return weights


def precompute_base_strategies(
    open_: np.ndarray,
    close: np.ndarray,
    rf: np.ndarray,
    tickers: list[str] | tuple[str, ...],
    fee: float = 0.001,
) -> dict[str, np.ndarray | tuple[str, ...]]:
    """Pré-calcule poids cibles causaux (T, 5, N+1) et séries causales réalisées (valeurs, rendements, excès).

    À tout instant t :
      - target_weights[t] ne dépend que de close[:t+1]
      - strategy_values[t], strategy_returns[t], strategy_excess[t] ne dépendent que de
        open[:t+1], close[:t+1], rf[:t] (simulés dans PortfolioTradingEnv depuis t=0).
    """
    open_ = np.asarray(open_, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    rf = np.asarray(rf, dtype=np.float64)
    T = len(close)
    K = len(META_STRATEGIES)

    target_weights = compute_causal_strategy_weights(close)
    dummy_feats = np.zeros((T, 1), dtype=np.float32)

    strat_values = np.ones((T, K), dtype=np.float64)
    strat_returns = np.zeros((T, K), dtype=np.float64)
    strat_excess = np.zeros((T, K), dtype=np.float64)

    for k, factory in enumerate(_FACTORIES):
        env = PortfolioTradingEnv(open_, close, rf, dummy_feats, fee=fee, start=0, end=T)
        out = run_policy(env, factory(close, list(tickers)))
        v = out["values"]
        strat_values[:, k] = v
        r = np.zeros(T, dtype=np.float64)
        r[1:] = v[1:] / v[:-1] - 1.0
        strat_returns[:, k] = r
        ex = np.zeros(T, dtype=np.float64)
        ex[1:] = r[1:] - rf[:-1]
        strat_excess[:, k] = ex

    return {
        "names": META_STRATEGIES,
        "target_weights": target_weights,      # (T, 5, N+1)
        "strategy_values": strat_values,       # (T, 5)
        "strategy_returns": strat_returns,     # (T, 5)
        "strategy_excess": strat_excess,       # (T, 5)
    }


def yang_meta_weights(
    strategy_excess: np.ndarray,
    t: int,
    lookback: int = 63,
    mode: str = "argmax",
    temperature: float = 1.0,
    periods: int = 252,
) -> np.ndarray:
    """Calcule les méta-poids alpha_t (5,) selon Yang et al. (2020) sur la fenêtre causale [t-lookback+1 .. t].

    - mode="argmax"  : sélectionne la stratégie au meilleur Sharpe réalisé (Yang et al. 2020 strict).
    - mode="softmax" : pondération douce softmax(Sharpe / temperature).
    Cash a un excès de rendement nul (std ~ 0) -> Sharpe = 0.0 (refuge naturel en marché baissier).
    """
    if mode not in ("argmax", "softmax"):
        raise ValueError(f"mode inconnu : {mode!r} (attendu 'argmax' ou 'softmax')")
    K = strategy_excess.shape[1]
    if t < lookback:
        return np.full(K, 1.0 / K, dtype=np.float64)

    win = strategy_excess[t - lookback + 1: t + 1]  # strictly <= t
    sr = np.zeros(K, dtype=np.float64)
    scale = math.sqrt(periods)
    for k in range(K):
        col = win[:, k]
        sd = float(col.std(ddof=1))
        if sd > 1e-8:
            sr[k] = float(np.clip(col.mean() / sd * scale, -10.0, 10.0))
        else:
            sr[k] = 0.0

    if mode == "argmax":
        alpha = np.zeros(K, dtype=np.float64)
        alpha[int(np.argmax(sr))] = 1.0
        return alpha

    z = (sr - sr.max()) / max(float(temperature), 1e-6)
    e = np.exp(z)
    return e / e.sum()


def equal_five_policy(precomp: dict, rebal: int = REBAL):
    """Baseline contrôle 1/5 statique : moyenne équipondérée mensuelle des 5 stratégies dans PortfolioTradingEnv."""
    tw = precomp["target_weights"]

    def fn(env: PortfolioTradingEnv):
        if (env.t - env.history["t"][0]) % rebal == 0:
            w = tw[env.t].mean(axis=0)
            return w / w.sum()
        return None

    return fn


def yang_ensemble_policy(
    precomp: dict,
    lookback: int = 63,
    rebal: int = REBAL,
    mode: str = "argmax",
    temperature: float = 1.0,
):
    """Politique Yang et al. (2020) exécutée mensuellement au niveau actifs dans PortfolioTradingEnv."""
    tw = precomp["target_weights"]
    ex = precomp["strategy_excess"]

    def fn(env: PortfolioTradingEnv):
        if (env.t - env.history["t"][0]) % rebal == 0:
            alpha = yang_meta_weights(ex, env.t, lookback=lookback, mode=mode, temperature=temperature)
            w = alpha @ tw[env.t]
            return w / w.sum()
        return None

    return fn
