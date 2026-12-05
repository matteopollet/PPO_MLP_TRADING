"""Environnement de méta-allocation RL mensuelle sur 5 stratégies (Phase 5, Exp. 10).

Mécanique financière exacte :
  - Pas de décision mensuel (rebal_freq = 21 jours de bourse).
  - Action sur le simplexe Delta^4 (5 stratégies) via logits centrés + softmax(z / tau),
    sans bande de non-trading rigide bloquante.
  - Les méta-poids alpha_t combinent les poids actifs causaux des 5 stratégies :
        w_target_t = sum_{k=1}^5 alpha_{k, t} * w^{(k)}_t
  - Exécution simulée jour par jour dans la même convention que PortfolioTradingEnv :
    * jour 1 (t -> t+1) : gap overnight (cash x (1+rf)), rééquilibrage à open[t+1] au niveau
      des actifs (10 ETFs + Cash) avec frais réels 10 bps sur le turnover net, puis intraday ;
    * jours 2..rebal_freq : drift naturel sans aucun ordre ni frais.
  - Fin d'épisode : terminated=False, truncated=True (pas de biais de bootstrapping !).
  - Observations compactes (33 dims), toutes strictement causales et bornées dans [-5, 5] :
    VIX, dVIX, diff(20)/diff(60) de T10Y2Y et DGS3MO (sans niveau brut), turbulence causale,
    rendements & volatilités 21j/63j des 5 stratégies, méta-poids courants, drawdown courant.
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.eval.yang_ensemble import META_STRATEGIES, precompute_base_strategies


def _centered_softmax(action: np.ndarray, tau: float) -> np.ndarray:
    a = np.asarray(action, dtype=np.float64)
    z = (a - a.mean()) / max(float(tau), 1e-6)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def compute_causal_turbulence(close: np.ndarray, win: int = 252, z_win: int = 252) -> np.ndarray:
    """Indice de turbulence de marché (Kritzman & Li 2010 / Yang et al. 2020), strictement causal.

    À la clôture t : distance de Mahalanobis au carré du rendement r_t par rapport à la moyenne
    et covariance estimées sur [t-win .. t-1], puis z-score glissant causal sur log1p(d_t).
    """
    close = np.asarray(close, dtype=np.float64)
    T, N = close.shape
    lr = np.diff(np.log(close), axis=0)  # lr[i] = log(close[i+1] / close[i])
    raw = np.zeros(T, dtype=np.float64)
    reg = 1e-6 * np.eye(N, dtype=np.float64)

    start_t = win + 1
    for t in range(start_t, T):
        hist = lr[t - 1 - win: t - 1]  # strictement antérieur au jour t
        r_t = lr[t - 1]                    # rendement close[t-1] -> close[t]
        mu = hist.mean(axis=0)
        cov = np.cov(hist, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]], dtype=np.float64)
        diff = r_t - mu
        try:
            d = float(diff @ np.linalg.solve(cov + reg, diff)) / N
        except np.linalg.LinAlgError:
            d = 0.0
        raw[t] = math.log1p(max(0.0, d))

    out = np.zeros(T, dtype=np.float64)
    for t in range(start_t + 20, T):
        lo = max(start_t, t - z_win + 1)
        seg = raw[lo: t + 1]
        sd = float(seg.std(ddof=1))
        if sd > 1e-8:
            out[t] = (raw[t] - float(seg.mean())) / sd
    return np.clip(out, -5.0, 5.0)


def build_meta_features(
    ds: dict,
    precomp: dict | None = None,
    fee: float = 0.001,
) -> tuple[dict, np.ndarray, list[str]]:
    """Construit (precomp, features_marche_et_strategies (T, 27), feature_names), 100 % causal et borné [-5, 5]."""
    open_ = np.asarray(ds["open"], dtype=np.float64)
    close = np.asarray(ds["close"], dtype=np.float64)
    rf = np.asarray(ds["rf"], dtype=np.float64)
    T = len(close)
    tickers = ds.get("tickers", [f"A{i}" for i in range(close.shape[1])])

    if precomp is None:
        precomp = precompute_base_strategies(open_, close, rf, tickers, fee=fee)

    # 1. Macro stationnaire et causale (6 features) : VIX, dVIX, diff(20)/diff(60) de T10Y2Y et DGS3MO
    feat_names = list(ds.get("feature_names", []))
    raw_feats = np.asarray(ds["features"], dtype=np.float64)

    def _col(name: str) -> np.ndarray:
        if name in feat_names:
            return raw_feats[:, feat_names.index(name)].copy()
        return np.zeros(T, dtype=np.float64)

    def _causal_diff(arr: np.ndarray, lag: int) -> np.ndarray:
        d = np.zeros(T, dtype=np.float64)
        if T > lag:
            d[lag:] = arr[lag:] - arr[:-lag]
        return d

    vix_z = _col("vix_z")
    vix_chg5 = _col("vix_chg5")
    t10y2y = _col("t10y2y")          # déjà en points de % (FRED shift(1))
    dgs3mo_pct = _col("dgs3mo") * 2.0  # DGS3MO en points de % (FRED shift(1))

    # Variations diff(20) et diff(60) (pas de niveau brut -> élimine le covariate shift de régime de taux !)
    t10y2y_d20 = _causal_diff(t10y2y, 20) * 2.0
    t10y2y_d60 = _causal_diff(t10y2y, 60) * 1.5
    dgs3mo_d20 = _causal_diff(dgs3mo_pct, 20) * 2.0
    dgs3mo_d60 = _causal_diff(dgs3mo_pct, 60) * 1.5

    # 2. Turbulence de marché causale (1 feature)
    turb = compute_causal_turbulence(close)

    cols: list[np.ndarray] = [vix_z, vix_chg5, t10y2y_d20, t10y2y_d60, dgs3mo_d20, dgs3mo_d60, turb]
    names: list[str] = [
        "vix_z", "vix_chg5", "t10y2y_diff20", "t10y2y_diff60",
        "dgs3mo_diff20", "dgs3mo_diff60", "turbulence_z",
    ]

    # 3. Rendements et volatilités 21j / 63j des 5 stratégies (20 features), strictement causaux
    sv = precomp["strategy_values"]   # (T, 5)
    sr = precomp["strategy_returns"]  # (T, 5)
    K = sv.shape[1]
    sqrt252 = math.sqrt(252.0)

    for k in range(K):
        ret21 = np.zeros(T, dtype=np.float64)
        ret63 = np.zeros(T, dtype=np.float64)
        vol21 = np.zeros(T, dtype=np.float64)
        vol63 = np.zeros(T, dtype=np.float64)
        if T > 21:
            ret21[21:] = sv[21:, k] / sv[:-21, k] - 1.0
        if T > 63:
            ret63[63:] = sv[63:, k] / sv[:-63, k] - 1.0
        for t in range(21, T):
            vol21[t] = sr[t - 20: t + 1, k].std(ddof=1) * sqrt252
        for t in range(63, T):
            vol63[t] = sr[t - 62: t + 1, k].std(ddof=1) * sqrt252

        cols.extend([ret21 * 10.0, ret63 * 5.0, vol21 * 5.0, vol63 * 5.0])
        sname = f"s{k}"
        names.extend([f"{sname}_ret21", f"{sname}_ret63", f"{sname}_vol21", f"{sname}_vol63"])

    mat = np.column_stack(cols)
    mat = np.nan_to_num(mat, nan=0.0, posinf=5.0, neginf=-5.0)
    mat = np.clip(mat, -5.0, 5.0).astype(np.float32)
    return precomp, mat, names


class MetaPortfolioEnv(gym.Env):
    """Environnement Gymnasium de méta-allocation mensuelle sur 5 stratégies de base.

    - Action : Box(-1, 1, shape=(5,)) -> logits centrés -> softmax(z / tau) (tau=0.2 -> atteint >99.9 %
      sur n'importe quelle stratégie, zéro compression artificielle).
    - Observation : Box(-5, 5, shape=(33,)) -> [macro/régime (7), stratégies (20), alpha (5), dd (1)].
    - Fin d'épisode : terminated=False, truncated=True (conforme Gymnasium, sans biais de bootstrapping).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        open_: np.ndarray,
        close: np.ndarray,
        rf: np.ndarray,
        meta_features: np.ndarray,
        strategy_weights: np.ndarray,
        fee: float = 0.001,
        tau: float = 0.2,
        rebal_freq: int = 21,
        start: int = 0,
        end: int | None = None,
        random_start: bool = False,
        episode_len: int | None = None,
        turnover_penalty: float = 0.0,
        dd_lambda: float = 0.0,
        strategy_names: tuple[str, ...] = META_STRATEGIES,
    ):
        super().__init__()
        self.open = np.asarray(open_, dtype=np.float64)
        self.close = np.asarray(close, dtype=np.float64)
        self.rf = np.asarray(rf, dtype=np.float64)
        self.meta_features = np.clip(np.asarray(meta_features, dtype=np.float32), -5.0, 5.0)
        self.strategy_weights = np.asarray(strategy_weights, dtype=np.float64)

        T, N = self.close.shape
        K = self.strategy_weights.shape[1]
        assert self.open.shape == (T, N) and self.rf.shape == (T,)
        assert self.meta_features.shape[0] == T
        assert self.strategy_weights.shape == (T, K, N + 1)

        self.N = N
        self.K = K
        self.fee = float(fee)
        self.tau = float(tau)
        self.rebal_freq = int(rebal_freq)
        self.start = int(start)
        self.end = T if end is None else int(end)
        self.random_start = bool(random_start)
        self.episode_len = episode_len
        self.turnover_penalty = float(turnover_penalty)
        self.dd_lambda = float(dd_lambda)
        self.strategy_names = tuple(strategy_names)

        assert 0 <= self.start < self.end - 1 <= T - 1
        assert self.rebal_freq >= 1
        assert episode_len is None or 1 <= episode_len <= self.end - 1 - self.start

        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.K,), dtype=np.float32)
        obs_dim = self.meta_features.shape[1] + self.K + 1
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(obs_dim,), dtype=np.float32)

    @classmethod
    def from_dataset(
        cls,
        ds: dict,
        precomp: dict | None = None,
        meta_features: np.ndarray | None = None,
        fee: float = 0.001,
        **kwargs,
    ) -> "MetaPortfolioEnv":
        """Construit directement un MetaPortfolioEnv depuis un dataset build_dataset()."""
        if precomp is None or meta_features is None:
            precomp, meta_features, _ = build_meta_features(ds, precomp=precomp, fee=fee)
        return cls(
            ds["open"], ds["close"], ds["rf"],
            meta_features=meta_features,
            strategy_weights=precomp["target_weights"],
            fee=fee,
            strategy_names=precomp["names"],
            **kwargs,
        )

    def _obs(self) -> np.ndarray:
        f = self.meta_features[self.t]
        alpha_f = self.alpha.astype(np.float32)
        dd_f = np.array([min(5.0, max(0.0, self.dd * 5.0))], dtype=np.float32)
        return np.clip(np.concatenate([f, alpha_f, dd_f]), -5.0, 5.0).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self.random_start and self.episode_len:
            self.t = int(self.np_random.integers(self.start, self.end - self.episode_len))
        else:
            self.t = self.start
        self.last = self.t + self.episode_len if self.episode_len else self.end - 1

        # Portefeuille initial : 100 % Cash (stratégie 0 = Cash)
        self.w = np.zeros(self.N + 1, dtype=np.float64)
        self.w[0] = 1.0
        self.alpha = np.zeros(self.K, dtype=np.float64)
        self.alpha[0] = 1.0
        self.value = 1.0
        self.peak = 1.0
        self.dd = 0.0

        self.history = {
            "t": [self.t],
            "value": [1.0],
            "weights": [self.w.copy()],
            "turnover": [0.0],
            "cost": [0.0],
        }
        self.meta_history = {
            "t": [self.t],
            "alpha": [self.alpha.copy()],
            "reward": [0.0],
        }
        return self._obs(), {"value": 1.0, "turnover": 0.0, "cost": 0.0, "alpha": self.alpha.copy()}

    def _step_one_day(self, w_target: np.ndarray | None) -> tuple[float, float]:
        """Exécute un jour exact (identique à PortfolioTradingEnv.step_weights)."""
        t, t1 = self.t, self.t + 1
        v0 = self.value

        # 1. overnight close[t] -> open[t+1]
        y_ov = np.concatenate([[1.0 + self.rf[t]], self.open[t1] / self.close[t]])
        g_ov = float(y_ov @ self.w)
        w_drift = y_ov * self.w / g_ov
        v = v0 * g_ov

        # 2. rééquilibrage à open[t+1] au niveau des actifs (jour 1 du mois seulement)
        if w_target is None:
            w = w_drift
            turnover = 0.0
            cost = 0.0
        else:
            w = w_target
            turnover = float(np.abs(w[1:] - w_drift[1:]).sum())
            cost = self.fee * turnover
            v *= 1.0 - cost

        # 3. intraday open[t+1] -> close[t+1]
        y_id = np.concatenate([[1.0], self.close[t1] / self.open[t1]])
        g_id = float(y_id @ w)
        self.w = y_id * w / g_id
        v *= g_id

        self.value = v
        self.t = t1
        self.peak = max(self.peak, v)
        self.dd = 1.0 - v / self.peak

        h = self.history
        h["t"].append(t1)
        h["value"].append(v)
        h["weights"].append(w.copy())
        h["turnover"].append(turnover)
        h["cost"].append(cost)
        return turnover, cost

    def step(self, action):
        alpha = _centered_softmax(action, self.tau)
        # Combinaison convexe des poids actifs des 5 stratégies à la clôture t (strictement causal)
        w_target = alpha @ self.strategy_weights[self.t]
        w_target = np.clip(w_target, 0.0, None)
        s = float(w_target.sum())
        w_target = w_target / s if s > 0 else np.eye(self.N + 1, dtype=np.float64)[0]

        v_start = self.value
        dd_start = self.dd
        n_days = min(self.rebal_freq, self.last - self.t)

        tot_turnover = 0.0
        tot_cost = 0.0
        for d in range(n_days):
            to, co = self._step_one_day(w_target if d == 0 else None)
            tot_turnover += to
            tot_cost += co

        self.alpha = alpha
        reward = float(np.log(max(self.value, 1e-12) / max(v_start, 1e-12)))
        if self.dd_lambda > 0.0:
            reward -= self.dd_lambda * max(0.0, self.dd - dd_start)
        if self.turnover_penalty > 0.0:
            reward -= self.turnover_penalty * tot_turnover

        self.meta_history["t"].append(self.t)
        self.meta_history["alpha"].append(alpha.copy())
        self.meta_history["reward"].append(reward)

        # IMPORTANT : fin de fenêtre temporelle => truncated=True, terminated=False (pas de biais de bootstrapping)
        terminated = False
        truncated = bool(self.t >= self.last)
        info = {
            "value": float(self.value),
            "turnover": float(tot_turnover),
            "cost": float(tot_cost),
            "alpha": alpha.copy(),
            "n_days": int(n_days),
        }
        return self._obs(), float(reward), terminated, truncated, info
