"""Environnement d'allocation de portefeuille long-only (cash + N actifs).

Convention temporelle (t = jour de bourse) :
  décision à la clôture de t, exécutée à l'ouverture de t+1.
  1. gap overnight close[t] -> open[t+1] encaissé par les anciens poids, cash x (1 + rf[t]) ; drift.
  2. rééquilibrage à open[t+1] vers les poids cibles ; coût = fee * sum_i |w_cible_i - w_drift_i|
     sur les actifs risqués uniquement (cash exclu) ; V *= (1 - coût).
  3. intraday open[t+1] -> close[t+1] encaissé par les nouveaux poids (cash : 0) ; drift.

Récompenses (Exp. 2) :
  log        : ln(V_{t+1}/V_t), net de frais
  log_dd     : log - dd_lambda * hausse du drawdown
  excess_1n  : log - log-rendement d'un 1/N rebalancé quotidiennement sans frais
  diffsr     : Differential Sharpe Ratio (Moody & Saffell 2001), EMA eta = 1/252
Toutes : - turnover_penalty * turnover (pénalité en plus des frais réels).
trade_band : si ||w_cible - w_drift||_1 < trade_band, aucun ordre (bande de non-rebalancement).
window : l'observation empile les features des `window` derniers jours (pour CNN / EIIE / LSTM).
truncate : la fin d'épisode est signalée comme une limite de temps (truncated=True, la valeur est bootstrapée)
  au lieu d'un état terminal. Défaut False = comportement des Phases 1-4.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces


def softmax(x):
    z = np.exp(x - x.max())
    return z / z.sum()


class PortfolioTradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, open, close, rf, features, fee=0.001, tau=0.2, reward="log", dd_lambda=0.0,
                 start=0, end=None, random_start=False, episode_len=None, turnover_penalty=0.0,
                 trade_band=0.0, window=1, truncate=False):
        assert reward in ("log", "log_dd", "excess_1n", "diffsr")
        # comptabilité en float64 (valeur exacte sur des milliers de pas), observations en float32
        self.open = np.asarray(open, dtype=np.float64)
        self.close = np.asarray(close, dtype=np.float64)
        self.rf = np.asarray(rf, dtype=np.float64)
        self.features = np.asarray(features, dtype=np.float32)
        T, N = self.close.shape
        assert self.open.shape == (T, N) and self.rf.shape == (T,) and len(self.features) == T
        self.N, self.fee, self.tau, self.reward_type, self.dd_lambda = N, fee, tau, reward, dd_lambda
        self.turnover_penalty, self.trade_band, self.window = turnover_penalty, trade_band, window
        self.truncate = truncate
        start = max(start, window - 1)  # il faut `window` jours d'historique
        self.start, self.end = start, T if end is None else end
        self.random_start, self.episode_len = random_start, episode_len
        assert 0 <= start < self.end - 1 <= T - 1
        assert episode_len is None or 1 <= episode_len <= self.end - 1 - start

        self.action_space = spaces.Box(-1.0, 1.0, (N + 1,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.features.shape[1] * window + N + 1,), dtype=np.float32)

    def _obs(self):
        f = self.features[self.t - self.window + 1:self.t + 1].ravel()
        return np.concatenate([f, self.w.astype(np.float32)])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.random_start and self.episode_len:
            self.t = int(self.np_random.integers(self.start, self.end - self.episode_len))
        else:
            self.t = self.start
        self.last = self.t + self.episode_len if self.episode_len else self.end - 1
        self.w = np.zeros(self.N + 1)
        self.w[0] = 1.0  # départ 100 % cash
        self.value, self.peak, self.dd = 1.0, 1.0, 0.0
        self.A, self.B = 0.0, 0.0  # moments EMA du DiffSR
        self.history = {"t": [self.t], "value": [1.0], "weights": [self.w.copy()],
                        "turnover": [0.0], "cost": [0.0], "reward": [0.0]}
        return self._obs(), {"value": 1.0, "turnover": 0.0, "cost": 0.0}

    def step(self, action):
        return self.step_weights(softmax(np.asarray(action, dtype=np.float64) / self.tau))

    def step_weights(self, w):
        """w=None : pas d'ordre, on garde les poids driftés (aucun frais)."""
        t, t1 = self.t, self.t + 1
        v0 = self.value

        # 1. overnight avec les anciens poids
        y = np.concatenate([[1 + self.rf[t]], self.open[t1] / self.close[t]])
        g = y @ self.w
        w_drift = y * self.w / g
        v = v0 * g
        w = w_drift if w is None else np.asarray(w, dtype=np.float64)
        assert w.shape == (self.N + 1,) and w.min() >= 0 and abs(w.sum() - 1) < 1e-6
        if np.abs(w[1:] - w_drift[1:]).sum() < self.trade_band:
            w = w_drift
        # 2. rééquilibrage à l'ouverture
        turnover = float(np.abs(w[1:] - w_drift[1:]).sum())
        cost = self.fee * turnover
        v *= 1 - cost
        # 3. intraday avec les nouveaux poids
        y = np.concatenate([[1.0], self.close[t1] / self.open[t1]])
        g = y @ w
        self.w = y * w / g
        v *= g

        self.value, self.t = v, t1
        r = float(np.log(v / v0))
        self.peak = max(self.peak, v)
        dd = 1 - v / self.peak
        if self.reward_type == "log_dd":
            r -= self.dd_lambda * max(0.0, dd - self.dd)
        elif self.reward_type == "excess_1n":
            r -= float(np.log(np.mean(self.close[t1] / self.close[t])))
        elif self.reward_type == "diffsr":
            R, eta = v / v0 - 1, 1 / 252
            var = self.B - self.A ** 2
            dA, dB = R - self.A, R * R - self.B
            # pas de signal tant que la variance EMA n'est pas estimée
            r = float(np.clip((self.B * dA - 0.5 * self.A * dB) / var ** 1.5, -5, 5)) * 0.01 if var > 1e-10 else 0.0
            self.A += eta * dA
            self.B += eta * dB
        r -= self.turnover_penalty * turnover
        self.dd = dd

        h = self.history
        for k, x in (("t", t1), ("value", v), ("weights", w.copy()), ("turnover", turnover),
                     ("cost", cost), ("reward", r)):
            h[k].append(x)
        done = t1 >= self.last
        return self._obs(), r, done and not self.truncate, done and self.truncate, {"value": v, "turnover": turnover, "cost": cost}
