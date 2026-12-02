"""Baselines déterministes : chaque factory (close, tickers) -> weight_fn(env) -> poids (N+1,), index 0 = cash.
Toutes ne lisent close que jusqu'à env.t inclus (décision à la clôture de t, pas de look-ahead)."""
import numpy as np

REBAL = 21  # ~ 1 mois de bourse


def run_policy(env, weight_fn):
    env.reset()
    done = False
    while not done:
        _, _, term, trunc, _ = env.step_weights(weight_fn(env))
        done = term or trunc
    h = env.history
    return {"values": np.asarray(h["value"]), "weights": np.asarray(h["weights"]),
            "turnover": np.asarray(h["turnover"]), "t": np.asarray(h["t"])}


def _monthly(target):
    """Rééquilibre vers target(env) tous les REBAL pas, sinon None = pas d'ordre (turnover 0)."""
    def fn(env):
        if (env.t - env.history["t"][0]) % REBAL == 0:
            return target(env)
        return None
    return fn


def _alloc(n, idx, ws):
    w = np.zeros(n + 1)
    w[np.asarray(idx) + 1] = ws
    return w


def cash(close, tickers):
    w = np.eye(len(tickers) + 1)[0]
    return lambda env: w


def buy_hold_spy(close, tickers):
    w = _alloc(len(tickers), [tickers.index("SPY")], 1.0)
    return lambda env: w  # 100 % d'un seul actif : aucun turnover après le premier achat


def equal_weight(close, tickers):
    n = len(tickers)
    return _monthly(lambda env: _alloc(n, range(n), 1 / n))


def sixty_forty(close, tickers):
    w = _alloc(len(tickers), [tickers.index("SPY"), tickers.index("TLT")], [0.6, 0.4])
    return _monthly(lambda env: w)


def momentum_12_1(close, tickers, k=3):
    n = len(tickers)

    def target(env):
        t = env.t
        if t < 252:  # historique insuffisant : repli sur 1/N
            return _alloc(n, range(n), 1 / n)
        mom = close[t - 21] / close[t - 252] - 1
        return _alloc(n, np.argsort(mom)[-k:], 1 / k)
    return _monthly(target)


def risk_parity(close, tickers, win=60):
    n = len(tickers)

    def target(env):
        t = env.t
        if t < win:
            return _alloc(n, range(n), 1 / n)
        inv = 1 / np.diff(np.log(close[t - win: t + 1]), axis=0).std(axis=0)
        return _alloc(n, range(n), inv / inv.sum())
    return _monthly(target)


def min_variance(close, tickers, win=252):
    """Markowitz min-variance long-only : forme fermée w ∝ Σ⁻¹1 (Σ Ledoit-Wolf), poids négatifs mis à 0
    puis renormalisés (approximation du vrai optimum sous contrainte long-only)."""
    from sklearn.covariance import LedoitWolf
    n = len(tickers)

    def target(env):
        t = env.t
        if t < win:
            return _alloc(n, range(n), 1 / n)
        cov = LedoitWolf().fit(np.diff(np.log(close[t - win: t + 1]), axis=0)).covariance_
        w = np.clip(np.linalg.solve(cov, np.ones(n)), 0, None)
        return _alloc(n, range(n), w / w.sum())
    return _monthly(target)


def random_policy(seed=0):
    """Poids cibles ~ Dirichlet(1) tirés chaque jour (sanity check du simulateur)."""
    rng = np.random.default_rng(seed)
    return lambda env: rng.dirichlet(np.ones(env.N + 1))


def run_random_baseline(make_env_fn, n_seeds=20):
    """Moyenne des métriques sur n_seeds politiques aléatoires ; courbe = médiane des valeurs."""
    from .metrics import compute_metrics
    runs = [run_policy(make_env_fn(), random_policy(s)) for s in range(n_seeds)]
    env = make_env_fn()
    ms = [compute_metrics(o["values"], env.rf[o["t"]], o["turnover"]) for o in runs]
    out = {**runs[0], "values": np.median([o["values"] for o in runs], axis=0),
           "turnover": np.mean([o["turnover"] for o in runs], axis=0)}
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}, out


BASELINES = {
    "Cash": cash,
    "Buy&Hold SPY": buy_hold_spy,
    "1/N mensuel": equal_weight,
    "60/40 SPY/TLT": sixty_forty,
    "Momentum 12-1 top-3": momentum_12_1,
    "Risk parity inverse-vol 60j": risk_parity,
    "Markowitz min-variance (Ledoit-Wolf)": min_variance,
}
RANDOM_NAME = "Aléatoire (moy. 20 seeds)"
