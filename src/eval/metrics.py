"""Métriques de performance (nettes de frais, en excès de rf)."""
import math
from statistics import NormalDist

import numpy as np

_N = NormalDist()


def drawdown(values):
    values = np.asarray(values, dtype=float)
    return values / np.maximum.accumulate(values) - 1  # <= 0


def compute_metrics(values, rf, turnover=None, periods=252):
    """values : valeur du portefeuille (T+1,) ; rf : taux sans risque par période, aligné sur values
    (rf[k] rémunère la période k -> k+1, les éléments en trop à la fin sont ignorés)."""
    values = np.asarray(values, dtype=float)
    r = values[1:] / values[:-1] - 1
    ex = r - np.asarray(rf, dtype=float)[: len(r)]
    years = len(r) / periods
    cagr = (values[-1] / values[0]) ** (1 / years) - 1
    vol = r.std(ddof=1) * math.sqrt(periods)
    sd, dd_down = ex.std(ddof=1), math.sqrt(np.mean(np.minimum(ex, 0) ** 2))
    mdd = drawdown(values).min()
    out = {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": ex.mean() / sd * math.sqrt(periods) if sd > 0 else np.nan,
        "Sortino": ex.mean() / dd_down * math.sqrt(periods) if dd_down > 0 else np.nan,
        "Max Drawdown": mdd,
        "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "Final value": values[-1],
    }
    if turnover is not None:
        tv = np.asarray(turnover, dtype=float)
        out["Turnover (daily)"] = tv.mean()
        out["Turnover (ann.)"] = tv.mean() * periods
    return out


def deflated_sharpe_ratio(returns, n_trials, sr_variance_across_trials=None):
    """Probabilité que le vrai Sharpe > max attendu de n_trials essais nuls (Bailey & López de Prado 2014).
    returns : rendements (idéalement en excès de rf) par période ; Sharpe non annualisé.
    sr_variance_across_trials : variance des Sharpe (par période) des essais ; par défaut la variance
    d'estimation du Sharpe sous H0, (1/(T-1)) — approximation si les essais ne sont pas disponibles."""
    r = np.asarray(returns, dtype=float)
    T = len(r)
    z = (r - r.mean()) / r.std()
    sr, skew, kurt = r.mean() / r.std(ddof=1), np.mean(z**3), np.mean(z**4)
    v = 1 / (T - 1) if sr_variance_across_trials is None else sr_variance_across_trials
    g = 0.5772156649  # constante d'Euler-Mascheroni
    sr0 = 0.0 if n_trials <= 1 else math.sqrt(v) * (
        (1 - g) * _N.inv_cdf(1 - 1 / n_trials) + g * _N.inv_cdf(1 - 1 / (n_trials * math.e)))
    return _N.cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2))
