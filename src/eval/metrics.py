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


def _excess(returns, rf=0.0):
    r = np.asarray(returns, dtype=float)
    if np.ndim(rf) == 0:
        return r - float(rf)
    rf_arr = np.asarray(rf, dtype=float)
    if len(rf_arr) < len(r):
        raise ValueError(f"rf length ({len(rf_arr)}) < returns length ({len(r)})")
    return r - rf_arr[: len(r)]


def deflated_sharpe_ratio(returns, n_trials, sr_variance_across_trials=None):
    """Probabilité que le vrai Sharpe > max attendu de n_trials essais nuls (Bailey & López de Prado 2014).
    returns : rendements (idéalement en excès de rf) par période ; Sharpe non annualisé.
    sr_variance_across_trials : variance des Sharpe (par période) des essais ; par défaut la variance
    d'estimation du Sharpe sous H0, (1/(T-1)) — approximation si les essais ne sont pas disponibles."""
    r = np.asarray(returns, dtype=float)
    T = len(r)
    if T < 2:
        return float("nan")
    sd_pop = r.std()
    sd = r.std(ddof=1)
    if sd_pop == 0 or sd == 0 or not np.isfinite(sd_pop) or not np.isfinite(sd):
        return float("nan")
    z = (r - r.mean()) / sd_pop
    sr, skew, kurt = r.mean() / sd, np.mean(z**3), np.mean(z**4)
    v = 1 / (T - 1) if sr_variance_across_trials is None else sr_variance_across_trials
    if v < 0 or not np.isfinite(v):
        return float("nan")
    g = 0.5772156649  # constante d'Euler-Mascheroni
    sr0 = 0.0 if n_trials <= 1 else math.sqrt(v) * (
        (1 - g) * _N.inv_cdf(1 - 1 / n_trials) + g * _N.inv_cdf(1 - 1 / (n_trials * math.e)))
    rad = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if rad <= 0 or not np.isfinite(rad):
        return float("nan")
    return _N.cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(rad))


def probabilistic_sharpe_ratio(returns, rf=0.0, benchmark_sr=0.0) -> float:
    """Probabilité que le vrai Sharpe dépasse benchmark_sr (Bailey & López de Prado 2012).
    returns, rf et benchmark_sr sont exprimés par période (Sharpe non annualisé ; PSR(r, 0, 0) == DSR(r, 1))."""
    ex = _excess(returns, rf)
    T = len(ex)
    if T < 2:
        return float("nan")
    sd_pop = ex.std()
    sd = ex.std(ddof=1)
    if sd_pop == 0 or sd == 0 or not np.isfinite(sd_pop) or not np.isfinite(sd):
        return float("nan")
    z = (ex - ex.mean()) / sd_pop
    sr = float(ex.mean() / sd)
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))
    rad = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if rad <= 0.0 or not np.isfinite(rad):
        return float("nan")
    return float(_N.cdf((sr - benchmark_sr) * math.sqrt(T - 1) / math.sqrt(rad)))


def memmel_sharpe_test(r1, r2, rf=0.0, periods=252) -> dict:
    """Test asymptotique de différence de Sharpe apparié (Memmel 2003, correction de Jobson-Korkie 1981).
    r1, r2 : rendements par période ; rf : taux sans risque par période (scalaire ou série alignée).
    sr1, sr2 et delta_sr sont annualisés par sqrt(periods) (passer periods=1 pour par période) ;
    z_stat et p_value sont invariants au facteur d'annualisation."""
    ex1, ex2 = _excess(r1, rf), _excess(r2, rf)
    if len(ex1) != len(ex2):
        raise ValueError(f"r1 and r2 must have the same length ({len(ex1)} != {len(ex2)})")
    T = len(ex1)
    nan_out = {"sr1": float("nan"), "sr2": float("nan"), "delta_sr": float("nan"),
               "z_stat": float("nan"), "p_value": float("nan")}
    if T < 2:
        return nan_out
    sd1, sd2 = ex1.std(ddof=1), ex2.std(ddof=1)
    if sd1 == 0 or sd2 == 0 or not np.isfinite(sd1) or not np.isfinite(sd2):
        return nan_out
    sr1_p = float(ex1.mean() / sd1)
    sr2_p = float(ex2.mean() / sd2)
    rho = float(np.corrcoef(ex1, ex2)[0, 1])
    if not np.isfinite(rho):
        return nan_out
    rho = float(np.clip(rho, -1.0, 1.0))
    theta = 2.0 * (1.0 - rho) + 0.5 * (sr1_p**2 + sr2_p**2 - 2.0 * sr1_p * sr2_p * rho**2)
    diff_p = sr1_p - sr2_p
    if theta <= 1e-15:
        if abs(diff_p) <= 1e-15:
            z_stat, p_val = 0.0, 1.0
        else:
            z_stat, p_val = math.copysign(math.inf, diff_p), 0.0
    else:
        z_stat = diff_p / math.sqrt(theta / T)
        p_val = 2.0 * (1.0 - _N.cdf(abs(z_stat)))
    scale = math.sqrt(periods)
    return {
        "sr1": float(sr1_p * scale),
        "sr2": float(sr2_p * scale),
        "delta_sr": float(diff_p * scale),
        "z_stat": float(z_stat),
        "p_value": float(p_val),
    }


def politis_romano_sharpe_test(r1, r2, rf=0.0, n_boot=5000, avg_block=10.0, seed=42, periods=252) -> dict:
    """Test de différence de Sharpe par bootstrap par blocs stationnaires (Politis & Romano 1994 / Ledoit & Wolf 2008).
    Préserve la corrélation contemporaine (r1, r2) et la dépendance temporelle via des blocs de longueur
    géométrique de moyenne avg_block. delta_sr, ci_low et ci_high sont annualisés par sqrt(periods)."""
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if avg_block <= 0:
        raise ValueError("avg_block must be > 0")
    ex1, ex2 = _excess(r1, rf), _excess(r2, rf)
    if len(ex1) != len(ex2):
        raise ValueError(f"r1 and r2 must have the same length ({len(ex1)} != {len(ex2)})")
    T = len(ex1)
    nan_out = {"delta_sr": float("nan"), "p_value": float("nan"),
               "ci_low": float("nan"), "ci_high": float("nan")}
    if T < 2:
        return nan_out
    sd1, sd2 = ex1.std(ddof=1), ex2.std(ddof=1)
    if sd1 == 0 or sd2 == 0 or not np.isfinite(sd1) or not np.isfinite(sd2):
        return nan_out
    obs = float(ex1.mean() / sd1 - ex2.mean() / sd2)

    rng = np.random.default_rng(seed)
    p_new = min(1.0, 1.0 / float(avg_block))
    deltas = np.empty(n_boot, dtype=np.float64)
    batch = min(500, n_boot)
    for b0 in range(0, n_boot, batch):
        bs = min(batch, n_boot - b0)
        new_blk = rng.random((bs, T)) < p_new
        starts = rng.integers(0, T, size=(bs, T))
        idx = np.empty((bs, T), dtype=np.int64)
        idx[:, 0] = starts[:, 0]
        for j in range(1, T):
            idx[:, j] = np.where(new_blk[:, j], starts[:, j], (idx[:, j - 1] + 1) % T)
        s1, s2 = ex1[idx], ex2[idx]
        s1_sd = s1.std(axis=1, ddof=1)
        s2_sd = s2.std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            sr1_b = np.where(s1_sd > 0, s1.mean(axis=1) / s1_sd, np.nan)
            sr2_b = np.where(s2_sd > 0, s2.mean(axis=1) / s2_sd, np.nan)
        deltas[b0: b0 + bs] = sr1_b - sr2_b

    valid = deltas[np.isfinite(deltas)]
    if len(valid) == 0:
        return nan_out
    # p-value bilatérale centrée sous H0 : delta = 0 (Davison & Hinkley 1997 / Ledoit & Wolf 2008)
    p_val = float((1 + np.sum(np.abs(valid - obs) >= abs(obs))) / (len(valid) + 1))
    scale = math.sqrt(periods)
    ci_low, ci_high = np.percentile(valid, [2.5, 97.5]) * scale
    return {
        "delta_sr": float(obs * scale),
        "p_value": p_val,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }
