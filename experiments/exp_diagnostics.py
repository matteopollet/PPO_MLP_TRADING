"""Diagnostics statistiques et décomposition causale 100 % post-hoc de BASE (zéro entraînement).

Analyse les résultats existants (`final_30seeds` sur val/test et `exp7_seeds/walkforward` sur 2019-2026) :
  - évalue deux baselines contrôles manquantes dans le même PortfolioTradingEnv :
      1. `10/11·(1/N) + 1/11·Cash` (rebalancé mensuellement)
      2. `1/11 Buy&Hold` (drift libre après achat initial)
  - calcule la décomposition causale de BASE (ensemble 30 seeds et distribution par seed) :
      corrélation & R² vs 1/N, beta_{1/N}, alpha annualisé (t, p), Tracking Error & Information Ratio
      vs 10/11·(1/N)+1/11·Cash, tests de Memmel (2003) et Politis-Romano (1994), PSR (2012),
      bornes mathématiques [w_min, w_max] pour tau=2.0 sur 11 slots, et fraction de jours à
      turnover == 0 si des checkpoints locaux sont présents.

Usage : python -m experiments.exp_diagnostics [--ckpt-dir DIR]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from experiments.best_config import BASE
from experiments.exp6_robustness import YEARS, _chain
from experiments.runner import CKPT, RESULTS, eval_kwargs, load_ds
from src.eval.baselines import REBAL, run_policy
from src.eval.metrics import (
    compute_metrics,
    memmel_sharpe_test,
    politis_romano_sharpe_test,
    probabilistic_sharpe_ratio,
)
from src.train import make_env

AGENT_NAME = "PPO-MLP (config retenue)"
CTRL_MONTHLY = "10/11·(1/N) + 1/11·Cash (mensuel)"
CTRL_BH = "1/11 Buy&Hold (drift libre)"
EW_NAME = "1/N mensuel"
OUT_DIR = RESULTS / "diagnostics"


def control_policy_monthly(n_assets):
    """Allocation fixe 1/11 Cash + 1/11 par actif risqué, rebalancée tous les REBAL jours."""
    w = np.full(n_assets + 1, 1.0 / (n_assets + 1), dtype=np.float64)

    def fn(env):
        if (env.t - env.history["t"][0]) % REBAL == 0:
            return w
        return None

    return fn


def control_policy_buy_hold(n_assets):
    """Achat initial 1/11 sur les 11 slots (cash inclus) puis drift libre (aucun ordre)."""
    w = np.full(n_assets + 1, 1.0 / (n_assets + 1), dtype=np.float64)

    def fn(env):
        if env.t == env.history["t"][0]:
            return w
        return None

    return fn


def softmax_weight_bounds(n_slots=11, tau=2.0):
    """Bornes analytiques exactes des poids softmax(a / tau) pour a in [-1, 1]^{n_slots}."""
    e = math.exp(2.0 / tau)
    w_min = 1.0 / (1.0 + (n_slots - 1) * e)
    w_max = e / (e + (n_slots - 1))
    # Distance L1 maximale par rapport à l'équipondéré 1/K (atteinte à un sommet {-1, +1}^K)
    w_unif = 1.0 / n_slots
    max_l1 = 0.0
    for m in range(1, n_slots):
        hi = e / (m * e + (n_slots - m))
        lo = 1.0 / (m * e + (n_slots - m))
        l1 = m * abs(hi - w_unif) + (n_slots - m) * abs(lo - w_unif)
        max_l1 = max(max_l1, l1)
    return {
        "n_slots": int(n_slots),
        "tau": float(tau),
        "w_uniform": float(w_unif),
        "w_min": float(w_min),
        "w_max": float(w_max),
        "max_weight_ratio": float(e),
        "cash_bounds": [float(w_min), float(w_max)],
        "risky_sum_bounds": [float(1.0 - w_max), float(1.0 - w_min)],
        "max_l1_from_uniform": float(max_l1),
    }


def _returns(values):
    v = np.asarray(values, dtype=float)
    return v[1:] / v[:-1] - 1.0


def _ols_vs_bench(r_port, r_bench, rf, periods=252):
    """Régression OLS en excès de rf : (r_p - rf) = alpha + beta * (r_b - rf) + eps."""
    y = np.asarray(r_port, dtype=float) - np.asarray(rf, dtype=float)
    x = np.asarray(r_bench, dtype=float) - np.asarray(rf, dtype=float)
    T = len(y)
    xm, ym = x.mean(), y.mean()
    sxx = float(np.sum((x - xm) ** 2))
    syy = float(np.sum((y - ym) ** 2))
    sxy = float(np.sum((x - xm) * (y - ym)))
    beta = sxy / sxx
    alpha = ym - beta * xm
    corr = sxy / math.sqrt(sxx * syy)
    r2 = corr ** 2
    resid = y - (alpha + beta * x)
    s2 = float(np.sum(resid ** 2) / (T - 2))
    se_alpha = math.sqrt(s2 * (1.0 / T + (xm ** 2) / sxx))
    se_beta = math.sqrt(s2 / sxx)
    t_alpha = alpha / se_alpha if se_alpha > 0 else float("nan")
    p_alpha = float(2.0 * stats.t.sf(abs(t_alpha), df=T - 2)) if np.isfinite(t_alpha) else float("nan")
    return {
        "corr": float(corr),
        "r2": float(r2),
        "beta": float(beta),
        "se_beta": float(se_beta),
        "alpha_daily": float(alpha),
        "alpha_ann": float(alpha * periods),
        "t_alpha": float(t_alpha),
        "p_alpha": float(p_alpha),
    }


def _tracking_error_ir(r_port, r_bench, periods=252):
    active = np.asarray(r_port, dtype=float) - np.asarray(r_bench, dtype=float)
    sd = float(active.std(ddof=1))
    te = sd * math.sqrt(periods)
    active_ann = float(active.mean() * periods)
    ir = active_ann / te if te > 0 else float("nan")
    return {"active_return_ann": active_ann, "tracking_error_ann": te, "information_ratio": ir}


def _series_diagnostics(r_port, r_ew, r_ctrl_m, r_ctrl_bh, rf, n_boot=5000, seed=42, periods=252):
    ols_1n = _ols_vs_bench(r_port, r_ew, rf, periods=periods)
    te_ctrl = _tracking_error_ir(r_port, r_ctrl_m, periods=periods)
    te_1n = _tracking_error_ir(r_port, r_ew, periods=periods)
    te_bh = _tracking_error_ir(r_port, r_ctrl_bh, periods=periods)
    mem_1n = memmel_sharpe_test(r_port, r_ew, rf=rf, periods=periods)
    mem_ctrl = memmel_sharpe_test(r_port, r_ctrl_m, rf=rf, periods=periods)
    mem_bh = memmel_sharpe_test(r_port, r_ctrl_bh, rf=rf, periods=periods)
    pr_1n = politis_romano_sharpe_test(r_port, r_ew, rf=rf, n_boot=n_boot, avg_block=10.0, seed=seed, periods=periods)
    pr_ctrl = politis_romano_sharpe_test(r_port, r_ctrl_m, rf=rf, n_boot=n_boot, avg_block=10.0, seed=seed + 1, periods=periods)
    pr_bh = politis_romano_sharpe_test(r_port, r_ctrl_bh, rf=rf, n_boot=n_boot, avg_block=10.0, seed=seed + 2, periods=periods)
    ex_1n = np.asarray(r_ew, dtype=float) - np.asarray(rf, dtype=float)
    sr_1n_daily = float(ex_1n.mean() / ex_1n.std(ddof=1))
    psr_zero = probabilistic_sharpe_ratio(r_port, rf=rf, benchmark_sr=0.0)
    psr_vs_1n = probabilistic_sharpe_ratio(r_port, rf=rf, benchmark_sr=sr_1n_daily)
    return {
        "ols_vs_1n": ols_1n,
        "vs_ctrl_monthly": {**te_ctrl, "memmel": mem_ctrl, "politis_romano": pr_ctrl},
        "vs_1n": {**te_1n, "memmel": mem_1n, "politis_romano": pr_1n},
        "vs_ctrl_buy_hold": {**te_bh, "memmel": mem_bh, "politis_romano": pr_bh},
        "psr_gt_0": float(psr_zero),
        "psr_gt_1n": float(psr_vs_1n),
    }


def _eval_split(ds, split, final_dir, fee=0.001, n_boot_ens=5000, n_boot_seed=1000):
    npz = np.load(final_dir / f"curves_{split}.npz")
    t = npz["t"]
    rf = ds["rf"][t[:-1]]
    n_assets = len(ds["tickers"])

    # Deux baselines contrôles dans le même PortfolioTradingEnv
    ctrl_m = run_policy(make_env(ds, split, fee=fee), control_policy_monthly(n_assets))
    ctrl_bh = run_policy(make_env(ds, split, fee=fee), control_policy_buy_hold(n_assets))
    assert np.array_equal(ctrl_m["t"], t) and np.array_equal(ctrl_bh["t"], t)

    r_ew = _returns(npz[f"{EW_NAME}|base"])
    r_ctrl_m = _returns(ctrl_m["values"])
    r_ctrl_bh = _returns(ctrl_bh["values"])

    seed_keys = sorted(
        [k for k in npz.files if k.startswith(f"{AGENT_NAME}|s")],
        key=lambda k: int(k.split("|s")[1]),
    )
    seed_vals = [npz[k] for k in seed_keys]
    seed_rets = [_returns(v) for v in seed_vals]

    # Ensemble 30 seeds (moyenne équipondérée des rendements quotidiens) + courbe médiane
    r_ens = np.mean(seed_rets, axis=0)
    v_ens = np.concatenate([[1.0], np.cumprod(1.0 + r_ens)])
    v_med = np.median(seed_vals, axis=0)
    r_med = _returns(v_med)

    ens_diag = _series_diagnostics(r_ens, r_ew, r_ctrl_m, r_ctrl_bh, rf, n_boot=n_boot_ens, seed=42)
    med_diag = _series_diagnostics(r_med, r_ew, r_ctrl_m, r_ctrl_bh, rf, n_boot=n_boot_ens, seed=142)

    # Décomposition par seed (distribution sur les 30 seeds)
    per_seed = []
    for idx, (k, v, r_s) in enumerate(zip(seed_keys, seed_vals, seed_rets)):
        s_id = int(k.split("|s")[1])
        m_s = compute_metrics(v, ds["rf"][t])
        ols_s = _ols_vs_bench(r_s, r_ew, rf)
        te_s = _tracking_error_ir(r_s, r_ctrl_m)
        mem_1n_s = memmel_sharpe_test(r_s, r_ew, rf=rf)
        mem_ctrl_s = memmel_sharpe_test(r_s, r_ctrl_m, rf=rf)
        pr_1n_s = politis_romano_sharpe_test(r_s, r_ew, rf=rf, n_boot=n_boot_seed, avg_block=10.0, seed=1000 + idx)
        psr_s = probabilistic_sharpe_ratio(r_s, rf=rf, benchmark_sr=0.0)
        per_seed.append({
            "seed": s_id,
            "sharpe": float(m_s["Sharpe"]),
            "cagr": float(m_s["CAGR"]),
            "max_drawdown": float(m_s["Max Drawdown"]),
            "corr_1n": ols_s["corr"],
            "r2_1n": ols_s["r2"],
            "beta_1n": ols_s["beta"],
            "alpha_ann_1n": ols_s["alpha_ann"],
            "p_alpha_1n": ols_s["p_alpha"],
            "te_ctrl": te_s["tracking_error_ann"],
            "ir_ctrl": te_s["information_ratio"],
            "memmel_z_1n": mem_1n_s["z_stat"],
            "memmel_p_1n": mem_1n_s["p_value"],
            "pr_p_1n": pr_1n_s["p_value"],
            "memmel_z_ctrl": mem_ctrl_s["z_stat"],
            "memmel_p_ctrl": mem_ctrl_s["p_value"],
            "psr_gt_0": float(psr_s),
        })

    def _agg(field):
        arr = np.array([row[field] for row in per_seed], dtype=float)
        return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)),
                "min": float(arr.min()), "median": float(np.median(arr)), "max": float(arr.max())}

    per_seed_summary = {
        "n_seeds": len(per_seed),
        "n_memmel_p_lt_005_vs_1n": int(sum(row["memmel_p_1n"] < 0.05 for row in per_seed)),
        "n_pr_p_lt_005_vs_1n": int(sum(row["pr_p_1n"] < 0.05 for row in per_seed)),
        "n_memmel_p_lt_005_vs_ctrl": int(sum(row["memmel_p_ctrl"] < 0.05 for row in per_seed)),
        "n_alpha_p_lt_005_vs_1n": int(sum(row["p_alpha_1n"] < 0.05 for row in per_seed)),
        **{k: _agg(k) for k in ("sharpe", "corr_1n", "r2_1n", "beta_1n", "alpha_ann_1n",
                                "te_ctrl", "ir_ctrl", "memmel_z_1n", "memmel_p_1n", "pr_p_1n",
                                "memmel_z_ctrl", "memmel_p_ctrl", "psr_gt_0")},
    }

    # Tableau comparatif complet (baselines existantes + 2 contrôles + BASE ensemble & médiane)
    df_metrics = pd.read_csv(final_dir / f"metrics_{split}.csv")
    base_tv = df_metrics[df_metrics["seed"] == -1].set_index("config")["Turnover (ann.)"].to_dict()
    agent_tv_mean = float(df_metrics[df_metrics["config"] == AGENT_NAME]["Turnover (ann.)"].mean())

    rows = []
    entries = [
        (f"{AGENT_NAME} (ensemble 30 seeds)", v_ens, agent_tv_mean),
        (f"{AGENT_NAME} (médiane 30 seeds)", v_med, agent_tv_mean),
        (CTRL_MONTHLY, ctrl_m["values"], compute_metrics(ctrl_m["values"], ds["rf"][t], ctrl_m["turnover"])["Turnover (ann.)"]),
        (CTRL_BH, ctrl_bh["values"], compute_metrics(ctrl_bh["values"], ds["rf"][t], ctrl_bh["turnover"])["Turnover (ann.)"]),
    ]
    for k in npz.files:
        if k.endswith("|base"):
            bname = k.split("|")[0]
            entries.append((bname, npz[k], float(base_tv.get(bname, float("nan")))))

    for name, vals, tv_ann in entries:
        m = compute_metrics(vals, ds["rf"][t])
        r = _returns(vals)
        is_cash = name == "Cash"
        is_ew = name == EW_NAME
        if is_cash:
            mem = {"z_stat": float("nan"), "p_value": float("nan")}
            pr = {"p_value": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
            ols = {"corr": float("nan"), "r2": float("nan"), "beta": float("nan"), "alpha_ann": float("nan"), "p_alpha": float("nan")}
            te_c = {"tracking_error_ann": float("nan"), "information_ratio": float("nan")}
            psr = float("nan")
        else:
            mem = {"z_stat": 0.0, "p_value": 1.0} if is_ew else memmel_sharpe_test(r, r_ew, rf=rf)
            pr = {"p_value": 1.0, "ci_low": 0.0, "ci_high": 0.0} if is_ew else politis_romano_sharpe_test(
                r, r_ew, rf=rf, n_boot=n_boot_ens, avg_block=10.0, seed=42
            )
            ols = _ols_vs_bench(r, r_ew, rf)
            te_c = _tracking_error_ir(r, r_ctrl_m)
            psr = probabilistic_sharpe_ratio(r, rf=rf, benchmark_sr=0.0)
        rows.append({
            "strategy": name,
            "Sharpe": m["Sharpe"],
            "Sortino": m["Sortino"],
            "Calmar": m["Calmar"],
            "CAGR": m["CAGR"],
            "Volatility": m["Volatility"],
            "Max Drawdown": m["Max Drawdown"],
            "Turnover (ann.)": tv_ann,
            "PSR (>0)": psr,
            "Memmel z vs 1/N": mem["z_stat"],
            "Memmel p vs 1/N": mem["p_value"],
            "PR p vs 1/N": pr["p_value"],
            "PR CI95 low": pr["ci_low"],
            "PR CI95 high": pr["ci_high"],
            "Corr vs 1/N": ols["corr"],
            "R2 vs 1/N": ols["r2"],
            "Beta vs 1/N": ols["beta"],
            "Alpha ann. vs 1/N": ols["alpha_ann"],
            "Alpha p vs 1/N": ols["p_alpha"],
            "TE vs 10/11+Cash": te_c["tracking_error_ann"],
            "IR vs 10/11+Cash": te_c["information_ratio"],
        })
    summary_df = pd.DataFrame(rows).sort_values("Sharpe", ascending=False, na_position="last").reset_index(drop=True)

    return summary_df, {
        "period": [str(ds["dates"][t[0]].date()), str(ds["dates"][t[-1]].date())],
        "n_days": int(len(rf)),
        "ensemble_30seeds": {
            "metrics": {k: float(v) for k, v in compute_metrics(v_ens, ds["rf"][t]).items()},
            **ens_diag,
        },
        "median_30seeds": {
            "metrics": {k: float(v) for k, v in compute_metrics(v_med, ds["rf"][t]).items()},
            **med_diag,
        },
        "controls": {
            CTRL_MONTHLY: {k: float(v) for k, v in compute_metrics(ctrl_m["values"], ds["rf"][t], ctrl_m["turnover"]).items()},
            CTRL_BH: {k: float(v) for k, v in compute_metrics(ctrl_bh["values"], ds["rf"][t], ctrl_bh["turnover"]).items()},
        },
        "per_seed_summary": per_seed_summary,
    }


def _wf_metrics(vals, rf_intra, intra_year, periods=252):
    """Métriques walk-forward cohérentes : CAGR/MDD sur la courbe chaînée, Sharpe/Sortino/Vol hors pas inter-annuels."""
    from src.eval.metrics import drawdown

    v = np.asarray(vals, dtype=float)
    r_i = _returns(v)[intra_year]
    ex = r_i - np.asarray(rf_intra, dtype=float)
    years = len(r_i) / periods
    cagr = (v[-1] / v[0]) ** (1.0 / years) - 1.0
    vol = float(r_i.std(ddof=1) * math.sqrt(periods))
    sd = float(ex.std(ddof=1))
    dd_down = float(math.sqrt(np.mean(np.minimum(ex, 0.0) ** 2)))
    mdd = float(drawdown(v).min())
    return {
        "CAGR": float(cagr),
        "Volatility": vol,
        "Sharpe": float(ex.mean() / sd * math.sqrt(periods)) if sd > 1e-12 else float("nan"),
        "Sortino": float(ex.mean() / dd_down * math.sqrt(periods)) if dd_down > 1e-12 else float("nan"),
        "Max Drawdown": mdd,
        "Calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
        "Final value": float(v[-1]),
    }


def _eval_walkforward(ds, wf_dir, fee=0.001, n_boot=5000):
    wf_curves = pd.read_csv(wf_dir / "walkforward_curves.csv", index_col=0, parse_dates=True)
    wf_metrics = pd.read_csv(wf_dir / "walkforward_metrics.csv")
    date_to_idx = {d: i for i, d in enumerate(ds["dates"])}
    wf_idx = np.array([date_to_idx[d] for d in wf_curves.index], dtype=int)

    # Les 7 transitions d'année dans _chain relient la clôture de Y à 1.0 en début de Y+1 (rendement artificiel 0)
    intra_year = wf_curves.index[1:].year == wf_curves.index[:-1].year
    rf_full = ds["rf"][wf_idx]
    rf_intra = ds["rf"][wf_idx[:-1]][intra_year]

    periods = [(f"{y}-01-01", f"{y}-12-31") for y in YEARS]
    n_assets = len(ds["tickers"])
    outs_m = [run_policy(make_env(ds, None, period=p, fee=fee), control_policy_monthly(n_assets)) for p in periods]
    outs_bh = [run_policy(make_env(ds, None, period=p, fee=fee), control_policy_buy_hold(n_assets)) for p in periods]
    t_ctrl = np.concatenate([o["t"] for o in outs_m])
    assert np.array_equal(t_ctrl, wf_idx)

    v_ctrl_m = _chain([o["values"] for o in outs_m])
    tv_ctrl_m = np.concatenate([o["turnover"] for o in outs_m])
    v_ctrl_bh = _chain([o["values"] for o in outs_bh])
    tv_ctrl_bh = np.concatenate([o["turnover"] for o in outs_bh])

    r_ew_intra = _returns(wf_curves[EW_NAME].to_numpy())[intra_year]
    r_ctrl_m_intra = _returns(v_ctrl_m)[intra_year]
    r_ctrl_bh_intra = _returns(v_ctrl_bh)[intra_year]
    r_agent_intra = _returns(wf_curves["Agent (médiane seeds)"].to_numpy())[intra_year]

    agent_diag = _series_diagnostics(r_agent_intra, r_ew_intra, r_ctrl_m_intra, r_ctrl_bh_intra, rf_intra, n_boot=n_boot, seed=42)

    # Synthèse annuelle des 30 seeds vs 1/N et vs contrôles (issue de walkforward_metrics.csv + contrôles annuels)
    ctrl_yearly = {}
    for y, om, ob in zip(YEARS, outs_m, outs_bh):
        ctrl_yearly[y] = {
            CTRL_MONTHLY: float(compute_metrics(om["values"], ds["rf"][om["t"]], om["turnover"])["Sharpe"]),
            CTRL_BH: float(compute_metrics(ob["values"], ds["rf"][ob["t"]], ob["turnover"])["Sharpe"]),
        }
    yearly_rows = []
    for y, d in wf_metrics.groupby("year"):
        a = d[d["config"] == "agent"]["Sharpe"].to_numpy()
        ew_sr = float(d[d["config"] == EW_NAME]["Sharpe"].iloc[0])
        cm_sr = ctrl_yearly[int(y)][CTRL_MONTHLY]
        bh_sr = ctrl_yearly[int(y)][CTRL_BH]
        yearly_rows.append({
            "year": int(y),
            "agent_mean_sharpe": float(a.mean()),
            "agent_std_sharpe": float(a.std(ddof=1)),
            "ew_sharpe": ew_sr,
            "ctrl_monthly_sharpe": cm_sr,
            "ctrl_bh_sharpe": bh_sr,
            "pct_seeds_gt_1n": float(100.0 * (a > ew_sr).mean()),
            "pct_seeds_gt_ctrl_monthly": float(100.0 * (a > cm_sr).mean()),
            "pct_seeds_gt_ctrl_bh": float(100.0 * (a > bh_sr).mean()),
        })

    # Turnover moyen annuel depuis walkforward_metrics
    tv_by_cfg = wf_metrics.groupby("config")["Turnover (ann.)"].mean().to_dict()

    rows = []
    entries = [
        ("Agent (médiane seeds)", wf_curves["Agent (médiane seeds)"].to_numpy(), float(tv_by_cfg.get("agent", float("nan")))),
        (CTRL_MONTHLY, v_ctrl_m, float(tv_ctrl_m.mean() * 252)),
        (CTRL_BH, v_ctrl_bh, float(tv_ctrl_bh.mean() * 252)),
    ]
    for col in wf_curves.columns:
        if col != "Agent (médiane seeds)":
            entries.append((col, wf_curves[col].to_numpy(), float(tv_by_cfg.get(col, float("nan")))))

    for name, vals, tv_ann in entries:
        m = _wf_metrics(vals, rf_intra, intra_year)
        r_i = _returns(vals)[intra_year]
        is_cash = name == "Cash"
        is_ew = name == EW_NAME
        if is_cash:
            mem = {"z_stat": float("nan"), "p_value": float("nan")}
            pr = {"p_value": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
            ols = {"corr": float("nan"), "r2": float("nan"), "beta": float("nan"), "alpha_ann": float("nan"), "p_alpha": float("nan")}
            te_c = {"tracking_error_ann": float("nan"), "information_ratio": float("nan")}
            psr = float("nan")
        else:
            mem = {"z_stat": 0.0, "p_value": 1.0} if is_ew else memmel_sharpe_test(r_i, r_ew_intra, rf=rf_intra)
            pr = {"p_value": 1.0, "ci_low": 0.0, "ci_high": 0.0} if is_ew else politis_romano_sharpe_test(
                r_i, r_ew_intra, rf=rf_intra, n_boot=n_boot, avg_block=10.0, seed=42
            )
            ols = _ols_vs_bench(r_i, r_ew_intra, rf_intra)
            te_c = _tracking_error_ir(r_i, r_ctrl_m_intra)
            psr = probabilistic_sharpe_ratio(r_i, rf=rf_intra, benchmark_sr=0.0)
        rows.append({
            "strategy": name,
            "Sharpe": m["Sharpe"],
            "Sortino": m["Sortino"],
            "Calmar": m["Calmar"],
            "CAGR": m["CAGR"],
            "Volatility": m["Volatility"],
            "Max Drawdown": m["Max Drawdown"],
            "Turnover (ann.)": tv_ann,
            "PSR (>0)": psr,
            "Memmel z vs 1/N": mem["z_stat"],
            "Memmel p vs 1/N": mem["p_value"],
            "PR p vs 1/N": pr["p_value"],
            "PR CI95 low": pr["ci_low"],
            "PR CI95 high": pr["ci_high"],
            "Corr vs 1/N": ols["corr"],
            "R2 vs 1/N": ols["r2"],
            "Beta vs 1/N": ols["beta"],
            "Alpha ann. vs 1/N": ols["alpha_ann"],
            "Alpha p vs 1/N": ols["p_alpha"],
            "TE vs 10/11+Cash": te_c["tracking_error_ann"],
            "IR vs 10/11+Cash": te_c["information_ratio"],
        })
    wf_summary_df = pd.DataFrame(rows).sort_values("Sharpe", ascending=False, na_position="last").reset_index(drop=True)

    return wf_summary_df, {
        "period": [str(wf_curves.index[0].date()), str(wf_curves.index[-1].date())],
        "n_days_chained": int(len(wf_curves) - 1),
        "n_days_intra_year": int(intra_year.sum()),
        "n_year_seam_days_excluded": int((~intra_year).sum()),
        "agent_median_seeds": {
            "metrics_chained": _wf_metrics(wf_curves["Agent (médiane seeds)"].to_numpy(), rf_intra, intra_year),
            **agent_diag,
        },
        "controls": {
            CTRL_MONTHLY: {**_wf_metrics(v_ctrl_m, rf_intra, intra_year), "Turnover (ann.)": float(tv_ctrl_m.mean() * 252)},
            CTRL_BH: {**_wf_metrics(v_ctrl_bh, rf_intra, intra_year), "Turnover (ann.)": float(tv_ctrl_bh.mean() * 252)},
        },
        "yearly_comparison": yearly_rows,
    }


def _eval_checkpoints(ds, ckpt_dir=None):
    """Évalue la fraction de jours à turnover == 0 et les statistiques de poids si des checkpoints locaux existent."""
    candidates = []
    if ckpt_dir is not None:
        candidates.append(Path(ckpt_dir))
    else:
        candidates.extend([CKPT / "final_30seeds", CKPT / "final"])

    chosen = None
    zips = []
    for d in candidates:
        if d.exists():
            found = sorted(d.glob(f"{AGENT_NAME}_s*.zip"))
            if found:
                chosen, zips = d, found
                break

    if not zips:
        return {"available": False, "searched": [str(c) for c in candidates]}

    from stable_baselines3 import PPO
    from src.train import run_agent

    out = {"available": True, "source_dir": chosen.name, "n_checkpoints": len(zips), "splits": {}}
    for split in ("val", "test"):
        per_seed = []
        for zp in zips:
            seed_id = int(zp.stem.split("_s")[-1])
            model = PPO.load(zp)
            o = run_agent(model, make_env(ds, split, **eval_kwargs(BASE)))
            tv = o["turnover"][1:]
            w = o["weights"][1:]
            per_seed.append({
                "seed": seed_id,
                "n_days": int(len(tv)),
                "zero_turnover_frac": float((tv == 0.0).mean()),
                "n_trade_days": int((tv > 0.0).sum()),
                "mean_cash_weight": float(w[:, 0].mean()),
                "w_min_observed": float(w.min()),
                "w_max_observed": float(w.max()),
                "l1_vs_1_11": float(np.abs(w - 1.0 / w.shape[1]).sum(axis=1).mean()),
                "l1_risky_vs_1_10": float(np.abs(w[:, 1:] - 1.0 / (w.shape[1] - 1)).sum(axis=1).mean()),
            })
        out["splits"][split] = {
            "mean_zero_turnover_frac": float(np.mean([r["zero_turnover_frac"] for r in per_seed])),
            "mean_trade_days": float(np.mean([r["n_trade_days"] for r in per_seed])),
            "mean_cash_weight": float(np.mean([r["mean_cash_weight"] for r in per_seed])),
            "per_seed": per_seed,
        }
    return out


def _df_to_markdown(df, cols):
    """Formate un DataFrame en table Markdown sans dépendre de tabulate."""
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] + ["---:"] * (len(cols) - 1)) + " |"
    body = []
    for _, row in df[cols].iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, str):
                cells.append(v)
            elif pd.isna(v):
                cells.append("—")
            else:
                cells.append(f"{float(v):.3f}")
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *body])


def _render_report(decomp, df_test, df_wf):
    b = decomp["softmax_bounds"]
    t_ens = decomp["test"]["ensemble_30seeds"]
    t_ps = decomp["test"]["per_seed_summary"]
    v_ens = decomp["val"]["ensemble_30seeds"]
    wf_a = decomp["walkforward"]["agent_median_seeds"]
    ck = decomp["checkpoints"]

    lines = [
        "# Diagnostics statistiques et décomposition causale de BASE (post-hoc)",
        "",
        "Analyse 100 % post-hoc des résultats `final_30seeds` (val 2019–2021, test 2022–2026) et "
        "`exp7_seeds/walkforward` (chaîné 2019–2026), avec évaluation dans le même `PortfolioTradingEnv` "
        "de deux baselines contrôles : **`10/11·(1/N) + 1/11·Cash` (mensuel)** et **`1/11 Buy&Hold` (drift libre)**.",
        "",
        "## 1. Synthèse exécutive",
        "",
        f"- **Bornes structurelles (`Box(-1, 1)` + `softmax(a / {b['tau']:.1f})` sur {b['n_slots']} slots)** : "
        f"chaque poids (cash inclus) est mathématiquement confiné dans "
        f"**`[{100*b['w_min']:.2f} %, {100*b['w_max']:.2f} %]`** (ratio max $e^{{2/\\tau}} = {b['max_weight_ratio']:.2f}$, "
        f"exposition risquée contrainte à `[{100*b['risky_sum_bounds'][0]:.2f} %, {100*b['risky_sum_bounds'][1]:.2f} %]`).",
        f"- **Décomposition causale sur le test (ensemble 30 seeds vs `1/N mensuel`)** : "
        f"$\\rho = {t_ens['ols_vs_1n']['corr']:.4f}$, $R^2 = {t_ens['ols_vs_1n']['r2']:.4f}$, "
        f"$\\beta_{{1/N}} = {t_ens['ols_vs_1n']['beta']:.3f}$ (très proche de $10/11 = {10/11:.3f}$), "
        f"$\\alpha_{{\\text{{ann}}}} = {100*t_ens['ols_vs_1n']['alpha_ann']:+.2f}\\,\\%$/an "
        f"($t = {t_ens['ols_vs_1n']['t_alpha']:.2f}$, $p = {t_ens['ols_vs_1n']['p_alpha']:.3f}$).",
        f"- **Comparaison au contrôle `10/11·(1/N) + 1/11·Cash` (test)** : "
        f"Tracking Error $= {100*t_ens['vs_ctrl_monthly']['tracking_error_ann']:.2f}\\,\\%$/an, "
        f"Information Ratio $= {t_ens['vs_ctrl_monthly']['information_ratio']:.2f}$, "
        f"Memmel $z = {t_ens['vs_ctrl_monthly']['memmel']['z_stat']:.2f}$ ($p = {t_ens['vs_ctrl_monthly']['memmel']['p_value']:.3f}$), "
        f"Politis-Romano $p = {t_ens['vs_ctrl_monthly']['politis_romano']['p_value']:.3f}$ "
        f"(IC 95 % $\\Delta\\text{{SR}} = [{t_ens['vs_ctrl_monthly']['politis_romano']['ci_low']:+.3f}, {t_ens['vs_ctrl_monthly']['politis_romano']['ci_high']:+.3f}]$).",
        f"- **Différence de Sharpe vs `1/N mensuel` (test, ensemble 30 seeds)** : "
        f"$\\Delta\\text{{SR}} = {t_ens['vs_1n']['memmel']['delta_sr']:+.3f}$, "
        f"Memmel $z = {t_ens['vs_1n']['memmel']['z_stat']:.2f}$ ($p = {t_ens['vs_1n']['memmel']['p_value']:.3f}$), "
        f"Politis-Romano $p = {t_ens['vs_1n']['politis_romano']['p_value']:.3f}$ "
        f"(IC 95 % $[{t_ens['vs_1n']['politis_romano']['ci_low']:+.3f}, {t_ens['vs_1n']['politis_romano']['ci_high']:+.3f}]$), "
        f"PSR($>0$) $= {t_ens['psr_gt_0']:.3f}$. "
        f"Sur les 30 seeds individuelles : seulement **{t_ps['n_memmel_p_lt_005_vs_1n']}/30** (Memmel) et "
        f"**{t_ps['n_pr_p_lt_005_vs_1n']}/30** (Politis-Romano) atteignent $p < 0,05$ vs `1/N`.",
        f"- **Walk-forward chaîné 2019–2026** (hors 7 pas inter-annuels) : "
        f"$\\rho = {wf_a['ols_vs_1n']['corr']:.4f}$, $R^2 = {wf_a['ols_vs_1n']['r2']:.4f}$, "
        f"$\\beta_{{1/N}} = {wf_a['ols_vs_1n']['beta']:.3f}$, "
        f"Memmel vs `1/N` $z = {wf_a['vs_1n']['memmel']['z_stat']:.2f}$ ($p = {wf_a['vs_1n']['memmel']['p_value']:.3f}$), "
        f"Politis-Romano $p = {wf_a['vs_1n']['politis_romano']['p_value']:.3f}$. "
        f"Surtout, **`1/11 Buy&Hold`** atteint un Sharpe de **{decomp['walkforward']['controls'][CTRL_BH]['Sharpe']:.3f}** "
        f"(MDD {100*decomp['walkforward']['controls'][CTRL_BH]['Max Drawdown']:.1f} %) contre "
        f"**{wf_a['metrics_chained']['Sharpe']:.3f}** (MDD {100*wf_a['metrics_chained']['Max Drawdown']:.1f} %) pour l'agent.",
    ]
    if ck.get("available"):
        ck_t = ck["splits"]["test"]
        ck_v = ck["splits"]["val"]
        lines.append(
            f"- **Inactivité liée à `trade_band = 0.20`** ({ck['n_checkpoints']} checkpoint(s) dans `{ck['source_dir']}`) : "
            f"**{100*ck_t['mean_zero_turnover_frac']:.2f} %** des jours test ont `turnover == 0` "
            f"({ck_t['mean_trade_days']:.1f} jours de trade sur 1232, cash moyen {100*ck_t['mean_cash_weight']:.2f} %) ; "
            f"**{100*ck_v['mean_zero_turnover_frac']:.2f} %** sur la validation ({ck_v['mean_trade_days']:.1f} jours de trade sur 756)."
        )
    else:
        lines.append("- **Checkpoints locaux** : non présents dans ce workspace (diagnostic `turnover == 0` ignoré).")

    lines += [
        "",
        "## 2. Comparaison sur le test (2022–2026)",
        "",
        _df_to_markdown(df_test, ["strategy", "Sharpe", "CAGR", "Max Drawdown", "Turnover (ann.)", "PSR (>0)",
                                  "Memmel z vs 1/N", "Memmel p vs 1/N", "PR p vs 1/N", "R2 vs 1/N", "Beta vs 1/N"]),
        "",
        "## 3. Comparaison en walk-forward chaîné (2019–2026)",
        "",
        _df_to_markdown(df_wf, ["strategy", "Sharpe", "CAGR", "Max Drawdown", "Turnover (ann.)", "PSR (>0)",
                                "Memmel z vs 1/N", "Memmel p vs 1/N", "PR p vs 1/N", "R2 vs 1/N", "Beta vs 1/N"]),
        "",
        "## 4. Décomposition sur la validation (2019–2021)",
        "",
        f"- Ensemble 30 seeds vs `1/N` : $\\rho = {v_ens['ols_vs_1n']['corr']:.4f}$, $R^2 = {v_ens['ols_vs_1n']['r2']:.4f}$, "
        f"$\\beta = {v_ens['ols_vs_1n']['beta']:.3f}$, $\\alpha_{{\\text{{ann}}}} = {100*v_ens['ols_vs_1n']['alpha_ann']:+.2f}\\,\\%$ "
        f"($p = {v_ens['ols_vs_1n']['p_alpha']:.3f}$), Memmel $z = {v_ens['vs_1n']['memmel']['z_stat']:.2f}$ "
        f"($p = {v_ens['vs_1n']['memmel']['p_value']:.3f}$), PR $p = {v_ens['vs_1n']['politis_romano']['p_value']:.3f}$.",
        f"- Contrôles val : `{CTRL_MONTHLY}` Sharpe **{decomp['val']['controls'][CTRL_MONTHLY]['Sharpe']:.3f}** "
        f"(MDD {100*decomp['val']['controls'][CTRL_MONTHLY]['Max Drawdown']:.1f} %) ; "
        f"`{CTRL_BH}` Sharpe **{decomp['val']['controls'][CTRL_BH]['Sharpe']:.3f}** "
        f"(MDD {100*decomp['val']['controls'][CTRL_BH]['Max Drawdown']:.1f} %).",
        "",
    ]
    return "\n".join(lines)


def run_diagnostics(ckpt_dir=None, out_dir=OUT_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_ds()
    final_dir = RESULTS / "final_30seeds"
    wf_dir = RESULTS / "exp7_seeds" / "walkforward"

    df_val, val_decomp = _eval_split(ds, "val", final_dir)
    df_test, test_decomp = _eval_split(ds, "test", final_dir)
    df_wf, wf_decomp = _eval_walkforward(ds, wf_dir)
    ckpt_diag = _eval_checkpoints(ds, ckpt_dir=ckpt_dir)

    decomp = {
        "softmax_bounds": softmax_weight_bounds(n_slots=len(ds["tickers"]) + 1, tau=BASE["env_kwargs"]["tau"]),
        "val": val_decomp,
        "test": test_decomp,
        "walkforward": wf_decomp,
        "checkpoints": ckpt_diag,
    }

    df_test.to_csv(out_dir / "summary_test.csv", index=False)
    df_wf.to_csv(out_dir / "summary_walkforward.csv", index=False)
    (out_dir / "causal_decomposition.json").write_text(json.dumps(decomp, indent=2, ensure_ascii=False) + "\n")
    (out_dir / "report.md").write_text(_render_report(decomp, df_test, df_wf))
    return decomp, df_test, df_wf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=None, help="Dossier optionnel contenant les checkpoints PPO-MLP")
    args = ap.parse_args()
    decomp, df_test, df_wf = run_diagnostics(ckpt_dir=args.ckpt_dir)
    print(f"Diagnostics enregistrés dans {OUT_DIR}")
    print("\n=== Test (2022-2026) ===")
    print(df_test[["strategy", "Sharpe", "CAGR", "Max Drawdown", "Memmel z vs 1/N", "Memmel p vs 1/N", "R2 vs 1/N", "Beta vs 1/N"]].round(3).to_string(index=False))
    print("\n=== Walk-forward (2019-2026) ===")
    print(df_wf[["strategy", "Sharpe", "CAGR", "Max Drawdown", "Memmel z vs 1/N", "Memmel p vs 1/N", "R2 vs 1/N", "Beta vs 1/N"]].round(3).to_string(index=False))
