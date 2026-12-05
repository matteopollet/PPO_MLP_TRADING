"""Dissection post-hoc de la politique (Phase 6) et règle interprétable à 2 paramètres. Zéro entraînement.

1. PPO BASE (30 checkpoints final_30seeds) : sur val et test, on rejoue la politique et on régresse, jour par jour,
   (a) la poche cash VOULUE (softmax(action/tau)[0], avant la bande de non-trading),
   (b) l'écart actif voulu au 1/N (½·Σ|w_i/(1-w_0) - 1/N|), (c) la poche cash EXÉCUTÉE,
   sur 4 variables de régime standardisées et causales : VIX (z), volatilité réalisée SPY 20 j, momentum SPY 60 j,
   turbulence (Mahalanobis, Kritzman & Li 2010). OLS sur la moyenne des 30 seeds, erreurs Newey-West (20 lags).
   + corrélation en coupe des tilts voulus avec le momentum 60 j et la volatilité 20 j de chaque actif.
2. Meta-PPO (Exp. 10, 30 checkpoints) : même régression des poids mensuels sur les 5 stratégies.
3. Règle « 1/N + x de cash quand VIX > y » (VIX de la veille, rebal. mensuel + à chaque changement de régime),
   (x, y) calibrés sur train+val (2011-2021) seulement, puis testés sur le test 2022-2026 et en walk-forward
   annuel expansif 2019-2026 (recalibrée chaque année sur 2011..Y-1), face à PPO BASE et au 1/N.

Usage (serveur, checkpoints présents) : python -m experiments.exp_dissection
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from experiments.best_config import BASE
from experiments.exp6_robustness import YEARS, _chain
from experiments.runner import CKPT, RESULTS, eval_kwargs, load_ds
from src.data.dataset import SNAPSHOT
from src.envs.meta_env import compute_causal_turbulence
from src.envs.portfolio_env import softmax
from src.eval.baselines import REBAL, run_policy
from src.eval.metrics import compute_metrics, memmel_sharpe_test, politis_romano_sharpe_test
from src.train import make_env, split_bounds

OUT = RESULTS / "dissection"
AGENT = "PPO-MLP (config retenue)"
REGRESSORS = ["VIX (z)", "Vol. réalisée SPY 20j", "Momentum SPY 60j", "Turbulence"]
X_GRID = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50)
Y_GRID = (15, 18, 20, 22, 25, 30, 35)
FEE = 0.001


def regime_variables(ds):
    """(T, 4) variables de régime connues à la clôture de t, et le VIX brut de la veille (niveau)."""
    close = np.asarray(ds["close"], dtype=np.float64)
    spy = pd.Series(close[:, ds["tickers"].index("SPY")])
    r = np.log(spy).diff()
    X = np.column_stack([ds["features"][:, ds["feature_names"].index("vix_z")],
                         r.rolling(20).std().to_numpy() * np.sqrt(252),
                         np.log(spy).diff(60).to_numpy(),
                         compute_causal_turbulence(close)])
    vix = pd.read_csv(SNAPSHOT, index_col=0, parse_dates=True)["VIXCLS"].shift(1).reindex(ds["dates"]).to_numpy()
    return X, vix


def ols_nw(y, X, lags=20):
    """OLS sur variables standardisées, t-stats Newey-West (HAC, noyau de Bartlett). Renvoie (coef, t, R²)."""
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    Z = np.column_stack([np.ones(len(y)), (X - X.mean(0)) / X.std(0)])
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    e = y - Z @ beta
    S = (Z * e[:, None]).T @ (Z * e[:, None])
    for k in range(1, lags + 1):
        G = (Z[k:] * e[k:, None]).T @ (Z[:-k] * e[:-k, None])
        S += (1 - k / (lags + 1)) * (G + G.T)
    inv = np.linalg.inv(Z.T @ Z)
    se = np.sqrt(np.diag(inv @ S @ inv))
    r2 = 1 - e.var() / y.var() if y.var() > 0 else np.nan
    return beta, beta / se, r2


def _rollout_intent(model, env):
    """Rejoue la politique et enregistre aussi les poids voulus (avant bande) à chaque décision."""
    obs, _ = env.reset()
    intent, done = [], False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        intent.append(softmax(np.asarray(a, dtype=np.float64) / env.tau))
        obs, _, term, trunc, _ = env.step(a)
        done = term or trunc
    return np.asarray(intent), np.asarray(env.history["weights"][1:]), np.asarray(env.history["t"][:-1])


def dissect_ppo(ds, X):
    from stable_baselines3 import PPO
    zips = sorted((CKPT / "final_30seeds").glob(f"{AGENT}_s*.zip"))
    assert zips, "checkpoints final_30seeds introuvables"
    rows, xs_rows = [], []
    feat = ds["feature_names"]
    for split in ("val", "test"):
        intents, execs = [], []
        for zp in zips:
            it, ex, t = _rollout_intent(PPO.load(zp), make_env(ds, split, **eval_kwargs(BASE)))
            intents.append(it)
            execs.append(ex)
        it, ex = np.mean(intents, 0), np.mean(execs, 0)
        risky = it[:, 1:] / (1 - it[:, :1])
        tilt = risky - 1 / risky.shape[1]
        targets = {"Cash voulu": it[:, 0], "Écart actif voulu vs 1/N": 0.5 * np.abs(tilt).sum(1),
                   "Cash exécuté": ex[:, 0]}
        for name, y in targets.items():
            b, tt, r2 = ols_nw(y, X[t])
            rows.append({"agent": "PPO BASE", "split": split, "cible": name, "moyenne": y.mean(),
                         "écart-type": y.std(), "R²": r2,
                         **{f"β {k}": b[j + 1] for j, k in enumerate(REGRESSORS)},
                         **{f"t {k}": tt[j + 1] for j, k in enumerate(REGRESSORS)}})
        # tilts voulus vs caractéristiques propres de chaque actif (corrélation de rang en coupe, moyenne des jours)
        for f in ("ret60", "vol20", "ret20", "sma50"):
            c = ds["features"][t][:, [feat.index(f"{tk}_{f}") for tk in ds["tickers"]]]
            cs = pd.DataFrame(tilt).T.corrwith(pd.DataFrame(c).T, method="spearman")
            xs_rows.append({"split": split, "feature d'actif": f, "corr. rang moy. tilt voulu": cs.mean(),
                            "t (jours, naïf)": cs.mean() / cs.std() * np.sqrt(cs.notna().sum())})
    return pd.DataFrame(rows), pd.DataFrame(xs_rows)


def dissect_meta(ds, X):
    from stable_baselines3 import PPO

    from experiments.exp10_meta import _evaluate_meta_ppo
    from src.envs.meta_env import build_meta_features
    precomp, meta_feats, _ = build_meta_features(ds, fee=FEE)
    d = CKPT / "exp10_meta"
    seeds = sorted(int(p.stem.split("_s")[-1]) for p in d.glob("meta_ppo_s*.zip"))
    rows = []
    for split in ("val", "test"):
        alphas = []
        for s in seeds:
            vn = _load_vecnorm(d / f"vecnorm_s{s}.pkl", ds, precomp, meta_feats)
            o = _evaluate_meta_ppo(PPO.load(d / f"meta_ppo_s{s}.zip"), vn, ds, precomp, meta_feats, split=split)
            alphas.append(o["meta_alpha"])
            mt = o["meta_t"]
        a = np.mean(alphas, 0)
        for k, name in enumerate(precomp["names"]):
            b, tt, r2 = ols_nw(a[:, k], X[mt], lags=3)
            rows.append({"agent": "Meta-PPO", "split": split, "cible": f"poids {name}", "moyenne": a[:, k].mean(),
                         "écart-type": a[:, k].std(), "écart-type inter-seeds": np.std(alphas, 0)[:, k].mean(),
                         "R²": r2, **{f"β {r}": b[j + 1] for j, r in enumerate(REGRESSORS)},
                         **{f"t {r}": tt[j + 1] for j, r in enumerate(REGRESSORS)}})
    return pd.DataFrame(rows)


def _load_vecnorm(path, ds, precomp, meta_feats):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from experiments.exp10_meta import REBAL as MREBAL, TAU
    from src.envs.meta_env import MetaPortfolioEnv
    a, b = split_bounds(ds["dates"], "train")
    venv = DummyVecEnv([lambda: MetaPortfolioEnv(ds["open"], ds["close"], ds["rf"], meta_features=meta_feats,
                                                 strategy_weights=precomp["target_weights"], fee=FEE, tau=TAU,
                                                 rebal_freq=MREBAL, start=a, end=b, strategy_names=precomp["names"])])
    return VecNormalize.load(str(path), venv)


def vix_cash_rule(vix, x, y, n):
    """1/N (+ x de cash si VIX de la veille > y) ; ordre au 1er jour, tous les REBAL jours et à chaque changement de régime."""
    state = {}

    def fn(env):
        risk = bool(vix[env.t] > y)
        if env.t == env.history["t"][0] or (env.t - env.history["t"][0]) % REBAL == 0 or risk != state.get("risk"):
            state["risk"] = risk
            c = x if risk else 0.0
            return np.concatenate([[c], np.full(n, (1 - c) / n)])
        return None
    return fn


def _run_rule(ds, vix, x, y, split=None, period=None):
    o = run_policy(make_env(ds, split, period=period, fee=FEE), vix_cash_rule(vix, x, y, len(ds["tickers"])))
    return o, compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])


def calibrate(ds, vix, end):
    """Meilleur (x, y) au Sharpe sur 2011..end (aucune donnée postérieure)."""
    grid = [(x, y, _run_rule(ds, vix, x, y, period=("2010-01-01", end))[1]["Sharpe"]) for x in X_GRID for y in Y_GRID]
    return max(grid, key=lambda g: g[2]), pd.DataFrame(grid, columns=["x cash", "y VIX", "Sharpe calib."])


def rule_study(ds, vix):
    (x, y, sr), grid = calibrate(ds, vix, "2021-12-31")
    grid.to_csv(OUT / "rule_grid_trainval.csv", index=False)
    rows, cmp = [], []
    for split in ("val", "test"):
        a, b = split_bounds(ds["dates"], split)
        rf = ds["rf"][a:b - 1].astype(np.float64)
        o, m = _run_rule(ds, vix, x, y, split)
        r_rule = np.diff(o["values"]) / o["values"][:-1]
        fc = np.load(RESULTS / "final_30seeds" / f"curves_{split}.npz")
        ag = [np.diff(fc[k]) / fc[k][:-1] for k in fc.files if k.startswith(f"{AGENT}|s")]
        refs = {"PPO BASE (ensemble 30 seeds)": np.mean(ag, 0),
                "1/N mensuel": np.diff(fc["1/N mensuel|base"]) / fc["1/N mensuel|base"][:-1]}
        fm = pd.read_csv(RESULTS / "final_30seeds" / f"metrics_{split}.csv")
        rows.append({"split": split, "méthode": f"Règle VIX (x={x:.0%}, y={y})", **m,
                     "% jours en régime cash": 100 * float(np.mean(vix[a:b] > y))})
        rows.append({"split": split, "méthode": "PPO BASE (moy. 30 seeds)",
                     **fm[fm.config == AGENT].drop(columns=["config", "seed"]).mean().to_dict()})
        rows.append({"split": split, "méthode": "1/N mensuel", **fm[fm.config == "1/N mensuel"].iloc[0].drop(["config", "seed"]).to_dict()})
        for name, r in refs.items():
            mm = memmel_sharpe_test(r_rule, r, rf=rf)
            pr = politis_romano_sharpe_test(r_rule, r, rf=rf, n_boot=2000)
            cmp.append({"split": split, "comparaison": f"Règle VIX vs {name}", "Δ Sharpe": mm["delta_sr"],
                        "Memmel p": mm["p_value"], "PR p": pr["p_value"], "corr. rendements": np.corrcoef(r_rule, r)[0, 1]})

    # walk-forward annuel expansif : (x, y) recalibrés sur 2011..Y-1 seulement
    wf = pd.read_csv(RESULTS / "exp7_seeds" / "walkforward" / "walkforward_metrics.csv")
    wf_rows, chain = [], []
    for yr in YEARS:
        (xx, yy, _), _ = calibrate(ds, vix, f"{yr - 1}-12-31")
        o, m = _run_rule(ds, vix, xx, yy, period=(f"{yr}-01-01", f"{yr}-12-31"))
        chain.append(o["values"])
        d = wf[wf.year == yr]
        wf_rows.append({"année": yr, "x": xx, "y": yy, "Règle VIX": m["Sharpe"],
                        "PPO BASE (moy. 30 seeds)": d[d.config == "agent"].Sharpe.mean(),
                        "1/N mensuel": d[d.config == "1/N mensuel"].Sharpe.iloc[0]})
    wf_df = pd.DataFrame(wf_rows)
    wc = pd.read_csv(RESULTS / "exp7_seeds" / "walkforward" / "walkforward_curves.csv", index_col=0)
    v_rule = _chain(chain)
    rf_all = ds["rf"][np.searchsorted(ds["dates"], pd.to_datetime(wc.index))].astype(np.float64)
    rf_wf = rf_all[:-1]
    assert len(v_rule) == len(wc), (len(v_rule), len(wc))
    r_rule = np.diff(v_rule) / v_rule[:-1]
    wf_sr = {"Règle VIX (recalibrée/an)": compute_metrics(v_rule, rf_all)["Sharpe"]}
    for col in ("Agent (médiane seeds)", "1/N mensuel"):
        r = np.diff(wc[col].to_numpy()) / wc[col].to_numpy()[:-1]
        wf_sr[col] = compute_metrics(wc[col].to_numpy(), rf_all)["Sharpe"]
        mm = memmel_sharpe_test(r_rule, r, rf=rf_wf)
        cmp.append({"split": "WF 2019-2026", "comparaison": f"Règle VIX vs {col}", "Δ Sharpe": mm["delta_sr"],
                    "Memmel p": mm["p_value"], "PR p": politis_romano_sharpe_test(r_rule, r, rf=rf_wf, n_boot=2000)["p_value"],
                    "corr. rendements": np.corrcoef(r_rule, r)[0, 1]})
    return {"x": x, "y": y, "Sharpe calib.": sr}, pd.DataFrame(rows), pd.DataFrame(cmp), wf_df, wf_sr


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ds = load_ds()
    X, vix = regime_variables(ds)
    ppo, xs = dissect_ppo(ds, X)
    meta = dissect_meta(ds, X)
    reg = pd.concat([ppo, meta], ignore_index=True)
    reg.to_csv(OUT / "regressions.csv", index=False)
    xs.to_csv(OUT / "cross_section_tilts.csv", index=False)
    best, rule, cmp, wf, wf_sr = rule_study(ds, vix)
    rule.to_csv(OUT / "rule_vs_base.csv", index=False)
    cmp.to_csv(OUT / "rule_tests.csv", index=False)
    wf.to_csv(OUT / "rule_walkforward.csv", index=False)
    (OUT / "rule_best.json").write_text(json.dumps({**best, "walkforward_chained_sharpe": wf_sr}, indent=2))
    pd.set_option("display.width", 250)
    cols = ["agent", "split", "cible", "moyenne", "écart-type", "R²"] + [f"t {r}" for r in REGRESSORS]
    print(f"=== régressions (t Newey-West) ===\n{reg[cols].round(3).to_string(index=False)}")
    print(f"\n=== tilts voulus vs features d'actif ===\n{xs.round(3).to_string(index=False)}")
    print(f"\n=== règle calibrée sur train+val : {best} ===")
    print(rule[["split", "méthode", "Sharpe", "CAGR", "Max Drawdown", "Turnover (ann.)"]].round(3).to_string(index=False))
    print(f"\n{cmp.round(4).to_string(index=False)}\n\n=== walk-forward ===\n{wf.round(3).to_string(index=False)}\n{wf_sr}")


if __name__ == "__main__":
    main()
