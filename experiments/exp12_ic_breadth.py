"""Exp. 12 (Phase 7A) : comment l'IC minimal exploitable bouge-t-il avec la largeur, l'horizon et les frais ?

Prolonge l'Exp. 11 (même signal synthétique d'IC exact, même règle oracle w ∝ exp(κ·s)) sur une grille
univers {etf (10 ETFs), large50 (50 grandes actions)} × horizon H {5, 21 jours, rééquilibrage tous les H jours}
× frais {0, 5, 10, 20 bps} × IC × plusieurs tirages du bruit du signal (la réalisation du bruit compte).
Confronte les seuils mesurés à la loi fondamentale de la gestion active (Grinold) : IR ≈ IC·√BR, BR = N·252/H.

κ est choisi sur la VAL seulement (par univers, horizon, frais et IC) ; κ = 0,5 (Exp. 11) est gardé en contrôle.

Étapes :
  --stage oracle : règle oracle sur toute la grille (local, ~5 min sur 4 cœurs) -> oracle_runs.csv.gz
  --stage ppo    : PPO LOOSE / BASE sur quelques points de grille, 30 seeds (serveur : run_exp12_server.sh)
  --report-only  : tableaux, seuils, loi fondamentale et figure depuis les CSV sauvés (inclut PPO si présent)
"""
from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.best_config import variant
from experiments.exp11_synthetic_ic import EW, LOOSE_ENV, SIGNAL_SEED, _key, _ret, synthetic_signal, tilt_rule
from experiments.runner import RESULTS, _holm, default_jobs, load_ds, run_configs
from src.eval.metrics import compute_metrics, memmel_sharpe_test
from src.manifest import write_manifest
from src.train import split_bounds

EXP = "exp12_ic_breadth"
OUT = RESULTS / EXP
UNIVERSES = ("etf", "large50")
N_ASSETS = {"etf": 10, "large50": 50}
HORIZONS = (5, 21)
FEES_BPS = (0, 5, 10, 20)  # 0 = brut, sert à la loi fondamentale (qui ignore les coûts)
KAPPAS = (0.25, 0.5, 1.0, 2.0, 4.0)
ICS = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.15, 0.20, 0.30)
N_NOISE = 20  # tirages du bruit du signal : seed SIGNAL_SEED + k (k = 0 reproduit la règle de l'Exp. 11)
SPLITS_EVAL = ("val", "test")
KEYS = ["universe", "horizon", "fee_bps"]
ALPHA = 0.05

# --- PPO (serveur) : large50 à H = 5 (effet de largeur pur vs Exp. 11, ETF H = 5) et H = 21 (effet horizon) ;
# IC = 0 toujours inclus (référence du gain dû au signal), 0,05 ≈ 2× le seuil oracle à 10 bps, 0,20 = seuil PPO Exp. 11
PPO_POINTS = (("large50", 5, (0.0, 0.05, 0.10, 0.20)), ("large50", 21, (0.0, 0.05, 0.10, 0.20)))
PPO_FEE = 0.001


# ---------------------------------------------------------------------------------------- détection des seuils
def holm_nan(p):
    """Holm sur les seules p-values définies (les NaN, ex. IC = 0 vs lui-même, ne comptent pas dans la famille)."""
    p = pd.Series(p, dtype=float)
    out = p.copy()
    ok = p.notna()
    out[ok] = _holm(p[ok].to_numpy())
    return out


def sustained_from(ic, ok):
    """Plus petit IC de la grille (triée) à partir duquel `ok` reste vrai jusqu'au bout ; nan si ok[-1] est faux."""
    ok = np.asarray(ok, dtype=bool)
    if not ok[-1]:
        return np.nan
    j = 0 if ok.all() else len(ok) - int(np.argmin(ok[::-1]))
    return float(np.asarray(ic)[j])


def crossing(ic, y):
    """IC où y passe durablement > 0, interpolé linéairement avec le point précédent (ic[0] si y > 0 partout)."""
    ic, y = np.asarray(ic, float), np.asarray(y, float)
    x = sustained_from(ic, y > 0)
    if np.isnan(x):
        return np.nan
    j = int(np.searchsorted(ic, x))
    if j == 0:
        return float(ic[0])
    return float(ic[j - 1] + (ic[j] - ic[j - 1]) * (-y[j - 1]) / (y[j] - y[j - 1]))


# ------------------------------------------------------------------------------------------------ étage oracle
def _oracle_job(universe, horizon, n_noise):
    from src.eval.baselines import equal_weight, run_policy
    from src.train import make_env
    ds = load_ds(universe=universe)
    envs = {(s, f): make_env(ds, s, fee=f / 1e4) for s in SPLITS_EVAL for f in FEES_BPS}
    ew = {}
    for k, env in envs.items():
        o = run_policy(env, equal_weight(ds["close"], ds["tickers"]))
        ew[k] = (_ret(o["values"]), compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])["Sharpe"])
    rows = []
    for k in range(n_noise):
        sigs = {ic: synthetic_signal(ds["open"], ds["dates"], ic, horizon, SIGNAL_SEED + k)[0] for ic in ICS}
        for (split, fee), env in envs.items():
            r_ew, sr_ew = ew[split, fee]
            for kappa in KAPPAS:
                for ic in ICS:  # ICS[0] = 0 : r0 est la même règle sur le bruit seul (nombres aléatoires communs)
                    o = run_policy(env, tilt_rule(sigs[ic], kappa, horizon))
                    r, rf = _ret(o["values"]), ds["rf"][o["t"][:-1]].astype(np.float64)
                    if ic == 0:
                        r0 = r
                    m = compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])
                    act = r - r_ew
                    rows.append({"universe": universe, "horizon": horizon, "fee_bps": fee, "kappa": kappa, "IC": ic,
                                 "noise": k, "split": split, "Sharpe": m["Sharpe"], "Sharpe 1/N": sr_ew,
                                 "CAGR": m["CAGR"], "Max DD": m["Max Drawdown"],
                                 "Turnover (ann.)": m["Turnover (ann.)"],
                                 "IR actif vs 1/N": act.mean() / act.std(ddof=1) * math.sqrt(252),
                                 "Memmel p vs 1/N": memmel_sharpe_test(r, r_ew, rf=rf)["p_value"],
                                 "Memmel p vs IC=0": memmel_sharpe_test(r, r0, rf=rf)["p_value"] if ic else np.nan})
    return rows


def run_oracle(n_noise, n_jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(u, h) for u in UNIVERSES for h in HORIZONS]
    with ProcessPoolExecutor(min(n_jobs, len(jobs)), mp_context=get_context("spawn")) as pool:
        res = pool.map(_oracle_job, *zip(*jobs), [n_noise] * len(jobs))
        df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(OUT / "oracle_runs.csv.gz", index=False, float_format="%.6g")
    write_manifest(OUT / "manifest_oracle.json", exp=EXP, stage="oracle", universes=UNIVERSES, horizons=HORIZONS,
                   fees_bps=FEES_BPS, kappas=KAPPAS, ics=ICS, noise_seeds=[SIGNAL_SEED + k for k in range(n_noise)])


# --------------------------------------------------------------------------------------------- étage PPO
def add_signal_h(ds, ic, horizon):
    sig, _ = synthetic_signal(ds["open"], ds["dates"], ic, horizon)
    return {**ds, "features": np.concatenate([ds["features"], sig], axis=1),
            "feature_names": ds["feature_names"] + [f"{t}_synth" for t in ds["tickers"]], "signal": sig}


# fonctions de features adressables par runner.load_ds("experiments.exp12_ic_breadth:h21_ic100")
for _h in HORIZONS:
    for _ic in ICS:
        globals()[f"h{_h}_{_key(_ic)}"] = partial(add_signal_h, ic=_ic, horizon=_h)


def ppo_exp(universe, horizon):
    return f"{EXP}/ppo_{universe}_h{horizon}"


def ppo_configs(universe, horizon, ics, timesteps=200_000):
    cfgs = {}
    for ic in ics:
        feat = f"experiments.exp12_ic_breadth:h{horizon}_{_key(ic)}"
        common = dict(features=feat, universe=universe, timesteps=timesteps)
        cfgs[f"PPO LOOSE | IC={ic:.3f}"] = variant(**common, env_kwargs={**LOOSE_ENV, "fee": PPO_FEE})
        cfgs[f"PPO BASE | IC={ic:.3f}"] = variant(**common, env_kwargs={"fee": PPO_FEE})
    return cfgs


def run_ppo(seeds, n_jobs, timesteps=200_000, points=PPO_POINTS):
    for universe, horizon, ics in points:
        run_configs(ppo_exp(universe, horizon), ppo_configs(universe, horizon, ics, timesteps), seeds,
                    SPLITS_EVAL, n_jobs, fee=PPO_FEE, universe=universe)


def ppo_report():
    """Une ligne par (point, méthode, IC, split) : Sharpe des seeds, gain vs 1/N et vs IC = 0 (Memmel sur le
    portefeuille ensemble = moyenne des rendements des seeds, Welch sur les Sharpe des seeds), Holm par split."""
    rows = []
    for universe, horizon, _ in PPO_POINTS:
        d = RESULTS / ppo_exp(universe, horizon)
        if not (d / "metrics_test.csv").exists():
            continue
        ds = load_ds(universe=universe)
        for split in SPLITS_EVAL:
            df, z = pd.read_csv(d / f"metrics_{split}.csv"), np.load(d / f"curves_{split}.npz")
            a, b = split_bounds(ds["dates"], split)
            rf = ds["rf"][a:b - 1].astype(np.float64)
            rets = {}
            for k in z.files:
                if k != "t":
                    rets.setdefault(k.rsplit("|", 1)[0], []).append(_ret(z[k]))
            rets = {k: np.mean(v, axis=0) for k, v in rets.items()}
            sr_ew = float(df[df.config == EW].Sharpe.iloc[0])
            for name, g in df[df.config.str.contains(" | IC=", regex=False)].groupby("config"):
                method, ic = name.split(" | IC=")
                ref = f"{method} | IC=0.000"
                sh, sh0 = g.Sharpe.to_numpy(), df[df.config == ref].Sharpe.to_numpy()
                rows.append({"universe": universe, "horizon": horizon, "fee_bps": PPO_FEE * 1e4, "split": split,
                             "méthode": method, "IC": float(ic), "n seeds": len(sh), "Sharpe (moy.)": sh.mean(),
                             "Sharpe (std)": sh.std(ddof=1), "Sharpe 1/N": sr_ew, "gain vs 1/N": sh.mean() - sr_ew,
                             "Δ Sharpe vs IC=0": sh.mean() - sh0.mean(),
                             "Turnover (ann.)": g["Turnover (ann.)"].mean(),
                             "Memmel p vs 1/N": memmel_sharpe_test(rets[name], rets[EW], rf=rf)["p_value"],
                             "p Welch vs IC=0": stats.ttest_ind(sh, sh0, equal_var=False).pvalue
                             if float(ic) else np.nan,
                             "Memmel p vs IC=0": memmel_sharpe_test(rets[name], rets[ref], rf=rf)["p_value"]
                             if float(ic) else np.nan})
    t = pd.DataFrame(rows)
    if len(t):
        for col in ("Memmel p vs 1/N", "Memmel p vs IC=0", "p Welch vs IC=0"):
            t[f"{col} (Holm)"] = t.groupby("split")[col].transform(holm_nan)
        t.to_csv(OUT / "ppo_summary.csv", index=False)
        print(f"\n=== PPO (seeds) ===\n{t.round(3).to_string(index=False)}")
    return t


# ------------------------------------------------------------------------------------------------ rapport
def select_kappa(df):
    """κ par (univers, H, frais, IC) maximisant le Sharpe moyen (sur les tirages de bruit) de la VAL uniquement."""
    v = df[df.split == "val"].groupby(KEYS + ["IC", "kappa"]).Sharpe.mean().reset_index()
    return v.loc[v.groupby(KEYS + ["IC"]).Sharpe.idxmax(), KEYS + ["IC", "kappa"]]


def aggregate(df):
    """Holm par famille (cellule, κ, split, tirage) sur la grille d'IC, puis résumé sur les tirages de bruit."""
    df = df.copy()
    fam = KEYS + ["kappa", "split", "noise"]
    for col in ("Memmel p vs 1/N", "Memmel p vs IC=0"):
        df[f"{col} (Holm)"] = df.groupby(fam)[col].transform(holm_nan)
    df["gain vs 1/N"] = df.Sharpe - df["Sharpe 1/N"]
    df = df.merge(df[df.IC == 0][fam + ["Sharpe"]].rename(columns={"Sharpe": "Sharpe IC=0"}), on=fam)
    df["Δ Sharpe vs IC=0"] = df.Sharpe - df["Sharpe IC=0"]
    df["bat 1/N"] = (df["gain vs 1/N"] > 0) & (df["Memmel p vs 1/N (Holm)"] < ALPHA)
    df["bat IC=0"] = (df["Δ Sharpe vs IC=0"] > 0) & (df["Memmel p vs IC=0 (Holm)"] < ALPHA)
    g = df.groupby(KEYS + ["kappa", "split", "IC"])
    return g.agg(**{"Sharpe (moy.)": ("Sharpe", "mean"), "Sharpe (std)": ("Sharpe", "std"),
                    "Sharpe 1/N": ("Sharpe 1/N", "first"), "gain vs 1/N": ("gain vs 1/N", "mean"),
                    "Δ Sharpe vs IC=0": ("Δ Sharpe vs IC=0", "mean"), "IR actif vs 1/N": ("IR actif vs 1/N", "mean"),
                    "Turnover (ann.)": ("Turnover (ann.)", "mean"),
                    "p Holm vs 1/N (médiane)": ("Memmel p vs 1/N (Holm)", "median"),
                    "p Holm vs IC=0 (médiane)": ("Memmel p vs IC=0 (Holm)", "median"),
                    "% tirages battant 1/N": ("bat 1/N", "mean"),
                    "% tirages battant IC=0": ("bat IC=0", "mean")}).reset_index()


def thresholds(summ):
    """Seuils par (cellule, split) : passage du gain moyen vs 1/N au-dessus de 0 (interp.), et plus petit IC à
    partir duquel la majorité des tirages bat significativement IC = 0 / le 1/N (Memmel-Holm < 5 %)."""
    rows = []
    for key, d in summ.groupby(KEYS + ["split"]):
        d = d.sort_values("IC")
        x = d.IC.to_numpy()
        rows.append({**dict(zip(KEYS + ["split"], key)), "κ (val, à IC=0,10)": d.loc[d.IC == 0.10, "kappa"].iloc[0],
                     "IC gain vs 1/N > 0 (interp.)": crossing(x, d["gain vs 1/N"]),
                     "IC exploité vs IC=0 (Holm, maj. tirages)": sustained_from(x, (d["% tirages battant IC=0"] > 0.5)
                                                                                 & (x > 0)),
                     "IC battant 1/N (Holm, maj. tirages)": sustained_from(x, d["% tirages battant 1/N"] > 0.5)})
    return pd.DataFrame(rows)


def fundamental_law(summ_k05, thr_k05):
    """IR ≈ IC·√BR, BR = N·252/H. (1) Pente de l'IR actif brut (vs 1/N, frais 0) en IC sur IC ≤ 0,10, comparée
    à √BR. (2) Seuils (κ = 0,5 fixe, frais > 0) relatifs à etf / H = 5, comparés à 1/√BR (coût fixe) et à
    1/√(N·H) (coût ∝ turnover ∝ 1/H, indépendant de N à κ fixé : seuil ≈ coût / (IC→IR) ∝ (1/H) / √(N/H))."""
    rows = []
    for (u, h, split), d in summ_k05[summ_k05.fee_bps == 0].groupby(["universe", "horizon", "split"]):
        d = d[d.IC <= 0.10]
        slope = np.polyfit(d.IC, d["IR actif vs 1/N"], 1)[0]
        br = N_ASSETS[u] * 252 / h
        rows.append({"universe": u, "horizon": h, "split": split, "BR (paris/an)": br, "√BR": math.sqrt(br),
                     "pente IR/IC mesurée": slope, "efficacité (pente/√BR)": slope / math.sqrt(br)})
    law = pd.DataFrame(rows)
    ref = law[(law.universe == "etf") & (law.horizon == 5)].set_index("split")
    law["pente relative mesurée"] = law["pente IR/IC mesurée"] / law.split.map(ref["pente IR/IC mesurée"])
    law["pente relative prédite (√BR)"] = law["√BR"] / law.split.map(ref["√BR"])
    col = "IC gain vs 1/N > 0 (interp.)"
    t = thr_k05[thr_k05.fee_bps > 0].copy()
    r = t[(t.universe == "etf") & (t.horizon == 5)].set_index(["fee_bps", "split"])[col]
    t["seuil relatif mesuré"] = t[col].to_numpy() / r.reindex(pd.MultiIndex.from_frame(t[["fee_bps", "split"]])).to_numpy()
    n = t.universe.map(N_ASSETS)
    t["prédit 1/√BR"] = np.sqrt(10 * 252 / 5 / (n * 252 / t.horizon))
    t["prédit 1/√(N·H)"] = np.sqrt(10 * 5 / (n * t.horizon))
    return law, t[KEYS + ["split", col, "seuil relatif mesuré", "prédit 1/√BR", "prédit 1/√(N·H)"]]


def plot(summ, ppo):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey="row")
    colors = {"etf": "tab:blue", "large50": "tab:red"}
    styles = {0: ":", 5: "-.", 10: "-", 20: "--"}
    for i, split in enumerate(SPLITS_EVAL):
        for j, h in enumerate(HORIZONS):
            ax = axes[i, j]
            for (u, f), g in summ[(summ.split == split) & (summ.horizon == h)].groupby(["universe", "fee_bps"]):
                g = g.sort_values("IC")
                ax.plot(g.IC, g["gain vs 1/N"], ls=styles[f], color=colors[u], marker="o" if f == 10 else None,
                        ms=3, label=f"oracle {u}, {f} bps")
            if len(ppo):
                for (u, m), g in ppo[(ppo.split == split) & (ppo.horizon == h)].groupby(["universe", "méthode"]):
                    ax.plot(g.IC, g["gain vs 1/N"], ls="none", marker="s" if "LOOSE" in m else "^", ms=6,
                            color=colors[u], mfc="white", label=f"{m} {u}, 10 bps")
            ax.axhline(0, color="k", lw=0.8)
            ax.set_title(f"{split} ({'2019–2021' if split == 'val' else '2022–2026'}), H = {h} j")
            ax.grid(alpha=0.3)
            if i == 1:
                ax.set_xlabel("IC du signal synthétique (rendement Open→Open à H jours)")
        axes[i, 0].set_ylabel("Gain de Sharpe vs 1/N (net de frais)")
    axes[0, 1].legend(fontsize=7, ncol=2)
    fig.suptitle("Exp. 12 — gain de la règle oracle sur le 1/N selon l'IC, la largeur, l'horizon et les frais "
                 f"(moyenne de {N_NOISE} tirages du bruit, κ choisi sur la val)")
    fig.tight_layout()
    fig.savefig(OUT / "ic_threshold_breadth.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def report():
    df = pd.read_csv(OUT / "oracle_runs.csv.gz")
    summ_all = aggregate(df)
    summ_all.to_csv(OUT / "oracle_summary_all_kappa.csv", index=False, float_format="%.5g")
    summ = summ_all.merge(select_kappa(df), on=KEYS + ["IC", "kappa"])
    summ.to_csv(OUT / "oracle_summary.csv", index=False, float_format="%.5g")
    thr = thresholds(summ)
    thr05 = thresholds(summ_all[summ_all.kappa == 0.5]).drop(columns="κ (val, à IC=0,10)")
    thr = thr.merge(thr05, on=KEYS + ["split"], suffixes=("", " [κ=0,5]"))
    thr.to_csv(OUT / "ic_thresholds.csv", index=False, float_format="%.4g")
    law, law_thr = fundamental_law(summ_all[summ_all.kappa == 0.5], thr05)
    law.to_csv(OUT / "fundamental_law_slope.csv", index=False, float_format="%.4g")
    law_thr.to_csv(OUT / "fundamental_law_thresholds.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    print(f"\n=== Seuils d'IC (règle oracle, κ choisi sur la val) ===\n{thr.round(3).to_string(index=False)}")
    print(f"\n=== Loi fondamentale : pente de l'IR actif brut ===\n{law.round(3).to_string(index=False)}")
    print(f"\n=== Loi fondamentale : seuils relatifs à etf / H=5 ===\n{law_thr.round(3).to_string(index=False)}")
    plot(summ, ppo_report())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Exp. 12 : IC minimal exploitable selon largeur, horizon et frais")
    ap.add_argument("--stage", choices=("oracle", "ppo"), default="oracle")
    ap.add_argument("--noise", type=int, default=N_NOISE, help="tirages du bruit du signal (étage oracle)")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--n-jobs", type=int, default=default_jobs())
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.report_only:
        if a.stage == "oracle":
            run_oracle(a.noise, a.n_jobs)
        else:
            run_ppo(a.seeds, a.n_jobs, a.timesteps)
    report()
