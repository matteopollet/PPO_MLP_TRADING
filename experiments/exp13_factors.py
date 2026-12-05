"""Exp. 13 (Phase 7B) : les facteurs de prix documentés atteignent-ils le seuil d'exploitabilité ?

Facteurs causaux (prix de clôture connus en t, exécution à Open[t+1]) :
  mom_12_1  : momentum 12-1, Close[t-21] / Close[t-252] - 1 (Jegadeesh-Titman)
  rev_1m    : retournement court terme, -(Close[t] / Close[t-21] - 1) (Jegadeesh 1990)
  lowvol    : faible volatilité, -écart-type des log-rendements sur 60 j (Ang et al. 2006)
  high52    : proximité du plus haut 52 semaines, Close[t] / max(Close[t-251..t]) - 1 (George-Hwang 2004)

IC (même définition que realized_ic d'Exp. 11 / information_coefficient d'Exp. 6c) : Spearman en coupe transverse
par jour, contre le rendement tradable Open[t+1] -> Open[t+1+h], moyenné par split. Les rendements à h jours se
chevauchent : t-stat de Newey-West (noyau de Bartlett, h retards) et, en contrôle, t-stat sur 1 jour sur h
(échantillon non chevauchant, comme Exp. 6c).

Règle : tilt_rule d'Exp. 11 (w ∝ exp(0,5·z), z = facteur standardisé en coupe), rééquilibrage mensuel, net de 10 bps,
contre le 1/N mensuel (Memmel + Politis-Romano, Holm par split).
PPO (serveur uniquement) : PPO LOOSE d'Exp. 11, avec / sans le facteur retenu sur train + val (z-score en coupe,
N colonnes ajoutées aux features).

Usage :
  python -m experiments.exp13_factors                     # IC + règle + rapport (~1 min sur un Mac)
  python -m experiments.exp13_factors --stage ppo --seeds 30 --n-jobs 18   # serveur
  python -m experiments.exp13_factors --report-only
"""
from __future__ import annotations

import argparse
from functools import partial

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.best_config import variant
from experiments.exp11_synthetic_ic import FEE, LOOSE_ENV, tilt_rule
from experiments.runner import RESULTS, _holm, default_jobs, load_ds, run_configs
from src.eval.metrics import compute_metrics, memmel_sharpe_test, politis_romano_sharpe_test
from src.train import SPLITS, make_env, split_bounds

EXP = "exp13_factors"
OUT = RESULTS / EXP
UNIVERSES = ("etf", "large50")
HORIZONS = (5, 21)
DECAY_HORIZONS = (1, 2, 5, 10, 21, 42, 63)
REBAL = 21
KAPPA = 0.5
EW = "1/N mensuel"
# seuil Exp. 11 (règle oracle, 10 ETFs, 5 j, test) : IC Pearson série temporelle 0,092, soit un IC de Spearman en
# coupe ≈ 0,05 (signal_ic_realized.csv : 0,040 à 0,075 et 0,055 à 0,10). Repère approximatif, cf. Exp. 12.
CS_THRESHOLD = 0.05


def _df(close):
    return pd.DataFrame(np.asarray(close, dtype=np.float64))


FACTORS = {
    "mom_12_1": lambda c: (_df(c).shift(21) / _df(c).shift(252) - 1).to_numpy(),
    "rev_1m": lambda c: (1 - _df(c) / _df(c).shift(21)).to_numpy(),
    "lowvol": lambda c: (-np.log(_df(c)).diff().rolling(60).std()).to_numpy(),
    "high52": lambda c: (_df(c) / _df(c).rolling(252).max() - 1).to_numpy(),
}


def forward_returns(open_, h):
    """(T, N) : Open[t+1+h] / Open[t+1] - 1, NaN quand inconnu (fin d'échantillon)."""
    o = np.asarray(open_, dtype=np.float64)
    fwd = np.full(o.shape, np.nan)
    fwd[:len(o) - h - 1] = o[h + 1:] / o[1:len(o) - h] - 1
    return fwd


def daily_ic(fac, fwd):
    """IC de Spearman en coupe pour chaque jour (NaN si un actif manque ou si le facteur est constant)."""
    ok = np.isfinite(fac).all(axis=1) & np.isfinite(fwd).all(axis=1)
    ic = np.full(len(fac), np.nan)
    ra, rb = stats.rankdata(fac[ok], axis=1), stats.rankdata(fwd[ok], axis=1)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        ic[ok] = (ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    return ic


def newey_west_t(x, lags):
    """t-stat de la moyenne avec variance de long terme de Newey-West (Bartlett)."""
    x = np.asarray(x, float)
    n, e = len(x), x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(s / n)


def ic_rows(ds, universe, horizons=HORIZONS):
    rows = []
    for h in horizons:
        fwd = forward_returns(ds["open"], h)
        for name, f in FACTORS.items():
            ic = daily_ic(f(ds["close"]), fwd)
            for split in SPLITS:
                a, b = split_bounds(ds["dates"], split)
                x = ic[a:b][np.isfinite(ic[a:b])]
                sub = x[::h]
                rows.append({"univers": universe, "facteur": name, "horizon": h, "split": split, "jours": len(x),
                             "IC moyen": x.mean(), "t NW": newey_west_t(x, h),
                             "t non chev.": sub.mean() / sub.std(ddof=1) * np.sqrt(len(sub)),
                             "% jours IC > 0": 100 * (x > 0).mean(), "IC std": x.std(ddof=1)})
    return rows


def zscore_cs(fac):
    """Standardisation en coupe (jour par jour) ; 0 tant que le facteur n'est pas défini."""
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (fac - fac.mean(axis=1, keepdims=True)) / fac.std(axis=1, keepdims=True)
    return np.nan_to_num(z.clip(-5, 5), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def add_factor(ds, factor):
    z = zscore_cs(FACTORS[factor](ds["close"]))
    return {**ds, "features": np.concatenate([ds["features"], z], axis=1),
            "feature_names": ds["feature_names"] + [f"{t}_{factor}" for t in ds["tickers"]]}


for _f in FACTORS:  # adressables par runner.load_ds("experiments.exp13_factors:feat_mom_12_1")
    globals()[f"feat_{_f}"] = partial(add_factor, factor=_f)


def run_ic():
    rows, decay = [], []
    for u in UNIVERSES:
        ds = load_ds(universe=u)
        rows += ic_rows(ds, u)
        decay += ic_rows(ds, u, DECAY_HORIZONS)
    pd.DataFrame(rows).to_csv(OUT / "ic_table.csv", index=False)
    pd.DataFrame(decay)[["univers", "facteur", "horizon", "split", "IC moyen", "t NW"]].to_csv(
        OUT / "ic_decay.csv", index=False)


def run_rule():
    from src.eval.baselines import equal_weight, run_policy
    rows, curves = [], {s: {} for s in ("val", "test")}
    for u in UNIVERSES:
        ds = load_ds(universe=u)
        for split in ("val", "test"):
            env = lambda: make_env(ds, split, fee=FEE)
            runs = {f"{EW} | {u}": equal_weight(ds["close"], ds["tickers"])}
            runs |= {f"Tilt {f} | {u}": tilt_rule(zscore_cs(fn(ds["close"])), KAPPA, REBAL) for f, fn in FACTORS.items()}
            for name, wfn in runs.items():
                o = run_policy(env(), wfn)
                rows.append({"split": split, "config": name, "univers": u,
                             **compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])})
                curves[split][name] = o["values"]
    pd.DataFrame(rows).to_csv(OUT / "rule_metrics.csv", index=False)
    for split, c in curves.items():
        np.savez_compressed(OUT / f"rule_curves_{split}.npz", **c)


# Facteur injecté dans PPO : meilleur IC moyen train + val à 5 j (test non regardé) (cf. docs/resultats_phase7b.md)
BEST = {"etf": "mom_12_1", "large50": "mom_12_1"}


def ppo_configs(universe):
    feat = f"experiments.exp13_factors:feat_{BEST[universe]}"
    return {f"PPO LOOSE | {universe}": variant(universe=universe, env_kwargs=LOOSE_ENV),
            f"PPO LOOSE + {BEST[universe]} | {universe}": variant(universe=universe, features=feat,
                                                                   env_kwargs=LOOSE_ENV)}


def _ret(v):
    v = np.asarray(v, dtype=np.float64)
    return np.diff(v) / v[:-1]


def rule_tests():
    rules = pd.read_csv(OUT / "rule_metrics.csv")
    rows = []
    for split in ("val", "test"):
        z = np.load(OUT / f"rule_curves_{split}.npz")
        for u in UNIVERSES:
            ds = load_ds(universe=u)
            a, b = split_bounds(ds["dates"], split)
            rf = ds["rf"][a:b - 1].astype(np.float64)
            d = rules[(rules.split == split) & (rules.univers == u)].set_index("config")
            ref = f"{EW} | {u}"
            for name in d.index.drop(ref):
                r, r0 = _ret(z[name]), _ret(z[ref])
                rows.append({"split": split, "univers": u, "règle": name.split(" | ")[0],
                             "Sharpe": d.Sharpe[name], "Sharpe 1/N": d.Sharpe[ref],
                             "gain vs 1/N": d.Sharpe[name] - d.Sharpe[ref], "CAGR": d.CAGR[name],
                             "Max DD": d["Max Drawdown"][name], "Turnover (ann.)": d["Turnover (ann.)"][name],
                             "Memmel p": memmel_sharpe_test(r, r0, rf=rf)["p_value"],
                             "PR p": politis_romano_sharpe_test(r, r0, rf=rf, n_boot=2000)["p_value"]})
    t = pd.DataFrame(rows)
    for col in ("Memmel p", "PR p"):  # Holm par split sur toutes les (règle, univers)
        t[f"{col} (Holm)"] = t.groupby("split")[col].transform(lambda p: _holm(p.to_numpy()))
    return t


def ppo_report():
    from experiments.runner import significance, summarize
    for u in UNIVERSES:
        out = OUT / f"ppo_{u}"
        for split in ("val", "test"):
            if not (out / f"metrics_{split}.csv").exists():
                continue
            df = pd.read_csv(out / f"metrics_{split}.csv")
            names = list(ppo_configs(u))
            sig = significance(df[df.seed >= 0], names, names[0])
            sig.to_csv(out / f"significance_{split}.csv", index=False)
            print(f"\n=== PPO {u} / {split} ===\n{summarize(df).to_string()}\n{sig.to_string(index=False)}")


def decay_figure():
    d = pd.read_csv(OUT / "ic_decay.csv")
    fig, axes = plt.subplots(1, len(UNIVERSES), figsize=(12, 4.5), sharey=True)
    for ax, u in zip(axes, UNIVERSES):
        for (f, split), g in d[d.univers == u].groupby(["facteur", "split"]):
            if split == "train":
                continue
            ax.plot(g.horizon, g["IC moyen"], marker="o", ls="-" if split == "test" else ":",
                    color=f"C{list(FACTORS).index(f)}", label=f"{f} ({split})")
        ax.axhline(0, color="k", lw=0.8)
        ax.axhline(CS_THRESHOLD, color="r", lw=1, ls="--", label="seuil oracle Exp. 11 (≈ 0,05)")
        ax.set_xscale("log")
        ax.set_xticks(DECAY_HORIZONS, [str(h) for h in DECAY_HORIZONS])
        ax.set_xlabel("horizon h (jours, rendement Open[t+1] → Open[t+1+h])")
        ax.set_title(u)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("IC de Spearman en coupe (moyenne des jours)")
    axes[-1].legend(fontsize=7, ncol=2)
    fig.suptitle("Exp. 13 — décroissance de l'IC des facteurs de prix (val pointillé, test plein)")
    fig.tight_layout()
    fig.savefig(OUT / "ic_decay.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def report():
    ic = pd.read_csv(OUT / "ic_table.csv")
    piv = ic.pivot_table(index=["univers", "facteur", "horizon"], columns="split",
                         values=["IC moyen", "t NW", "% jours IC > 0"])[["IC moyen", "t NW", "% jours IC > 0"]]
    piv = piv.reindex(columns=["train", "val", "test"], level=1)
    print(f"\n=== Exp. 13 : IC de Spearman en coupe (t de Newey-West, h retards) ===\n{piv.round(3).to_string()}")
    decay_figure()
    t = rule_tests()
    t.round(4).to_csv(OUT / "rule_vs_ew.csv", index=False)
    print(f"\n=== Règle tilt mensuelle (κ = {KAPPA}) vs 1/N, net de 10 bps ===\n{t.round(3).to_string(index=False)}")
    ppo_report()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Exp. 13 : IC des facteurs de prix documentés")
    ap.add_argument("--stage", choices=("local", "ppo"), default="local", help="local = IC + règle (rapide)")
    ap.add_argument("--universe", choices=UNIVERSES + ("all",), default="etf", help="univers du stage ppo")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--n-jobs", type=int, default=default_jobs())
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.report_only:
        if a.stage == "local":
            run_ic()
            run_rule()
        else:
            for u in UNIVERSES if a.universe == "all" else (a.universe,):
                cfgs = {n: {**c, "timesteps": a.timesteps} for n, c in ppo_configs(u).items()}
                run_configs(f"{EXP}/ppo_{u}", cfgs, a.seeds, ("val", "test"), a.n_jobs, fee=FEE, universe=u)
    report()
