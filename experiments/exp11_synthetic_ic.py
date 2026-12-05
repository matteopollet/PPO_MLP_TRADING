"""Exp. 11 (Phase 6, contrôle positif) : l'agent sait-il exploiter un signal quand il en existe un ?

On ajoute aux 74 features une feature synthétique par actif : le rendement futur tradable
Open[t+1] -> Open[t+1+H] (H = 5 jours, décision à la clôture de t) bruité pour que sa corrélation de Pearson avec
ce rendement (IC série temporelle) vaille EXACTEMENT ic, actif par actif et split par split (le bruit est
orthogonalisé au rendement sur chaque bloc train / val / test). Même bruit pour tous les IC (nombres aléatoires
communs) : seule l'intensité du signal change d'un niveau à l'autre. Strictement isolé : rien ne change pour les
Phases 1-4 (la feature n'existe que via cfg["features"] = "experiments.exp11_synthetic_ic:icXX").

Méthodes (30 seeds, val 2019-2021 et test 2022-2026, frais 10 bps) :
  PPO BASE  : config gelée (tau=2, bande 20 %, pénalité 0,005)
  PPO LOOSE : tau=1, bande 5 %, sans pénalité de turnover, épisodes tronqués (truncated=True, bootstrap)
  BPTT-MLP  : gradient exact (config retenue en Exp. 9), mêmes features
  Règle tilt signal : w ∝ exp(0,5·s), rééquilibrage tous les H jours (référence non apprise, grille fine d'IC)

Usage serveur :
  python -m experiments.exp11_synthetic_ic --stage ppo  --seeds 30 --n-jobs 18
  python -m experiments.exp11_synthetic_ic --stage bptt --seeds 30 --n-jobs 18
  python -m experiments.exp11_synthetic_ic --report-only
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
from experiments.runner import CKPT, RESULTS, _holm, default_jobs, load_ds, run_configs
from src.eval.metrics import compute_metrics, memmel_sharpe_test, politis_romano_sharpe_test
from src.train import SPLITS, make_env, split_bounds

EXP = "exp11_synthetic_ic"
OUT = RESULTS / EXP
ICS = (0.0, 0.02, 0.05, 0.10)
# IC élevés (--ext) : à IC <= 0,10 aucun agent ne décolle, on cherche où l'apprentissage commence
EXT_ICS = (0.20, 0.30, 0.50)
EXT = OUT / "ic_ext"
RULE_ICS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.20, 0.30, 0.50)  # la règle ne coûte rien : grille plus fine
HORIZON = 5
SIGNAL_SEED = 2026
FEE = 0.001
EW = "1/N mensuel"
LOOSE_ENV = dict(tau=1.0, trade_band=0.05, turnover_penalty=0.0, truncate=True)


def synthetic_signal(open_, dates, ic, horizon=HORIZON, seed=SIGNAL_SEED):
    """(T, N) : signal s[t] tel que corr(s, Open[t+1+h]/Open[t+1] - 1) = ic exactement sur chaque split et actif.
    Les h+1 dernières lignes (rendement futur inconnu) valent 0."""
    o = np.asarray(open_, dtype=np.float64)
    T, N = o.shape
    fwd = np.full((T, N), np.nan)
    fwd[:T - horizon - 1] = o[horizon + 1:] / o[1:T - horizon] - 1
    eps_all = np.random.default_rng(seed).standard_normal((T, N))
    sig = np.zeros((T, N))
    for split in SPLITS:
        a, b = split_bounds(dates, split)
        for i in range(N):
            rows = np.arange(a, b)[np.isfinite(fwd[a:b, i])]
            z = fwd[rows, i]
            z = (z - z.mean()) / z.std()
            e = eps_all[rows, i] - eps_all[rows, i].mean()
            e -= (e @ z) / (z @ z) * z  # bruit orthogonal au rendement futur -> IC empirique exact
            e /= e.std()
            sig[rows, i] = ic * z + np.sqrt(1 - ic ** 2) * e
    return sig.astype(np.float32), fwd


def add_signal(ds, ic):
    sig, _ = synthetic_signal(ds["open"], ds["dates"], ic)
    return {**ds, "features": np.concatenate([ds["features"], sig], axis=1),
            "feature_names": ds["feature_names"] + [f"{t}_synth" for t in ds["tickers"]],
            "signal": sig}


def _key(ic):
    return f"ic{round(ic * 1000):03d}"


# fonctions de features adressables par runner.load_ds("experiments.exp11_synthetic_ic:ic050")
for _ic in sorted(set(ICS) | set(EXT_ICS) | set(RULE_ICS)):
    globals()[_key(_ic)] = partial(add_signal, ic=_ic)


def realized_ic(ds_sig, ic):
    """IC mesuré par split : Pearson série temporelle (moyenne des actifs) et Spearman en coupe (moyenne des jours)."""
    sig, fwd = synthetic_signal(ds_sig["open"], ds_sig["dates"], ic)
    rows = []
    for split in SPLITS:
        a, b = split_bounds(ds_sig["dates"], split)
        s, f = sig[a:b], fwd[a:b]
        ok = np.isfinite(f).all(axis=1)
        ts = [np.corrcoef(s[ok, i], f[ok, i])[0, 1] for i in range(s.shape[1])]
        cs = [stats.spearmanr(s[j], f[j]).statistic for j in np.where(ok)[0]]
        rows.append({"IC cible": ic, "split": split, "IC Pearson TS (moy. actifs)": np.mean(ts),
                     "IC Pearson TS (min actif)": np.min(ts), "IC Spearman coupe (moy. jours)": np.nanmean(cs)})
    return rows


def method_name(method, ic):
    return f"{method} | IC={ic:.3f}"


def ppo_configs(ics=ICS):
    cfgs = {}
    for ic in ics:
        feat = f"experiments.exp11_synthetic_ic:{_key(ic)}"
        cfgs[method_name("PPO BASE", ic)] = variant(features=feat)
        cfgs[method_name("PPO LOOSE", ic)] = variant(features=feat, env_kwargs=LOOSE_ENV)
    return cfgs


def tilt_rule(signal, kappa=0.5, every=HORIZON):
    def fn(env):
        if (env.t - env.history["t"][0]) % every:
            return None
        w = np.exp(kappa * signal[env.t])
        return np.concatenate([[0.0], w / w.sum()])
    return fn


def run_rule():
    from src.eval.baselines import run_policy
    ds = load_ds()
    rows, curves = [], {s: {} for s in ("val", "test")}
    for ic in RULE_ICS:
        sig = add_signal(ds, ic)["signal"]
        for split in ("val", "test"):
            o = run_policy(make_env(ds, split, fee=FEE), tilt_rule(sig))
            m = compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])
            rows.append({"split": split, "config": method_name("Règle tilt signal", ic), "seed": -1, **m})
            curves[split][method_name("Règle tilt signal", ic)] = o["values"]
    pd.DataFrame(rows).to_csv(OUT / "rule_metrics.csv", index=False)
    for split, c in curves.items():
        np.savez_compressed(OUT / f"rule_curves_{split}.npz", **c)


def _bptt_job(ic, seed, cfg):
    from src.manifest import write_manifest
    from src.models.bptt import evaluate_bptt, save_bptt, train_bptt
    ds = load_ds(f"experiments.exp11_synthetic_ic:{_key(ic)}")
    pol, info = train_bptt(ds, train_bounds=split_bounds(ds["dates"], "train"),
                           val_bounds=split_bounds(ds["dates"], "val"), seed=seed, fee=FEE, device="cpu", **cfg)
    (CKPT / EXP).mkdir(parents=True, exist_ok=True)
    save_bptt(pol, CKPT / EXP / f"bptt_{_key(ic)}_s{seed}.pt")
    out = {}
    for split in ("val", "test"):
        o = evaluate_bptt(pol, ds, split=split, fee=FEE)
        m = compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])
        out[split] = ({"config": method_name("BPTT-MLP", ic), "seed": seed, "best_epoch": info["best_epoch"], **m},
                      o["values"])
    write_manifest(CKPT / EXP / f"bptt_{_key(ic)}_s{seed}.json", exp=EXP, config_name=method_name("BPTT-MLP", ic), seed=seed,
                   ic=ic, config=cfg, fee=FEE, best_epoch=info["best_epoch"], metrics={s: out[s][0] for s in out})
    return out


def run_bptt(seeds, n_jobs, ics=ICS, out=OUT):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from experiments.exp9_bptt import load_best_config
    from experiments.runner import _init
    from src.manifest import write_manifest
    _, cfg = load_best_config()
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(ic, s, cfg) for ic in ics for s in range(seeds)]
    write_manifest(out / "bptt_manifest.json", exp=EXP, stage="bptt", config=cfg, ics=list(ics), seeds=list(range(seeds)),
                   n_jobs=n_jobs, fee=FEE, signal_seed=SIGNAL_SEED, horizon=HORIZON)
    with ProcessPoolExecutor(n_jobs, mp_context=get_context("spawn"), initializer=_init) as pool:
        res = list(pool.map(_bptt_job, *zip(*jobs)))
    for split in ("val", "test"):
        pd.DataFrame([r[split][0] for r in res]).to_csv(out / f"bptt_metrics_{split}.csv", index=False)
        np.savez_compressed(out / f"bptt_curves_{split}.npz",
                            **{f"{r[split][0]['config']}|s{r[split][0]['seed']}": r[split][1] for r in res})


def _ret(v):
    v = np.asarray(v, dtype=np.float64)
    return np.diff(v) / v[:-1]


def _load(split):
    """Toutes les lignes (seeds + baselines + règle) et les rendements journaliers par méthode/IC (ensemble des seeds)."""
    frames, curves = [], {}
    for d, m, c in ((d, *f) for d in (OUT, EXT) for f in ((f"metrics_{split}.csv", f"curves_{split}.npz"),
                                                            (f"bptt_metrics_{split}.csv", f"bptt_curves_{split}.npz"))):
        if (d / m).exists():
            df_m = pd.read_csv(d / m)
            frames.append(df_m if d == OUT else df_m[df_m.config.str.contains(" | IC=", regex=False)])
            z = np.load(d / c)
            for k in z.files:
                if k != "t":
                    curves.setdefault(k.rsplit("|", 1)[0], []).append(_ret(z[k]))
    rule = pd.read_csv(OUT / "rule_metrics.csv")
    frames.append(rule[rule.split == split].drop(columns="split"))
    z = np.load(OUT / f"rule_curves_{split}.npz")
    for k in z.files:
        curves[k] = [_ret(z[k])]
    df = pd.concat(frames, ignore_index=True)
    # portefeuille « ensemble » = moyenne des rendements journaliers des seeds (1/30 du capital par seed)
    return df, {k: np.mean(v, axis=0) for k, v in curves.items()}


def report():
    ds = load_ds()
    ic_rows = [r for ic in RULE_ICS for r in realized_ic(add_signal(ds, ic), ic)]
    ic_df = pd.DataFrame(ic_rows).round(4)
    ic_df.to_csv(OUT / "signal_ic_realized.csv", index=False)
    print(f"\n=== IC réalisé du signal synthétique ===\n{ic_df.to_string(index=False)}")

    table = []
    for split in ("val", "test"):
        df, rets = _load(split)
        a, b = split_bounds(ds["dates"], split)
        rf = ds["rf"][a:b - 1].astype(np.float64)
        ew_sr = float(df[df.config == EW].Sharpe.iloc[0])
        r_ew = rets[EW]
        for name, d in df[df.config.str.contains(r" \| IC=", regex=True)].groupby("config"):
            method, ic = name.split(" | IC=")
            sh = d.Sharpe.to_numpy()
            mem = memmel_sharpe_test(rets[name], r_ew, rf=rf)
            pr = politis_romano_sharpe_test(rets[name], r_ew, rf=rf, n_boot=2000)
            table.append({"split": split, "méthode": method, "IC": float(ic), "n seeds": int((d.seed >= 0).sum()) or 1,
                          "Sharpe (moy.)": sh.mean(), "Sharpe (std)": sh.std(ddof=1) if len(sh) > 1 else 0.0,
                          "Sharpe 1/N": ew_sr, "gain vs 1/N": sh.mean() - ew_sr,
                          "% seeds > 1/N": 100 * (sh > ew_sr).mean(),
                          "Turnover (ann.)": d["Turnover (ann.)"].mean(), "CAGR": d.CAGR.mean(),
                          "Max DD": d["Max Drawdown"].mean(),
                          "p seeds (t vs 1/N)": stats.ttest_1samp(sh, ew_sr).pvalue if len(sh) > 1 else np.nan,
                          "Sharpe ensemble": mem["sr1"], "Memmel p": mem["p_value"], "PR p": pr["p_value"]})
    t = pd.DataFrame(table).sort_values(["split", "méthode", "IC"]).reset_index(drop=True)
    # gain ATTRIBUABLE au signal : même méthode à IC = 0 comme référence (isole les effets mécaniques : cash, frais)
    sig_rows = []
    for split in ("val", "test"):
        df, rets = _load(split)
        a, b = split_bounds(ds["dates"], split)
        rf = ds["rf"][a:b - 1].astype(np.float64)
        for method in t[t.split == split]["méthode"].unique():
            ref = method_name(method, 0.0)
            x0 = df[df.config == ref].Sharpe.to_numpy()
            for ic in sorted(t[(t.split == split) & (t["méthode"] == method)].IC):
                name = method_name(method, ic)
                x = df[df.config == name].Sharpe.to_numpy()
                sig_rows.append({"split": split, "méthode": method, "IC": ic, "Δ Sharpe vs IC=0": x.mean() - x0.mean(),
                                 "p Welch vs IC=0": stats.ttest_ind(x, x0, equal_var=False).pvalue
                                 if ic > 0 and len(x) > 1 else np.nan,
                                 "Memmel p vs IC=0": memmel_sharpe_test(rets[name], rets[ref], rf=rf)["p_value"]
                                 if ic > 0 else np.nan})
    t = t.merge(pd.DataFrame(sig_rows), on=["split", "méthode", "IC"])
    # Holm par split sur toutes les comparaisons (méthode, IC) vs 1/N : risque de faux positif global contrôlé
    for col in ("Memmel p", "PR p", "Memmel p vs IC=0"):
        t[f"{col} (Holm)"] = t.groupby("split")[col].transform(lambda p: _holm(p.to_numpy()))
    t.to_csv(OUT / "summary_by_ic.csv", index=False)
    print(f"\n=== Exp. 11 : gain de Sharpe vs 1/N selon l'IC ===\n{t.round(3).to_string(index=False)}")

    # LOOSE vs BASE et BPTT vs BASE à IC égal (seeds, Welch) : la cage empêche-t-elle d'exploiter le signal ?
    cmp_rows = []
    for split in ("val", "test"):
        df, _ = _load(split)
        for ic in ICS + EXT_ICS:
            base = df[df.config == method_name("PPO BASE", ic)].Sharpe.to_numpy()
            for other in ("PPO LOOSE", "BPTT-MLP"):
                x = df[df.config == method_name(other, ic)].Sharpe.to_numpy()
                if len(x) > 1 and len(base) > 1:
                    cmp_rows.append({"split": split, "IC": ic, "comparaison": f"{other} - PPO BASE",
                                     "écart Sharpe": x.mean() - base.mean(),
                                     "p Welch": stats.ttest_ind(x, base, equal_var=False).pvalue})
    cmp = pd.DataFrame(cmp_rows)
    if len(cmp):
        cmp["p Welch (Holm)"] = cmp.groupby("split")["p Welch"].transform(lambda p: _holm(p.to_numpy()))
        cmp.round(4).to_csv(OUT / "loose_bptt_vs_base.csv", index=False)
        print(f"\n=== à IC égal, vs PPO BASE ===\n{cmp.round(4).to_string(index=False)}")

    # IC minimal exploitable net de frais : interpolation linéaire du passage à gain > 0, et plus petit IC testé
    # dont le gain est positif ET significatif face au marché (Memmel, Holm < 0,05)
    thr = []
    for (split, method), d in t.groupby(["split", "méthode"]):
        d = d.sort_values("IC")
        x, y = d.IC.to_numpy(), d["gain vs 1/N"].to_numpy()
        cross = np.nan
        for j in range(1, len(x)):
            if y[j - 1] <= 0 < y[j]:
                cross = x[j - 1] + (x[j] - x[j - 1]) * (-y[j - 1]) / (y[j] - y[j - 1])
        sig = d[(d["gain vs 1/N"] > 0) & (d["Memmel p (Holm)"] < 0.05)].IC
        own = d[(d["Δ Sharpe vs IC=0"] > 0) & (d["Memmel p vs IC=0 (Holm)"] < 0.05)].IC
        thr.append({"split": split, "méthode": method, "IC seuil (gain vs 1/N passe > 0, interp.)": cross,
                    "plus petit IC battant 1/N (Memmel-Holm < 5 %)": sig.min() if len(sig) else np.nan,
                    "plus petit IC exploité vs IC=0 (Memmel-Holm < 5 %)": own.min() if len(own) else np.nan})
    thr = pd.DataFrame(thr)
    thr.to_csv(OUT / "ic_threshold.csv", index=False)
    print(f"\n=== IC minimal exploitable (net de 10 bps) ===\n{thr.round(3).to_string(index=False)}")

    colors = {"PPO BASE": "tab:blue", "PPO LOOSE": "tab:green", "BPTT-MLP": "tab:purple",
              "Règle tilt signal": "tab:gray"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, split in zip(axes, ("val", "test")):
        d = t[t.split == split]
        for method, g in d.groupby("méthode"):
            g = g.sort_values("IC")
            ci = 1.96 * g["Sharpe (std)"] / np.sqrt(g["n seeds"])
            ax.errorbar(g.IC, g["gain vs 1/N"], yerr=ci, marker="o", capsize=3, label=method,
                        color=colors.get(method), ls="--" if method.startswith("Règle") else "-")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"{split} ({'2019–2021' if split == 'val' else '2022–2026'})")
        ax.set_xlabel("IC du signal synthétique (rendement Open→Open à 5 j)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Gain de Sharpe vs 1/N (net de 10 bps)")
    axes[1].legend()
    fig.suptitle("Exp. 11 — contrôle positif : gain de Sharpe sur 1/N en fonction de l'IC (moyenne ± IC95 % des seeds)")
    fig.tight_layout()
    fig.savefig(OUT / "sharpe_gain_vs_ic.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Exp. 11 : contrôle positif avec signal synthétique d'IC contrôlé")
    ap.add_argument("--stage", choices=("ppo", "bptt", "rule", "all"), default="all")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--n-jobs", type=int, default=default_jobs())
    ap.add_argument("--ext", action="store_true", help="IC élevés (EXT_ICS) dans results/exp11_synthetic_ic/ic_ext")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.report_only:
        if a.stage in ("ppo", "all"):
            run_configs(f"{EXP}/ic_ext" if a.ext else EXP, ppo_configs(EXT_ICS if a.ext else ICS), a.seeds,
                        ("val", "test"), a.n_jobs, fee=FEE)
        if a.stage in ("bptt", "all"):
            run_bptt(a.seeds, a.n_jobs, *((EXT_ICS, EXT) if a.ext else (ICS, OUT)))
        if a.stage in ("rule", "all"):
            run_rule()
    report()
