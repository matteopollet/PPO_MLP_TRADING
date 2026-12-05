"""Exp. 8 : recherche aléatoire d'hyperparamètres (Bergstra & Bengio 2012), sans toucher au test.

1. search : N configs tirées au hasard (+ BASE comme repère). Chaque config est entraînée en walk-forward sur 2019,
   2020 et 2021 (fenêtre expansive depuis 2011, réentraînée chaque année, 2 seeds). Objectif = Sharpe moyen sur ces
   6 évaluations, soit la même période que la validation de la Phase 2, mais avec réentraînement annuel.
2. final : la meilleure config est entraînée comme BASE (train 2011-2018) et évaluée sur val + test avec 30 seeds,
   contre BASE dans les mêmes conditions. Le DSR du test est corrigé de tous les essais faits avant de regarder le
   test : les 16 de l'Exp. 2 plus les N d'ici.

Usage : python -m experiments.exp8_hpo [--stage search|final|all] [--trials 60] [--n-jobs 18] [--report-only]
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy import stats

from experiments.best_config import BASE, variant
from experiments.exp6_robustness import _wf_job
from experiments.runner import RESULTS, _init, default_jobs, load_ds, run_configs, significance, summarize

EXP = "exp8_hpo"
OUT = RESULTS / EXP
FOLDS = (2019, 2020, 2021)
SEEDS_PER_FOLD = 2


def sample(rng):
    """Une config tirée au hasard ; mêmes clés que BASE (variant fusionne env_kwargs / policy_kwargs)."""
    w = int(rng.choice([64, 128, 256]))
    return variant(
        timesteps=int(rng.choice([100_000, 200_000, 400_000])),
        env_kwargs=dict(tau=float(np.exp(rng.uniform(np.log(0.5), np.log(5)))), trade_band=float(rng.uniform(0, 0.3)),
                        turnover_penalty=float(rng.choice([0.0, 0.001, 0.005, 0.01]))),
        policy_kwargs=dict(net_arch=[w, w], log_std_init=float(rng.uniform(-2, 0))),
        algo_kwargs=dict(learning_rate=float(10 ** rng.uniform(-5, -3)), gamma=float(rng.choice([0.9, 0.95, 0.99, 0.995])),
                         n_steps=int(rng.choice([256, 512, 1024, 2048])), batch_size=256,
                         n_epochs=int(rng.choice([5, 10, 20])), clip_range=float(rng.choice([0.1, 0.2, 0.3])),
                         ent_coef=float(rng.choice([0.0, 0.001, 0.01]))))


def flat(cfg):
    """Hyperparamètres d'une config à plat (une ligne du tableau des essais)."""
    pk = cfg["policy_kwargs"]
    return {"timesteps": cfg["timesteps"], **cfg["env_kwargs"], "width": pk["net_arch"][0],
            "log_std_init": pk["log_std_init"], **cfg.get("algo_kwargs", {})}


def search(n_trials, n_jobs, seed=0):
    rng = np.random.default_rng(seed)
    configs = {"BASE": BASE, **{f"t{i:03d}": sample(rng) for i in range(n_trials)}}
    jobs = [(c, y, s) for c in configs.values() for y in FOLDS for s in range(SEEDS_PER_FOLD)]
    with ProcessPoolExecutor(n_jobs or default_jobs(), mp_context=get_context("spawn"), initializer=_init) as pool:
        res = [r for r, _ in pool.map(_wf_job, *zip(*jobs))]
    k = len(FOLDS) * SEEDS_PER_FOLD
    rows = []
    for i, (name, cfg) in enumerate(configs.items()):
        sh = np.array([r["Sharpe"] for r in res[i * k:(i + 1) * k]])
        to = np.array([r["Turnover (ann.)"] for r in res[i * k:(i + 1) * k]])
        rows.append({"trial": name, "objectif (Sharpe moy.)": sh.mean(), "std": sh.std(ddof=1),
                     **{f"Sharpe {y}": sh[j * SEEDS_PER_FOLD:(j + 1) * SEEDS_PER_FOLD].mean() for j, y in enumerate(FOLDS)},
                     "turnover": to.mean(), **flat(cfg)})
    df = pd.DataFrame(rows).sort_values("objectif (Sharpe moy.)", ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "trials.csv", index=False)
    (OUT / "configs.json").write_text(json.dumps({n: {k: v for k, v in c.items()} for n, c in configs.items()}, indent=1))
    return df


def best_config():
    df = pd.read_csv(OUT / "trials.csv")
    name = df[df.trial != "BASE"].iloc[0].trial
    return name, json.loads((OUT / "configs.json").read_text())[name]


def final(n_jobs, seeds=30):
    name, cfg = best_config()
    run_configs(f"{EXP}/final", {"BASE": BASE, f"HPO ({name})": cfg}, seeds=seeds, splits=("val", "test"), n_jobs=n_jobs)


def importance(df):
    """Corrélation de rang entre chaque hyperparamètre et l'objectif sur les essais aléatoires."""
    d = df[df.trial != "BASE"]
    params = [c for c in flat(BASE) | flat(sample(np.random.default_rng(0))) if c in d and d[c].nunique() > 1]
    rows = [{"hyperparamètre": p, "rho Spearman": stats.spearmanr(d[p], d["objectif (Sharpe moy.)"]).statistic,
             "p": stats.spearmanr(d[p], d["objectif (Sharpe moy.)"]).pvalue} for p in params]
    return pd.DataFrame(rows).sort_values("rho Spearman", key=abs, ascending=False).round(3)


def report():
    from experiments.final_test import trials_on_val
    from src.eval.metrics import deflated_sharpe_ratio
    df = pd.read_csv(OUT / "trials.csv")
    imp = importance(df)
    imp.to_csv(OUT / "importance.csv", index=False)
    rank = int(np.where(df.trial == "BASE")[0][0]) + 1
    print(f"\n=== {EXP} : {len(df) - 1} essais, BASE classée {rank}e ===\n{df.head(10).round(3).to_string(index=False)}")
    print(f"\n=== importance (rang) ===\n{imp.to_string(index=False)}")
    if not (OUT / "final" / "metrics_test.csv").exists():
        return
    ds = load_ds()
    n2, var2 = trials_on_val()
    obj = df[df.trial != "BASE"]["objectif (Sharpe moy.)"] / np.sqrt(252)
    n_trials = n2 + len(obj)
    sr_var = (var2 * (n2 - 1) + obj.var() * (len(obj) - 1)) / (n_trials - 2)  # variance poolée des deux familles
    for split in ("val", "test"):
        m = pd.read_csv(OUT / "final" / f"metrics_{split}.csv")
        names = list(m[m.seed >= 0].config.unique())
        sig = significance(m[m.seed >= 0], names, "BASE")
        summarize(m).to_csv(OUT / "final" / f"summary_{split}.csv")
        sig.to_csv(OUT / "final" / f"significance_{split}.csv", index=False)
        curves = np.load(OUT / "final" / f"curves_{split}.npz")
        t = curves["t"]
        excess = lambda v: np.diff(v) / v[:-1] - ds["rf"][t[:-1]]
        dsr = {n: np.mean([deflated_sharpe_ratio(excess(curves[k]), n_trials, sr_var)
                           for k in curves.files if k.startswith(n + "|s")]) for n in names}
        print(f"\n=== final / {split} ===\n{summarize(m).to_string()}\n{sig.to_string(index=False)}")
        print(f"DSR moyen ({n_trials} essais) : " + ", ".join(f"{n} {v:.3f}" for n, v in dsr.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("search", "final", "all"), default="all")
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if not a.report_only:
        if a.stage in ("search", "all"):
            search(a.trials, a.n_jobs)
        if a.stage in ("final", "all"):
            final(a.n_jobs)
    report()
