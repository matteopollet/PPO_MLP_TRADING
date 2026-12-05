"""Runner commun aux expériences : configs x seeds en parallèle (1 process par run, torch mono-thread).

cfg = dict(algo="PPO", timesteps=200_000, env_kwargs={...}, policy_kwargs={...}, algo_kwargs={...},
           features="module:fonction",  # features : transformation optionnelle ds -> ds (ex. Exp. 5)
           universe="etf")              # univers d'actifs (src.data.dataset.UNIVERSES), "stocks" pour l'Exp. 6c
Sorties dans experiments/results/<exp>/ : metrics_<split>.csv (une ligne par run + baselines),
curves_<split>.npz (valeurs de portefeuille), manifest.json (commit, configs, seeds, hash des données),
checkpoints/<exp>/<config>_s<seed>.zip + <config>_s<seed>.json (manifeste du run : code, config, seed, données, métriques).
"""
import importlib
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from src.manifest import write_manifest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
CKPT = ROOT / "checkpoints"
EVAL_KEYS = ("fee", "tau", "trade_band", "window")  # options de l'env qui changent l'exécution (pas la récompense)


def default_jobs():
    """Nombre de workers : cœurs disponibles - 2. Dans un conteneur, os.cpu_count() donne les cœurs de l'hôte
    (96 sur le serveur de l'école) alors que le quota cgroup en autorise 18 : on lit donc cpu.max s'il existe."""
    n = os.cpu_count() or 2
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    return max(1, n - 2)


def load_ds(features=None, universe="etf"):
    from src.data.dataset import build_dataset
    ds = build_dataset(universe=universe)
    if features:
        mod, fn = features.split(":")
        ds = getattr(importlib.import_module(mod), fn)(ds)
    return ds


def eval_kwargs(cfg):
    return {k: v for k, v in cfg.get("env_kwargs", {}).items() if k in EVAL_KEYS}


def _init():
    import torch
    torch.set_num_threads(1)


def _job(exp, name, cfg, seed, splits):
    from src.eval.metrics import compute_metrics
    from src.train import make_env, run_agent, train_agent
    ds = load_ds(cfg.get("features"), cfg.get("universe", "etf"))
    model = train_agent(ds, cfg.get("algo", "PPO"), seed, cfg.get("timesteps", 200_000), cfg.get("env_kwargs"),
                        cfg.get("policy_kwargs"), cfg.get("algo_kwargs"))
    (CKPT / exp).mkdir(parents=True, exist_ok=True)
    model.save(CKPT / exp / f"{name}_s{seed}")
    out = {}
    for split in splits:
        o = run_agent(model, make_env(ds, split, **eval_kwargs(cfg)))
        m = compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])
        out[split] = ({"config": name, "seed": seed, **m}, o)
    write_manifest(CKPT / exp / f"{name}_s{seed}.json", exp=str(exp), config_name=name, seed=seed, config=cfg,
                   timesteps=cfg.get("timesteps", 200_000), metrics={s: out[s][0] for s in splits})
    return out


def baseline_rows(splits, fee=0.001, universe="etf"):
    """splits : noms de SPLITS ou périodes (date_debut, date_fin) (walk-forward).
    Les baselines qui exigent un ticker absent de l'univers (SPY, TLT) sont ignorées."""
    from src.eval.baselines import BASELINES, RANDOM_NAME, run_policy, run_random_baseline
    from src.eval.metrics import compute_metrics
    from src.train import make_env
    ds = load_ds(universe=universe)
    res = {s: ([], {}) for s in splits}
    for split in splits:
        env_fn = lambda: make_env(ds, *((None, split) if isinstance(split, tuple) else (split,)), fee=fee)
        for name, factory in BASELINES.items():
            try:
                fn = factory(ds["close"], ds["tickers"])
            except ValueError:  # tickers.index(...) : actif absent de l'univers
                continue
            o = run_policy(env_fn(), fn)
            res[split][0].append({"config": name, "seed": -1, **compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])})
            res[split][1][name] = o
        m, o = run_random_baseline(env_fn)
        res[split][0].append({"config": RANDOM_NAME, "seed": -1, **m})
        res[split][1][RANDOM_NAME] = o
    return res


def run_configs(exp, configs, seeds=5, splits=("val",), n_jobs=None, baselines=True, fee=0.001, universe="etf"):
    """fee : frais appliqués aux baselines (ceux des agents viennent de cfg["env_kwargs"]).
    exp peut être un chemin absolu (sorties et checkpoints y sont alors écrits)."""
    out_dir = RESULTS / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    n_jobs = n_jobs or default_jobs()
    jobs = [(exp, n, c, s, splits) for n, c in configs.items() for s in range(seeds)]
    write_manifest(out_dir / "manifest.json", exp=str(exp), configs=configs, seeds=list(range(seeds)),
                   splits=list(splits), n_jobs=n_jobs, fee=fee, universe=universe)
    with ProcessPoolExecutor(n_jobs, mp_context=get_context("spawn"), initializer=_init) as pool:
        results = list(pool.map(_job, *zip(*jobs)))
    base = baseline_rows(splits, fee, universe) if baselines else {s: ([], {}) for s in splits}
    frames = {}
    for split in splits:
        rows = base[split][0] + [r[split][0] for r in results]
        curves = {f"{r[split][0]['config']}|s{r[split][0]['seed']}": r[split][1]["values"] for r in results}
        curves.update({f"{n}|base": o["values"] for n, o in base[split][1].items()})
        t = results[0][split][1]["t"]
        np.savez_compressed(out_dir / f"curves_{split}.npz", t=t, **curves)
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"metrics_{split}.csv", index=False)
        frames[split] = df
        print(f"\n=== {exp} / {split} ===\n{summarize(df).to_string()}")
    return frames


def summarize(df, cols=("Sharpe", "Sortino", "Calmar", "CAGR", "Max Drawdown", "Turnover (ann.)")):
    """Moyenne ± écart-type par config sur les seeds (baselines : seed = -1, une seule ligne)."""
    g = df.groupby("config")[list(cols)]
    mean, std = g.mean(), g.std().fillna(0)
    out = mean.round(3).astype(str) + " ± " + std.round(3).astype(str)
    return out.loc[mean["Sharpe"].sort_values(ascending=False).index]


def significance(df, configs, ref_name):
    """Chaque config vs la référence sur le Sharpe des seeds : écart, IC 95 % bootstrap, p-values."""
    from scipy import stats
    rng = np.random.default_rng(0)
    ref = df[df.config == ref_name].Sharpe.to_numpy()
    rows = []
    for name in configs:
        if name == ref_name:
            continue
        x = df[df.config == name].Sharpe.to_numpy()
        boot = [rng.choice(x, len(x)).mean() - rng.choice(ref, len(ref)).mean() for _ in range(10_000)]
        rows.append({"config": name, "écart Sharpe": x.mean() - ref.mean(),
                     "IC95 bas": np.percentile(boot, 2.5), "IC95 haut": np.percentile(boot, 97.5),
                     "p Welch": stats.ttest_ind(x, ref, equal_var=False).pvalue,
                     "p Mann-Whitney": stats.mannwhitneyu(x, ref).pvalue})
    out = pd.DataFrame(rows)
    # Holm : plusieurs configs testées contre la même référence -> contrôle du risque de faux positif global
    out["p Welch (Holm)"] = _holm(out["p Welch"])
    return out.round(4)


def _holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]).clip(max=1)
    return adj[np.argsort(order)]
