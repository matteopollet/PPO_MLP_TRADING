"""Exp. 6 : robustesse de la config BASE (best_config).
(a) sensibilité aux frais 0 / 5 / 10 / 25 bps (val + test) ; (b) walk-forward annuel en fenêtre expansive 2019-2026.

Usage : python -m experiments.exp6_robustness --part all [--seeds 5] [--timesteps 200000] [--out DIR]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.best_config import BASE, variant
from experiments.runner import RESULTS, _init, baseline_rows, default_jobs, eval_kwargs, load_ds, run_configs, summarize
from src.manifest import write_manifest

FEES = [0.0, 0.0005, 0.001, 0.0025]
YEARS = range(2019, 2027)
TRAIN_START = "2011-01-01"


def part_a(out, seeds, timesteps, n_jobs):
    splits = ("val", "test")
    # tous les (frais, seed) dans un seul pool ; baselines recalculées ensuite à chaque niveau de frais
    configs = {f"fee{fee * 1e4:g}bps": variant(env_kwargs=dict(fee=fee), timesteps=timesteps) for fee in FEES}
    res = run_configs(str(out / "fees"), configs, seeds, splits, n_jobs, baselines=False)
    frames = [df.assign(fee=df["config"].str[3:-3].astype(float) / 1e4, config="agent", split=sp) for sp, df in res.items()]
    for fee in FEES:
        base = baseline_rows(splits, fee=fee)
        frames += [pd.DataFrame(base[sp][0]).assign(fee=fee, split=sp) for sp in splits]
    df = pd.concat(frames, ignore_index=True)
    print(f"\n=== exp6 frais ===\n{df.pivot_table('Sharpe', ['split', 'config'], 'fee').round(3).to_string()}")
    df.to_csv(RESULTS / out / "fees.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (split, d) in zip(axes, df.groupby("split")):
        g = d.groupby(["config", "fee"])["Sharpe"].agg(["mean", "std"]).reset_index()
        for name, s in g.groupby("config"):
            bps = s["fee"] * 1e4
            if name == "agent":
                ax.errorbar(bps, s["mean"], s["std"].fillna(0), lw=2.5, marker="o", capsize=4, color="k", label="Agent (moy. ± std)")
            else:
                ax.plot(bps, s["mean"], marker=".", lw=1, alpha=0.8, label=name)
        ax.set(title=split, xlabel="Frais (bps)", ylabel="Sharpe")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / out / "fees_sharpe.png", dpi=120)
    return df


def _wf_job(cfg, year, seed):
    from src.eval.metrics import compute_metrics
    from src.train import make_env, run_agent, train_agent
    ds = load_ds(cfg.get("features"))
    model = train_agent(ds, cfg.get("algo", "PPO"), seed, cfg.get("timesteps", 200_000), cfg.get("env_kwargs"),
                        cfg.get("policy_kwargs"), cfg.get("algo_kwargs"), train_period=(TRAIN_START, f"{year - 1}-12-31"))
    o = run_agent(model, make_env(ds, None, period=(f"{year}-01-01", f"{year}-12-31"), **eval_kwargs(cfg)))
    return {"year": year, "config": "agent", "seed": seed, **compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])}, o


def _chain(curves):
    """Enchaîne des courbes annuelles partant de 1 (le pas entre la dernière clôture de Y-1 et la première de Y
    n'est couvert par aucune évaluation : même trou d'un jour par an pour l'agent et les baselines)."""
    out, v0 = [], 1.0
    for v in curves:
        out.append(v0 * v)
        v0 = out[-1][-1]
    return np.concatenate(out)


def part_b(out, seeds, timesteps, n_jobs):
    cfg = variant(timesteps=timesteps)
    jobs = [(cfg, y, s) for y in YEARS for s in range(seeds)]
    write_manifest(RESULTS / out / "manifest.json", exp=str(out), part="b_walkforward", config=cfg, seeds=list(range(seeds)),
                   years=list(YEARS), train_start=TRAIN_START, n_jobs=n_jobs)
    with ProcessPoolExecutor(n_jobs, mp_context=get_context("spawn"), initializer=_init) as pool:
        results = list(pool.map(_wf_job, *zip(*jobs)))
    periods = [(f"{y}-01-01", f"{y}-12-31") for y in YEARS]
    base = baseline_rows(periods, fee=eval_kwargs(cfg).get("fee", 0.001))

    rows = [r for r, _ in results] + [{"year": int(p[0][:4]), **r} for p in periods for r in base[p][0]]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / out / "walkforward_metrics.csv", index=False)
    summ = pd.concat({y: summarize(d) for y, d in df.groupby("year")}, names=["year", "config"])
    summ.to_csv(RESULTS / out / "walkforward_summary.csv")
    print(f"\n=== exp6 walk-forward ===\n{summ.to_string()}")

    ds = load_ds()
    t = np.concatenate([o["t"] for r, o in results if r["seed"] == 0])  # années dans l'ordre de YEARS
    curves = {"Agent (médiane seeds)": np.median(
        [_chain([o["values"] for r, o in results if r["seed"] == s]) for s in range(seeds)], axis=0)}
    curves.update({n: _chain([base[p][1][n]["values"] for p in periods]) for n in base[periods[0]][1]})
    pd.DataFrame(curves, index=pd.Index(ds["dates"][t], name="date")).to_csv(RESULTS / out / "walkforward_curves.csv")

    from src.eval.plots import plot_results
    plot_results(curves, ds["dates"][t]).savefig(RESULTS / out / "walkforward_equity.png", dpi=120)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("a", "b", "all"), default="all")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--timesteps", type=int, default=BASE.get("timesteps", 200_000))
    ap.add_argument("--n-jobs", type=int, default=default_jobs())
    ap.add_argument("--out", default="exp6_robustness", help="relatif à experiments/results/ ou absolu")
    a = ap.parse_args()
    out = Path(a.out)
    (RESULTS / out).mkdir(parents=True, exist_ok=True)
    if a.part in ("a", "all"):
        part_a(out, a.seeds, a.timesteps, a.n_jobs)
    if a.part in ("b", "all"):
        part_b(out, a.seeds, a.timesteps, a.n_jobs)
