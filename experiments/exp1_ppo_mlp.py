"""Exp. 1 : PPO-MLP multi-seeds vs 6 baselines, test hors-échantillon 2022->fin.

Usage : python -m experiments.exp1_ppo_mlp --seeds 5 --timesteps 200000
Sorties : experiments/results/exp1_metrics.csv + figures PNG.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dataset import build_dataset
from src.eval.baselines import BASELINES, run_policy
from src.eval.metrics import compute_metrics
from src.eval.plots import plot_results, plot_weights
from src.train import make_env, run_agent, train_ppo

OUT = Path(__file__).parent / "results"


def evaluate(out, ds):
    return compute_metrics(out["values"], ds["rf"][out["t"]], out["turnover"])


def main(seeds=5, timesteps=200_000, split="test", reward="log", dd_lambda=0.0):
    OUT.mkdir(exist_ok=True)
    ds = build_dataset()
    rows, curves, agents = [], {}, []
    for name, factory in BASELINES.items():
        out = run_policy(make_env(ds, split), factory(ds["close"], ds["tickers"]))
        rows.append({"strategy": name, "seed": None, **evaluate(out, ds)})
        curves[name] = out["values"]
    for seed in range(seeds):
        model = train_ppo(ds, seed=seed, timesteps=timesteps, reward=reward, dd_lambda=dd_lambda)
        out = run_agent(model, make_env(ds, split))
        rows.append({"strategy": "PPO-MLP", "seed": seed, **evaluate(out, ds)})
        agents.append(out)
        print(f"seed {seed}: Sharpe {rows[-1]['Sharpe']:.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"exp1_{split}_metrics.csv", index=False)

    # moyenne ± écart-type sur les seeds pour l'agent
    summary = df.groupby("strategy").agg(["mean", "std"]).drop(columns="seed")
    print(summary.xs("mean", axis=1, level=1).round(3).to_string())

    dates = ds["dates"][agents[0]["t"]]
    curves["PPO-MLP (médiane seeds)"] = np.median([a["values"] for a in agents], axis=0)
    plot_results(curves, dates).savefig(OUT / f"exp1_{split}_equity.png", dpi=120, bbox_inches="tight")
    plot_weights(agents[0]["weights"], dates, ["Cash"] + ds["tickers"]).savefig(
        OUT / f"exp1_{split}_weights_seed0.png", dpi=120, bbox_inches="tight")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--reward", default="log", choices=["log", "log_dd"])
    p.add_argument("--dd-lambda", type=float, default=0.0)
    a = p.parse_args()
    main(a.seeds, a.timesteps, a.split, a.reward, a.dd_lambda)
