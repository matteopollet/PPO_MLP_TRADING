"""Évaluation finale : config retenue (BASE) sur val ET test (le test n'est touché qu'ici et dans l'Exp. 6),
5 seeds, vs toutes les baselines. Produit les figures et tableaux de la présentation.

Usage : python -m experiments.final_test [--seeds N] [--plots-only]   (N != 5 -> experiments/results/final_<N>seeds)
"""
import sys

import numpy as np
import pandas as pd

from experiments.best_config import BASE
from experiments.runner import RESULTS, load_ds, run_configs, summarize
from src.eval.metrics import deflated_sharpe_ratio
from src.eval.plots import plot_results, plot_weights

NAME = "PPO-MLP (config retenue)"
SEEDS = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 5
EXP = "final" if SEEDS == 5 else f"final_{SEEDS}seeds"
OUT = RESULTS / EXP


def trials_on_val():
    """Configs essayées sur la validation avant de choisir BASE (Exp. 2, tours 1 et 2) : nombre et variance
    de leurs Sharpe journaliers, pour le Deflated Sharpe Ratio."""
    df = pd.concat([pd.read_csv(RESULTS / e / "metrics_val.csv") for e in ("exp2_rewards", "exp2_rewards_round2")])
    sr = df[df.seed >= 0].groupby("config").Sharpe.mean() / np.sqrt(252)
    return len(sr), float(sr.var())


def report(split, ds):
    df = pd.read_csv(OUT / f"metrics_{split}.csv")
    curves = np.load(OUT / f"curves_{split}.npz")
    t = curves["t"]
    dates = ds["dates"][t]
    agent = [curves[k] for k in curves.files if k.startswith(NAME)]
    plot = {k.split("|")[0]: curves[k] for k in curves.files if k.endswith("|base") and not k.startswith("Cash")}
    plot[f"{NAME} (médiane {len(agent)} seeds)"] = np.median(agent, axis=0)
    plot_results(plot, dates).savefig(OUT / f"equity_drawdown_{split}.png", dpi=130, bbox_inches="tight")

    # DSR : Sharpe journalier de chaque seed corrigé du nombre d'essais sur la validation
    excess = lambda v: np.diff(v) / v[:-1] - ds["rf"][t[:-1]]
    n_trials, sr_var = trials_on_val()
    dsr = [deflated_sharpe_ratio(excess(v), n_trials, sr_var) for v in agent]
    table = summarize(df)
    table.to_csv(OUT / f"summary_{split}.csv")
    print(f"\n=== Final / {split} ===\n{table.to_string()}")
    print(f"DSR agent (moy. seeds, {n_trials} essais) : {np.mean(dsr):.3f}")
    return dates


def weights_figure(ds, split="test"):
    """Poids de la seed 0 rejoués depuis son checkpoint (les npz ne stockent que les valeurs)."""
    from stable_baselines3 import PPO
    from experiments.runner import CKPT, eval_kwargs
    from src.train import make_env, run_agent
    model = PPO.load(CKPT / EXP / f"{NAME}_s0")
    o = run_agent(model, make_env(ds, split, **eval_kwargs(BASE)))
    dates = ds["dates"][o["t"]]
    plot_weights(o["weights"], dates, ["Cash"] + ds["tickers"]).savefig(
        OUT / f"weights_seed0_{split}.png", dpi=130, bbox_inches="tight")
    # distance moyenne au 1/N (L1 sur les actifs) : l'agent s'écarte-t-il vraiment de l'équipondéré ?
    w = o["weights"][1:, 1:]
    print(f"Distance L1 moyenne au 1/N ({split}) : {np.abs(w - 1 / w.shape[1]).sum(1).mean():.3f}, "
          f"poids cash moyen : {o['weights'][1:, 0].mean():.3f}")


if __name__ == "__main__":
    if "--plots-only" not in sys.argv:
        run_configs(EXP, {NAME: BASE}, seeds=SEEDS, splits=("val", "test"))
    ds = load_ds()
    for split in ("val", "test"):
        report(split, ds)
    weights_figure(ds)
