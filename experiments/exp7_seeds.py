"""Exp. 7 : les ablations de la Phase 2 (Exp. 3 à 5) refaites avec 30 seeds au lieu de 5.

En Phase 2, tous les écarts étaient « à environ un écart-type, non concluant ». Avec 30 seeds, on peut trancher :
chaque config est comparée à la config retenue (BASE) par Welch, Mann-Whitney et IC bootstrap, avec une
correction de Holm (8 comparaisons). Validation uniquement, comme le protocole d'origine (le test reste réservé à
l'évaluation finale : `final_test --seeds 30`). Le walk-forward 30 seeds passe par
`exp6_robustness --part b --seeds 30 --out exp7_seeds/walkforward`, résumé ici par `--report-only`.

Usage : python -m experiments.exp7_seeds [--seeds 30] [--n-jobs 18] [--report-only]
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats

from experiments import exp3_algos, exp4_architectures, exp5_hybrid
from experiments.runner import RESULTS, load_ds, run_configs, significance, summarize

EXP = "exp7_seeds"
OUT = RESULTS / EXP
REF = "PPO-MLP (BASE)"
# configs distinctes des Exp. 3 à 5 : BASE y apparaît trois fois, le LSTM deux fois
CONFIGS = {REF: exp3_algos.CONFIGS["PPO"],
           **{k: v for k, v in exp3_algos.CONFIGS.items() if k != "PPO"},
           **{k: v for k, v in exp4_architectures.CONFIGS.items() if k not in ("MLP (window=1)", "LSTM (RecurrentPPO)")},
           **{k: v for k, v in exp5_hybrid.CONFIGS.items() if k != "PPO end-to-end"}}


def walkforward_report():
    """Par année : agent (moyenne des seeds) vs 1/N, part des seeds au-dessus, t-test des seeds contre la valeur 1/N."""
    df = pd.read_csv(OUT / "walkforward" / "walkforward_metrics.csv")
    rows = []
    for y, d in df.groupby("year"):
        a, ew = d[d.config == "agent"].Sharpe.to_numpy(), d[d.config == "1/N mensuel"].Sharpe.iloc[0]
        rows.append({"année": y, "agent (moy.)": a.mean(), "agent (std)": a.std(ddof=1), "1/N": ew,
                     "écart": a.mean() - ew, "% seeds > 1/N": 100 * (a > ew).mean(),
                     "p (t-test vs 1/N)": stats.ttest_1samp(a, ew).pvalue})
    return pd.DataFrame(rows).round(3)


def report():
    df = pd.read_csv(OUT / "metrics_val.csv")
    summarize(df).to_csv(OUT / "summary_val.csv")
    sig = significance(df[df.seed >= 0], CONFIGS, REF)
    sig.to_csv(OUT / "significance_val.csv", index=False)
    print(f"\n=== {EXP} / val : {df[df.seed >= 0].seed.nunique()} seeds ===\n{summarize(df).to_string()}")
    print(f"\n=== tests vs « {REF} » ===\n{sig.to_string(index=False)}")
    if (OUT / "walkforward" / "walkforward_metrics.csv").exists():
        wf = walkforward_report()
        wf.to_csv(OUT / "walkforward_vs_1n.csv", index=False)
        print(f"\n=== walk-forward vs 1/N ===\n{wf.to_string(index=False)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if not a.report_only:
        load_ds("src.models.forecast:augment")  # remplit le cache OOF avant les workers (comme l'Exp. 5)
        run_configs(EXP, CONFIGS, seeds=a.seeds, splits=("val",), n_jobs=a.n_jobs)
    report()
