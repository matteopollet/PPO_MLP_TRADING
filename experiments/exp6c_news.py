"""Exp. 6c : les news (sentiment FinBERT sur FNSPID) apportent-elles un gain significatif ?

Univers : 10 grandes actions US (STOCKS). Même config PPO que la Phase 2 (BASE), seules les entrées changent :
  - Marché seul                 : features de prix + macro (comme la Phase 2)
  - Marché + news               : + 3 features news par actif (sentiment décroissant, volume, has_news)
  - Marché + news périmées      : placebo, mêmes features décalées d'un an (même distribution, info inutile)
  - Fusion gated marché / news  : mêmes entrées que « Marché + news », encodeur GMU au lieu du MLP
Beaucoup de seeds (30 par défaut, serveur 96 cœurs) pour tester les écarts (Welch + Mann-Whitney).
Avant le RL : IC de Spearman du sentiment vs rendements futurs (le signal existe-t-il ?).

Usage : python -m experiments.exp6c_news [--seeds 30] [--timesteps 200000] [--n-jobs N] [--report-only]
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats

from experiments.best_config import variant
from experiments.runner import RESULTS, load_ds, run_configs, summarize
from src.models.extractors import GatedFusionExtractor

EXP = "exp6c_news"
OUT = RESULTS / EXP
REF = "Marché seul"
N_MARKET = 10 * 7 + 4  # features marché de build_dataset (10 actifs x 7 + 4 globales)

CONFIGS = {
    REF: variant(universe="stocks"),
    "Marché + news": variant(universe="stocks", features="src.data.news:augment"),
    "Marché + news périmées (placebo)": variant(universe="stocks", features="src.data.news:augment_stale"),
    "Fusion gated marché / news": variant(
        universe="stocks", features="src.data.news:augment",
        policy_kwargs=dict(features_extractor_class=GatedFusionExtractor,
                           features_extractor_kwargs=dict(n_market=N_MARKET, n_news=30))),
}


def information_coefficient():
    """IC de Spearman en coupe transverse (par jour, sur les 10 actions) du sentiment news en t vs le
    rendement Open[t+1] -> Open[t+1+h], moyenné par split. Un IC ~ 0 = pas de signal exploitable."""
    from src.train import SPLITS
    ds = load_ds("src.data.news:augment", "stocks")
    names = ds["feature_names"]
    sent = ds["features"][:, [names.index(f"{t}_news_sent") for t in ds["tickers"]]]
    has = ds["features"][:, [names.index(f"{t}_news_has") for t in ds["tickers"]]]
    lo = np.log(ds["open"])
    rows = []
    for h in (1, 5, 20):
        fwd = np.full_like(lo, np.nan)
        fwd[:-1 - h] = lo[1 + h:] - lo[1:-h]  # exécution à l'ouverture suivante (comme l'env)
        for split, (a, b) in SPLITS.items():
            m = (ds["dates"] >= a) & (ds["dates"] <= b) & np.isfinite(fwd).all(1)
            ics = [stats.spearmanr(sent[t], fwd[t]).statistic for t in np.where(m)[0] if np.ptp(sent[t]) > 0]
            ics = np.asarray(ics, float)
            ics = ics[np.isfinite(ics)]
            # horizons qui se chevauchent -> IC journaliers autocorrélés : t-stat sur 1 jour sur h seulement
            sub = ics[::h]
            rows.append({"horizon (j)": h, "split": split, "IC moyen": ics.mean(),
                         "t-stat (non chevauchant)": sub.mean() / sub.std(ddof=1) * np.sqrt(len(sub)),
                         "jours": len(ics),
                         "% actifs avec news du jour": 100 * has[m].mean()})
    return pd.DataFrame(rows).round(4)


def significance(df):
    """Chaque config vs « Marché seul » sur le Sharpe des seeds : écart, IC 95 % bootstrap, p-values."""
    rng = np.random.default_rng(0)
    ref = df[df.config == REF].Sharpe.to_numpy()
    rows = []
    for name in CONFIGS:
        if name == REF:
            continue
        x = df[df.config == name].Sharpe.to_numpy()
        boot = [rng.choice(x, len(x)).mean() - rng.choice(ref, len(ref)).mean() for _ in range(10_000)]
        rows.append({"config": name, "écart Sharpe": x.mean() - ref.mean(),
                     "IC95 bas": np.percentile(boot, 2.5), "IC95 haut": np.percentile(boot, 97.5),
                     "p Welch": stats.ttest_ind(x, ref, equal_var=False).pvalue,
                     "p Mann-Whitney": stats.mannwhitneyu(x, ref).pvalue})
    return pd.DataFrame(rows).round(4)


def figures(split, ds):
    import matplotlib.pyplot as plt
    from src.eval.plots import plot_results
    df = pd.read_csv(OUT / f"metrics_{split}.csv")
    curves = np.load(OUT / f"curves_{split}.npz")
    dates = ds["dates"][curves["t"]]
    plot = {k.split("|")[0]: curves[k] for k in curves.files
            if k.endswith("|base") and not k.startswith(("Cash", "Aléatoire"))}
    for name in CONFIGS:
        plot[f"{name} (médiane)"] = np.median([curves[k] for k in curves.files if k.startswith(name + "|s")], axis=0)
    plot_results(plot, dates).savefig(OUT / f"equity_drawdown_{split}.png", dpi=130, bbox_inches="tight")

    agents = df[df.seed >= 0]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.boxplot([agents[agents.config == n].Sharpe for n in CONFIGS], showmeans=True)
    ax.set_xticks(range(1, len(CONFIGS) + 1), [n.replace(" (", "\n(") for n in CONFIGS], fontsize=8)
    for name, ls in (("1/N mensuel", "--"), ("Momentum 12-1 top-3", ":")):
        if (df.config == name).any():
            ax.axhline(df[df.config == name].Sharpe.iloc[0], ls=ls, c="grey", lw=1, label=name)
    ax.set_ylabel(f"Sharpe ({split})")
    ax.set_title(f"Sharpe par seed ({agents.seed.nunique()} seeds)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"sharpe_seeds_{split}.png", dpi=130, bbox_inches="tight")


def report():
    ds = load_ds(universe="stocks")
    ic = information_coefficient()
    ic.to_csv(OUT / "ic_sentiment.csv", index=False)
    print(f"\n=== IC sentiment -> rendements futurs ===\n{ic.to_string(index=False)}")
    for split in ("val", "test"):
        df = pd.read_csv(OUT / f"metrics_{split}.csv")
        summarize(df).to_csv(OUT / f"summary_{split}.csv")
        sig = significance(df[df.seed >= 0])
        sig.to_csv(OUT / f"significance_{split}.csv", index=False)
        print(f"\n=== {split} : tests vs « {REF} » ===\n{sig.to_string(index=False)}")
        figures(split, ds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if not a.report_only:
        configs = {n: {**c, "timesteps": a.timesteps} for n, c in CONFIGS.items()}
        run_configs(EXP, configs, seeds=a.seeds, splits=("val", "test"), n_jobs=a.n_jobs, universe="stocks")
    report()
