"""Exp. 6c : les news (sentiment FinBERT sur FNSPID) apportent-elles un gain significatif ?

Univers : 10 grandes actions US (STOCKS). Même config PPO que la Phase 2 (BASE), seules les entrées changent :
  - Marché seul                 : features de prix + macro (comme la Phase 2)
  - Marché + news               : + 3 features news par actif (sentiment décroissant, volume, has_news)
  - Marché + news périmées      : placebo, mêmes features décalées d'un an (même distribution, info inutile)
  - Fusion gated marché / news  : mêmes entrées que « Marché + news », encodeur GMU au lieu du MLP
Beaucoup de seeds (30 par défaut, serveur 96 cœurs) pour tester les écarts (Welch + Mann-Whitney).
Avant le RL : IC de Spearman du sentiment vs rendements du jour de la news et futurs (le signal existe-t-il,
et arrive-t-il avant que l'agent puisse trader ?).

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
    """IC de Spearman en coupe transverse (par jour, sur les 10 actions) du sentiment moyen des news devenues
    connues à la clôture de t, contre trois fenêtres de rendement :
      - jour de la news   C[t-2] -> C[t-1] : la plupart des news sont datées sans heure, donc rattachées au
                                            lendemain de leur date ; ce rendement est celui de leur date (non tradable)
      - lendemain         C[t-1] -> C[t]   : déjà passé au moment de la décision (non tradable)
      - tradable 1/5/20 j O[t+1] -> O[t+1+h] : ce que l'agent peut réellement capter (exécution à l'ouverture)
    IC > 0 le jour de la news et ~0 ensuite = le sentiment est réel mais déjà dans les prix."""
    from src.data.news import DAILY
    from src.train import SPLITS
    ds = load_ds(universe="stocks")
    raw = pd.read_csv(DAILY, index_col=0, parse_dates=True).reindex(ds["dates"], fill_value=0)
    s = raw[[f"sum_{t}" for t in ds["tickers"]]].to_numpy()
    n = raw[[f"count_{t}" for t in ds["tickers"]]].to_numpy()
    sent = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    lc, lo = np.log(ds["close"]), np.log(ds["open"])
    pad = lambda x, before, after: np.vstack([np.full((before, x.shape[1]), np.nan), x, np.full((after, x.shape[1]), np.nan)])
    windows = {"jour de la news (non tradable)": (pad(lc[1:-1] - lc[:-2], 2, 0), 1),
               "lendemain (non tradable)": (pad(lc[1:] - lc[:-1], 1, 0), 1)}
    for h in (1, 5, 20):
        windows[f"tradable {h} j"] = (pad(lo[1 + h:] - lo[1:-h], 0, 1 + h), h)
    rows = []
    for name, (r, h) in windows.items():
        for split, (a, b) in SPLITS.items():
            ics = []
            for t in np.where((ds["dates"] >= a) & (ds["dates"] <= b))[0]:
                ok = np.isfinite(sent[t]) & np.isfinite(r[t])
                if ok.sum() >= 5 and np.ptp(sent[t][ok]) > 0:
                    ics.append(stats.spearmanr(sent[t][ok], r[t][ok]).statistic)
            ics = np.asarray(ics, float)
            ics = ics[np.isfinite(ics)]
            sub = ics[::h]  # horizons qui se chevauchent -> IC autocorrélés : t-stat sur 1 jour sur h
            rows.append({"fenêtre": name, "split": split, "IC moyen": ics.mean(),
                         "t-stat": sub.mean() / sub.std(ddof=1) * np.sqrt(len(sub)), "jours": len(ics)})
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
    print(f"\n=== IC sentiment -> rendements ===\n{ic.to_string(index=False)}")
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
