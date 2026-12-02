"""Graphiques d'évaluation ; chaque fonction renvoie la Figure matplotlib."""
import matplotlib.pyplot as plt
import numpy as np

from .metrics import drawdown


def plot_results(results, dates):
    """results : {nom: values} ; courbes de capital (échelle log) + drawdowns."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, height_ratios=[2, 1])
    for name, v in results.items():
        ax1.plot(dates[: len(v)], v, label=name, lw=1.2)
        ax2.plot(dates[: len(v)], 100 * drawdown(v), lw=1)
    ax1.set_yscale("log")
    ax1.set_ylabel("Valeur (log)")
    ax1.legend(fontsize=8)
    ax2.set_ylabel("Drawdown (%)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_weights(weights, dates, labels):
    """weights : (T, N+1) ; labels : ["Cash", *tickers]."""
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.stackplot(dates[: len(weights)], np.asarray(weights).T, labels=labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Poids")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    fig.tight_layout()
    return fig
