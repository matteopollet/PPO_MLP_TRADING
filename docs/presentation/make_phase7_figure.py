#!/usr/bin/env python3
"""Figure de la slide Phase 7A (seuils d'IC, test, 10 bps) depuis les CSV de l'Exp. 12. Ne réentraîne rien.

Usage:
    python docs/presentation/make_phase7_figure.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/results/exp12_ic_breadth"
OUT = Path(__file__).resolve().parent / "assets/exp12_ic_threshold_test.png"

PAPER, INK, BODY, RULE = "#F5F2EA", "#161B26", "#4A5160", "#CFC7B4"
COLORS = {"etf": "#2F5D9E", "large50": "#A8741F"}
LABELS = {"etf": "Oracle · 10 ETFs", "large50": "Oracle · 50 actions"}

oracle = pd.read_csv(RES / "oracle_summary.csv")
oracle = oracle[(oracle.fee_bps == 10) & (oracle.split == "test") & (oracle.IC <= 0.20)]
thr = pd.read_csv(RES / "ic_thresholds.csv")
thr = thr[(thr.fee_bps == 10) & (thr.split == "test")]
ppo = pd.read_csv(RES / "ppo_summary.csv")
ppo = ppo[ppo.split == "test"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": RULE,
                     "axes.labelcolor": BODY, "xtick.color": BODY, "ytick.color": BODY})
fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True, facecolor=PAPER)
for ax, h in zip(axes, (5, 21)):
    ax.set_facecolor(PAPER)
    ax.axhline(0, color=INK, lw=1)
    for uni, c in COLORS.items():
        d = oracle[(oracle.universe == uni) & (oracle.horizon == h)].sort_values("IC")
        ax.plot(d.IC, d["gain vs 1/N"], color=c, lw=2.5, label=LABELS[uni])
        t = float(thr[(thr.universe == uni) & (thr.horizon == h)]["IC gain vs 1/N > 0 (interp.)"].iloc[0])
        ax.plot([t], [0], "o", ms=11, color=c, mec=PAPER, mew=2, zorder=5)
        ax.annotate(f"{t:.3f}".replace(".", ","), (t, 0), xytext=(0, 14 if uni == "etf" else -26),
                    textcoords="offset points", ha="center", color=INK, fontsize=14, fontweight="bold")
    for meth, mk in (("PPO BASE", "^"), ("PPO LOOSE", "s")):
        d = ppo[(ppo.horizon == h) & (ppo["méthode"] == meth)].sort_values("IC")
        ci = 1.96 * d["Sharpe (std)"] / np.sqrt(d["n seeds"])
        ax.errorbar(d.IC, d["gain vs 1/N"], yerr=ci, fmt=mk, ms=10, color=INK, mfc=PAPER, mew=2,
                    capsize=3, label=f"{meth} · 50 actions (30 seeds)")
    ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20])
    ax.set_title(f"Horizon H = {h} jours", color=INK, fontsize=17)
    ax.set_xlabel("IC du signal synthétique")
    ax.grid(color=RULE, lw=0.6, alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Gain de Sharpe vs 1/N (test 2022–2026, net de 10 bps)")
axes[0].legend(loc="upper left", frameon=False, fontsize=13)
fig.tight_layout()
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=150, facecolor=PAPER)
print(f"Wrote {OUT.relative_to(ROOT)}")
