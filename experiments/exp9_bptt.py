"""Exp. 9 (Phase 5) : Optimisation End-to-End Différentiable (BPTT) vs PPO-MLP BASE.

Protocole sans fuite sur le test :
  1. grid  : petite grille propre (6 configs : loss in {sharpe, log} x turnover_pen x lr) évaluée
             strictement sur la validation (2019-2021, 5 seeds) ; sélection de la gagnante sur val.
  2. final : ré-évaluation de la gagnante sur 30 seeds (val 2019-2021 et test 2022-2026) dans
             PortfolioTradingEnv (L1 exact, 10 bps), comparée à PPO-MLP BASE (final_30seeds) et 1/N.
  3. wf    : walk-forward annuel en fenêtre expansive 2019-2026 (30 seeds/an, entraînement causal
             sur 2011..Y-1 sans toucher à l'année Y).

Usage serveur :
  python -m experiments.exp9_bptt --seeds 30 --n-jobs 18 --device cpu
  python -m experiments.exp9_bptt --report-only
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from statistics import NormalDist

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.exp6_robustness import TRAIN_START, YEARS, _chain
from experiments.runner import CKPT, RESULTS, _init, baseline_rows, default_jobs, load_ds, summarize
from src.eval.metrics import compute_metrics, deflated_sharpe_ratio
from src.eval.plots import plot_results, plot_weights
from src.models.bptt import evaluate_bptt, load_bptt, save_bptt, train_bptt
from src.manifest import write_manifest
from src.train import split_bounds

EXP = "exp9_bptt"
OUT = RESULTS / EXP
MODEL_NAME = "BPTT-MLP [64,64]"
PPO_REF_NAME = "PPO-MLP (config retenue)"
FEE = 0.001

# Grille compacte (6 configs) sélectionnée STRICTEMENT sur la validation (5 seeds)
GRID: dict[str, dict] = {
    "sharpe_lr1e-3_pen0":    dict(loss_type="sharpe", lr=1e-3, turnover_pen=0.0,   weight_decay=1e-4, epochs=60),
    "sharpe_lr1e-3_pen2e-3": dict(loss_type="sharpe", lr=1e-3, turnover_pen=0.002, weight_decay=1e-4, epochs=60),
    "sharpe_lr1e-3_pen5e-3": dict(loss_type="sharpe", lr=1e-3, turnover_pen=0.005, weight_decay=1e-4, epochs=60),
    "sharpe_lr3e-4_pen2e-3": dict(loss_type="sharpe", lr=3e-4, turnover_pen=0.002, weight_decay=1e-4, epochs=60),
    "log_lr1e-3_pen2e-3":    dict(loss_type="log",    lr=1e-3, turnover_pen=0.002, weight_decay=1e-4, epochs=60),
    "log_lr1e-3_pen5e-3":    dict(loss_type="log",    lr=1e-3, turnover_pen=0.005, weight_decay=1e-4, epochs=60),
}


def _memmel_sharpe_test(r1, r2, rf=0.0, periods=252) -> dict:
    """Test d'égalité des Sharpe ratios de Memmel (2003) (Jobson-Korkie corrigé).
    Utilise src.eval.metrics.memmel_sharpe_test s'il est disponible."""
    try:
        from src.eval.metrics import memmel_sharpe_test as _ext_memmel
        return _ext_memmel(r1, r2, rf=rf)
    except ImportError:
        pass

    e1 = np.asarray(r1, dtype=float) - np.asarray(rf, dtype=float)
    e2 = np.asarray(r2, dtype=float) - np.asarray(rf, dtype=float)
    T = min(len(e1), len(e2))
    e1, e2 = e1[:T], e2[:T]
    s1, s2 = e1.std(ddof=1), e2.std(ddof=1)
    if T < 3 or s1 <= 0 or s2 <= 0:
        return {"sr1": np.nan, "sr2": np.nan, "delta_sr": np.nan, "z_stat": np.nan, "p_value": np.nan}
    sr1_p, sr2_p = e1.mean() / s1, e2.mean() / s2
    rho = float(np.corrcoef(e1, e2)[0, 1])
    theta = (2.0 * (1.0 - rho) + 0.5 * (sr1_p**2 + sr2_p**2 - 2.0 * sr1_p * sr2_p * rho**2)) / T
    if theta <= 0.0:
        z, p = 0.0, 1.0
    else:
        z = float((sr1_p - sr2_p) / math.sqrt(theta))
        p = float(2.0 * (1.0 - NormalDist().cdf(abs(z))))
    scale = math.sqrt(periods)
    return {
        "sr1": float(sr1_p * scale),
        "sr2": float(sr2_p * scale),
        "delta_sr": float((sr1_p - sr2_p) * scale),
        "z_stat": z,
        "p_value": p,
    }


def _grid_job(name: str, cfg: dict, seed: int, device: str) -> dict:
    ds = load_ds()
    tr_b = split_bounds(ds["dates"], "train")
    va_b = split_bounds(ds["dates"], "val")
    policy, info = train_bptt(
        ds, train_bounds=tr_b, val_bounds=va_b, seed=seed,
        fee=FEE, device=device, **cfg,
    )
    o = evaluate_bptt(policy, ds, split="val", fee=FEE, device=device)
    m = compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])
    return {"config": name, "seed": seed, "best_epoch": info["best_epoch"], **m}


def _final_job(cfg: dict, seed: int, device: str) -> dict:
    ds = load_ds()
    tr_b = split_bounds(ds["dates"], "train")
    va_b = split_bounds(ds["dates"], "val")
    policy, info = train_bptt(
        ds, train_bounds=tr_b, val_bounds=va_b, seed=seed,
        fee=FEE, device=device, **cfg,
    )
    ckpt_dir = CKPT / EXP
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_bptt(policy, ckpt_dir / f"bptt_s{seed}.pt")

    out = {}
    for split in ("val", "test"):
        o = evaluate_bptt(policy, ds, split=split, fee=FEE, device=device)
        m = compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])
        out[split] = ({"config": MODEL_NAME, "seed": seed, "best_epoch": info["best_epoch"], **m}, o)
    write_manifest(ckpt_dir / f"bptt_s{seed}.json", exp=EXP, config_name=load_best_config()[0], seed=seed, config=cfg,
                   fee=FEE, device=device, best_epoch=info["best_epoch"], metrics={s: out[s][0] for s in out})
    return out


def _wf_job(cfg: dict, year: int, seed: int, device: str) -> tuple[dict, dict]:
    ds = load_ds()
    tr_b = split_bounds(ds["dates"], None, TRAIN_START, f"{year - 1}-12-31")
    # Strictement causal : aucune fuite de l'année `year` dans l'early stopping
    policy, _ = train_bptt(
        ds, train_bounds=tr_b, val_bounds=None, seed=seed,
        fee=FEE, device=device, **cfg,
    )
    o = evaluate_bptt(policy, ds, period=(f"{year}-01-01", f"{year}-12-31"), fee=FEE, device=device)
    m = compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])
    return {"year": year, "config": "agent", "seed": seed, **m}, o


def _map_jobs(fn, jobs, n_jobs: int, device: str):
    if str(device).startswith("cuda") or n_jobs <= 1:
        return [fn(*j) for j in jobs]
    with ProcessPoolExecutor(n_jobs, mp_context=get_context("spawn"), initializer=_init) as pool:
        return list(pool.map(fn, *zip(*jobs)))


def run_grid(grid_seeds: int, n_jobs: int, device: str) -> tuple[str, dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(name, cfg, s, device) for name, cfg in GRID.items() for s in range(grid_seeds)]
    rows = _map_jobs(_grid_job, jobs, n_jobs, device)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "grid_val.csv", index=False)

    best_name = str(df.groupby("config")["Sharpe"].mean().idxmax())
    best_cfg = GRID[best_name]
    (OUT / "best_config.json").write_text(json.dumps({"name": best_name, "config": best_cfg}, indent=2))
    print(f"\n=== {EXP} / grille val ({grid_seeds} seeds) ===\n{summarize(df).to_string()}")
    print(f"Gagnante (sélection stricte sur val) : {best_name} -> {best_cfg}")
    return best_name, best_cfg


def load_best_config() -> tuple[str, dict]:
    p = OUT / "best_config.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} introuvable ; lancez d'abord --stage grid (ou --stage all).")
    data = json.loads(p.read_text())
    return data["name"], data["config"]


def run_final(seeds: int, n_jobs: int, device: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _, cfg = load_best_config()
    jobs = [(cfg, s, device) for s in range(seeds)]
    results = _map_jobs(_final_job, jobs, n_jobs, device)
    base = baseline_rows(("val", "test"), fee=FEE)

    for split in ("val", "test"):
        rows = base[split][0] + [r[split][0] for r in results]
        curves = {f"{MODEL_NAME}|s{r[split][0]['seed']}": r[split][1]["values"] for r in results}
        curves.update({f"{n}|base": o["values"] for n, o in base[split][1].items()})
        t = results[0][split][1]["t"]
        np.savez_compressed(OUT / f"curves_{split}.npz", t=t, **curves)
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"metrics_{split}.csv", index=False)
        print(f"\n=== {EXP} / {split} ({seeds} seeds) ===\n{summarize(df).to_string()}")


def run_walkforward(seeds: int, n_jobs: int, device: str) -> None:
    wf_dir = OUT / "walkforward"
    wf_dir.mkdir(parents=True, exist_ok=True)
    _, cfg = load_best_config()
    jobs = [(cfg, y, s, device) for y in YEARS for s in range(seeds)]
    results = _map_jobs(_wf_job, jobs, n_jobs, device)

    periods = [(f"{y}-01-01", f"{y}-12-31") for y in YEARS]
    base = baseline_rows(periods, fee=FEE)
    rows = [r for r, _ in results] + [{"year": int(p[0][:4]), **r} for p in periods for r in base[p][0]]
    df = pd.DataFrame(rows)
    df.to_csv(wf_dir / "walkforward_metrics.csv", index=False)
    summ = pd.concat({y: summarize(d) for y, d in df.groupby("year")}, names=["year", "config"])
    summ.to_csv(wf_dir / "walkforward_summary.csv")

    ds = load_ds()
    t = np.concatenate([o["t"] for r, o in results if r["seed"] == 0])
    curves = {
        f"{MODEL_NAME} (médiane {seeds} seeds)": np.median(
            [_chain([o["values"] for r, o in results if r["seed"] == s]) for s in range(seeds)], axis=0
        )
    }
    curves.update({n: _chain([base[p][1][n]["values"] for p in periods]) for n in base[periods[0]][1]})
    pd.DataFrame(curves, index=pd.Index(ds["dates"][t], name="date")).to_csv(wf_dir / "walkforward_curves.csv")
    plot_results(
        {k: v for k, v in curves.items() if k != "Cash"}, ds["dates"][t]
    ).savefig(wf_dir / "walkforward_equity.png", dpi=130, bbox_inches="tight")
    plt.close("all")

    wf_rows = []
    for y, d in df.groupby("year"):
        a = d[d.config == "agent"].Sharpe.to_numpy()
        ew = d[d.config == "1/N mensuel"].Sharpe.iloc[0]
        wf_rows.append({
            "année": y,
            "agent (moy.)": a.mean(),
            "agent (std)": a.std(ddof=1) if len(a) > 1 else 0.0,
            "1/N": ew,
            "écart": a.mean() - ew,
            "% seeds > 1/N": 100.0 * (a > ew).mean(),
            "p (t-test vs 1/N)": stats.ttest_1samp(a, ew).pvalue if len(a) > 1 else np.nan,
        })
    wf_df = pd.DataFrame(wf_rows).round(3)
    wf_df.to_csv(wf_dir / "walkforward_vs_1n.csv", index=False)
    print(f"\n=== {EXP} / walk-forward vs 1/N ===\n{wf_df.to_string(index=False)}")


def _cumulative_trials() -> tuple[int, float | None, int, float | None]:
    """Nombre d'essais et variance poolée des Sharpe journaliers (Exp. 9 seule + cumul Phases 2–5)."""
    n_exp9, var_exp9 = len(GRID), None
    if (OUT / "grid_val.csv").exists():
        g = pd.read_csv(OUT / "grid_val.csv")
        sr9 = g.groupby("config")["Sharpe"].mean() / np.sqrt(252.0)
        n_exp9 = len(sr9)
        var_exp9 = float(sr9.var(ddof=1)) if len(sr9) > 1 else None

    parts = []
    if var_exp9 is not None:
        parts.append((n_exp9, var_exp9))
    try:
        from experiments.final_test import trials_on_val
        n2, v2 = trials_on_val()
        parts.append((n2, v2))
    except Exception:
        pass
    hpo_path = RESULTS / "exp8_hpo" / "trials.csv"
    if hpo_path.exists():
        hpo = pd.read_csv(hpo_path)
        obj = hpo[hpo["trial"] != "BASE"]["objectif (Sharpe moy.)"] / np.sqrt(252.0)
        if len(obj) > 1:
            parts.append((len(obj), float(obj.var(ddof=1))))

    if not parts:
        return n_exp9, var_exp9, n_exp9, var_exp9
    n_tot = sum(n for n, _ in parts)
    dof = sum(max(1, n - 1) for n, _ in parts)
    var_pool = sum(max(1, n - 1) * v for n, v in parts) / dof
    return n_exp9, var_exp9, n_tot, float(var_pool)


def report() -> None:
    ds = load_ds()
    n9, v9, n_tot, v_tot = _cumulative_trials()
    rng = np.random.default_rng(0)
    stat_rows = []

    for split in ("val", "test"):
        m_path = OUT / f"metrics_{split}.csv"
        c_path = OUT / f"curves_{split}.npz"
        if not (m_path.exists() and c_path.exists()):
            continue

        df = pd.read_csv(m_path)
        curves = np.load(c_path)
        t = curves["t"]
        dates = ds["dates"][t]
        rf_slice = ds["rf"][t[:-1]]
        bptt_curves = [curves[k] for k in curves.files if k.startswith(f"{MODEL_NAME}|s")]
        bptt_med = np.median(bptt_curves, axis=0)
        bptt_sharpes = df[df.config == MODEL_NAME]["Sharpe"].to_numpy()

        # Table de synthèse (+ PPO-MLP BASE depuis final_30seeds si disponible)
        ppo_m_path = RESULTS / "final_30seeds" / f"metrics_{split}.csv"
        ppo_c_path = RESULTS / "final_30seeds" / f"curves_{split}.npz"
        df_disp = df.copy()
        ppo_sharpes, ppo_med = None, None
        if ppo_m_path.exists():
            ppo_df = pd.read_csv(ppo_m_path)
            ppo_sub = ppo_df[ppo_df.config == PPO_REF_NAME].copy()
            if len(ppo_sub) > 0:
                df_disp = pd.concat([df_disp, ppo_sub], ignore_index=True)
                ppo_sharpes = ppo_sub["Sharpe"].to_numpy()
        if ppo_c_path.exists():
            pc = np.load(ppo_c_path)
            p_list = [pc[k] for k in pc.files if k.startswith(f"{PPO_REF_NAME}|s")]
            if p_list and len(p_list[0]) == len(bptt_med):
                ppo_med = np.median(p_list, axis=0)

        summ = summarize(df_disp)
        summ.to_csv(OUT / f"summary_{split}.csv")
        print(f"\n=== {EXP} / {split} ===\n{summ.to_string()}")

        # Graphique equity + drawdown
        plot_dict = {
            k.split("|")[0]: curves[k]
            for k in curves.files
            if k.endswith("|base") and not k.startswith("Cash")
        }
        if ppo_med is not None:
            plot_dict["PPO-MLP BASE (médiane 30 seeds)"] = ppo_med
        plot_dict[f"{MODEL_NAME} (médiane {len(bptt_curves)} seeds)"] = bptt_med
        plot_results(plot_dict, dates).savefig(OUT / f"equity_drawdown_{split}.png", dpi=130, bbox_inches="tight")
        plt.close("all")

        # Tests statistiques : BPTT vs 1/N et vs PPO-MLP BASE
        r_bptt = np.diff(bptt_med) / bptt_med[:-1]
        dsr9 = float(np.mean([deflated_sharpe_ratio(np.diff(v) / v[:-1] - rf_slice, n9, v9) for v in bptt_curves]))
        dsr_tot = float(np.mean([deflated_sharpe_ratio(np.diff(v) / v[:-1] - rf_slice, n_tot, v_tot) for v in bptt_curves]))

        ew_curve = curves["1/N mensuel|base"] if "1/N mensuel|base" in curves.files else None
        ew_sr = float(df[df.config == "1/N mensuel"]["Sharpe"].iloc[0])
        mem_ew = _memmel_sharpe_test(r_bptt, np.diff(ew_curve) / ew_curve[:-1], rf=rf_slice) if ew_curve is not None else {}
        stat_rows.append({
            "split": split,
            "comparaison": f"{MODEL_NAME} vs 1/N mensuel",
            "Sharpe_BPTT": float(bptt_sharpes.mean()),
            "Sharpe_ref": ew_sr,
            "delta_Sharpe": float(bptt_sharpes.mean() - ew_sr),
            "p_Welch": float(stats.ttest_1samp(bptt_sharpes, ew_sr).pvalue) if len(bptt_sharpes) > 1 else np.nan,
            "p_MannWhitney": np.nan,
            "Memmel_z": mem_ew.get("z_stat", np.nan),
            "Memmel_p": mem_ew.get("p_value", np.nan),
            f"DSR_exp9(N={n9})": dsr9,
            f"DSR_cumul(N={n_tot})": dsr_tot,
        })

        if ppo_sharpes is not None:
            boot = [
                rng.choice(bptt_sharpes, len(bptt_sharpes)).mean()
                - rng.choice(ppo_sharpes, len(ppo_sharpes)).mean()
                for _ in range(10_000)
            ]
            mem_ppo = _memmel_sharpe_test(r_bptt, np.diff(ppo_med) / ppo_med[:-1], rf=rf_slice) if ppo_med is not None else {}
            stat_rows.append({
                "split": split,
                "comparaison": f"{MODEL_NAME} vs PPO-MLP BASE",
                "Sharpe_BPTT": float(bptt_sharpes.mean()),
                "Sharpe_ref": float(ppo_sharpes.mean()),
                "delta_Sharpe": float(bptt_sharpes.mean() - ppo_sharpes.mean()),
                "IC95_bas": float(np.percentile(boot, 2.5)),
                "IC95_haut": float(np.percentile(boot, 97.5)),
                "p_Welch": float(stats.ttest_ind(bptt_sharpes, ppo_sharpes, equal_var=False).pvalue),
                "p_MannWhitney": float(stats.mannwhitneyu(bptt_sharpes, ppo_sharpes).pvalue),
                "Memmel_z": mem_ppo.get("z_stat", np.nan),
                "Memmel_p": mem_ppo.get("p_value", np.nan),
                f"DSR_exp9(N={n9})": dsr9,
                f"DSR_cumul(N={n_tot})": dsr_tot,
            })

            if split == "test":
                fig, ax = plt.subplots(figsize=(7, 4.5))
                ax.boxplot([ppo_sharpes, bptt_sharpes], tick_labels=["PPO-MLP BASE", MODEL_NAME], showmeans=True)
                ax.axhline(ew_sr, color="tab:orange", ls="--", lw=1.5, label=f"1/N mensuel ({ew_sr:.2f})")
                ax.set_ylabel("Sharpe (test 2022–2026)")
                ax.set_title("Exp. 9 — BPTT-MLP vs PPO-MLP BASE (distribution des seeds)")
                ax.grid(alpha=0.3)
                ax.legend()
                fig.tight_layout()
                fig.savefig(OUT / "sharpe_comparison_test.png", dpi=130, bbox_inches="tight")
                plt.close(fig)

    if stat_rows:
        st_df = pd.DataFrame(stat_rows).round(4)
        st_df.to_csv(OUT / "stats_comparison.csv", index=False)
        print(f"\n=== {EXP} / tests statistiques ===\n{st_df.to_string(index=False)}")

    # Figure des poids seed 0 si le checkpoint existe
    ckpt0 = CKPT / EXP / "bptt_s0.pt"
    if ckpt0.exists():
        pol0 = load_bptt(ckpt0, device="cpu")
        o0 = evaluate_bptt(pol0, ds, split="test", fee=FEE, device="cpu")
        plot_weights(o0["weights"], ds["dates"][o0["t"]], ["Cash"] + ds["tickers"]).savefig(
            OUT / "weights_seed0_test.png", dpi=130, bbox_inches="tight"
        )
        plt.close("all")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Exp. 9 : BPTT différentiable vs PPO-MLP BASE")
    ap.add_argument("--stage", choices=("grid", "final", "wf", "all"), default="all")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--grid-seeds", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=default_jobs())
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    if not args.report_only:
        OUT.mkdir(parents=True, exist_ok=True)
        write_manifest(OUT / "manifest.json", exp=EXP, **vars(args), grid=GRID, fee=FEE, years=list(YEARS),
                       train_start=TRAIN_START)
        if args.stage in ("grid", "all"):
            run_grid(args.grid_seeds, args.n_jobs, args.device)
        if args.stage in ("final", "all"):
            run_final(args.seeds, args.n_jobs, args.device)
        if args.stage in ("wf", "all"):
            run_walkforward(args.seeds, args.n_jobs, args.device)
    report()
