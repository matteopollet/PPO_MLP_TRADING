"""Exp. 10 (Phase 5) : Méta-Allocation RL mensuelle (PPO) sur 5 stratégies + Ensemble glissant Yang et al. (2020).

Architecture du protocole :
  - 5 stratégies de base pré-calculées de manière strictement causale :
    [Cash, 1/N mensuel, Risk Parity 60j, Min-Var Ledoit-Wolf, Momentum 12-1 top-3].
  - MetaPortfolioEnv : décision mensuelle (21j), terminated=False / truncated=True en fin d'épisode,
    action sur le simplexe Delta^4 via logits centrés + softmax(tau=0.2), sans bande rigide 20 %,
    exécutée jour par jour au niveau des 10 ETFs + Cash avec frais réels 10 bps.
  - PPO entraîné avec VecNormalize(norm_obs=False, norm_reward=True) (stats figées en eval !)
    et taux d'apprentissage linéaire décroissant.
  - Évalué sur 30 seeds (val 2019-2021, test 2022-2026 et walk-forward 2019-2026), comparé à :
    1/5 stratégies (statique), Yang et al. (2020) [63j argmax / 63j softmax / 126j argmax],
    1/N mensuel, Momentum 12-1 top-3 et PPO-MLP BASE (final_30seeds).

Usage serveur :
  python -m experiments.exp10_meta --seeds 30 --n-jobs 18
  python -m experiments.exp10_meta --report-only
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.exp6_robustness import TRAIN_START, YEARS, _chain
from experiments.exp9_bptt import PPO_REF_NAME, _memmel_sharpe_test
from experiments.runner import CKPT, RESULTS, _init, baseline_rows, default_jobs, load_ds, summarize
from src.envs.meta_env import MetaPortfolioEnv, build_meta_features
from src.eval.baselines import REBAL, run_policy
from src.eval.metrics import compute_metrics, deflated_sharpe_ratio
from src.eval.plots import plot_results, plot_weights
from src.eval.yang_ensemble import META_STRATEGIES, equal_five_policy, yang_ensemble_policy
from src.manifest import write_manifest
from src.train import make_env, split_bounds

EXP = "exp10_meta"
OUT = RESULTS / EXP
MODEL_NAME = "Meta-PPO (5 stratégies)"
FEE = 0.001
TAU = 0.2
GAMMA = 0.95
LR_INIT = 3e-4
DEFAULT_TIMESTEPS = 50_000


def linear_schedule(initial_lr: float):
    """Taux d'apprentissage linéaire décroissant de initial_lr vers 0."""
    def fn(progress_remaining: float) -> float:
        return float(initial_lr * progress_remaining)
    return fn


def _train_meta_ppo(ds: dict, precomp: dict, meta_feats: np.ndarray, train_bounds: tuple[int, int],
                    seed: int, timesteps: int) -> tuple[PPO, VecNormalize]:
    tr_start, tr_end = train_bounds
    max_len = tr_end - 1 - tr_start
    ep_len = min(756, max_len) if max_len >= 63 else None
    rand_start = ep_len is not None and ep_len < max_len

    def _make():
        return MetaPortfolioEnv(
            ds["open"], ds["close"], ds["rf"],
            meta_features=meta_feats,
            strategy_weights=precomp["target_weights"],
            fee=FEE, tau=TAU, rebal_freq=REBAL,
            start=tr_start, end=tr_end,
            random_start=rand_start, episode_len=ep_len,
            strategy_names=precomp["names"],
        )

    vec_env = DummyVecEnv([_make])
    vec_norm = VecNormalize(vec_env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=GAMMA)
    model = PPO(
        "MlpPolicy",
        vec_norm,
        seed=seed,
        learning_rate=linear_schedule(LR_INIT),
        n_steps=256,
        batch_size=64,
        n_epochs=10,
        gamma=GAMMA,
        gae_lambda=0.95,
        ent_coef=0.01,
        clip_range=0.2,
        policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.0),
        verbose=0,
    )
    model.learn(total_timesteps=timesteps)
    return model, vec_norm


def _evaluate_meta_ppo(model: PPO, vec_norm: VecNormalize, ds: dict, precomp: dict, meta_feats: np.ndarray,
                       split: str | None = None, period: tuple[str, str] | None = None) -> dict:
    """Évalue le modèle avec stats VecNormalize strictement figées (training=False, norm_reward=False)."""
    start, end = split_bounds(ds["dates"], split, *(period or (None, None)))
    raw_env = MetaPortfolioEnv(
        ds["open"], ds["close"], ds["rf"],
        meta_features=meta_feats,
        strategy_weights=precomp["target_weights"],
        fee=FEE, tau=TAU, rebal_freq=REBAL,
        start=start, end=end,
        random_start=False, episode_len=None,
        strategy_names=precomp["names"],
    )
    # Stats VecNormalize strictement figées en évaluation (zéro mise à jour)
    old_train, old_nr = vec_norm.training, vec_norm.norm_reward
    vec_norm.training = False
    vec_norm.norm_reward = False
    try:
        obs, _ = raw_env.reset()
        done = False
        while not done:
            obs_in = vec_norm.normalize_obs(obs)
            action, _ = model.predict(obs_in, deterministic=True)
            obs, _, term, trunc, _ = raw_env.step(action)
            done = term or trunc
    finally:
        vec_norm.training, vec_norm.norm_reward = old_train, old_nr

    h = raw_env.history
    mh = raw_env.meta_history
    return {
        "values": np.asarray(h["value"]),
        "weights": np.asarray(h["weights"]),
        "turnover": np.asarray(h["turnover"]),
        "t": np.asarray(h["t"]),
        "meta_t": np.asarray(mh["t"]),
        "meta_alpha": np.asarray(mh["alpha"]),
    }


def _meta_baseline_rows(ds: dict, precomp: dict, splits) -> dict:
    """Évalue 1/5 statique et Yang et al. (2020) dans PortfolioTradingEnv au niveau actifs (10 bps)."""
    meta_baselines = {
        "1/5 stratégies (statique)": equal_five_policy(precomp, rebal=REBAL),
        "Yang et al. (2020) 63j": yang_ensemble_policy(precomp, lookback=63, rebal=REBAL, mode="argmax"),
        "Yang et al. (2020) 63j softmax": yang_ensemble_policy(precomp, lookback=63, rebal=REBAL, mode="softmax", temperature=1.0),
        "Yang et al. (2020) 126j": yang_ensemble_policy(precomp, lookback=126, rebal=REBAL, mode="argmax"),
    }
    res = {s: ([], {}) for s in splits}
    for sp in splits:
        for name, fn in meta_baselines.items():
            env = make_env(ds, *((None, sp) if isinstance(sp, tuple) else (sp,)), fee=FEE)
            o = run_policy(env, fn)
            m = compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])
            res[sp][0].append({"config": name, "seed": -1, **m})
            res[sp][1][name] = o
    return res


def _final_job(seed: int, timesteps: int) -> dict:
    ds = load_ds()
    precomp, meta_feats, _ = build_meta_features(ds, fee=FEE)
    tr_b = split_bounds(ds["dates"], "train")
    model, vec_norm = _train_meta_ppo(ds, precomp, meta_feats, tr_b, seed=seed, timesteps=timesteps)

    ckpt_dir = CKPT / EXP
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save(ckpt_dir / f"meta_ppo_s{seed}")
    vec_norm.save(str(ckpt_dir / f"vecnorm_s{seed}.pkl"))

    out = {}
    for split in ("val", "test"):
        o = _evaluate_meta_ppo(model, vec_norm, ds, precomp, meta_feats, split=split)
        m = compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])
        out[split] = ({"config": MODEL_NAME, "seed": seed, **m}, o)
    write_manifest(ckpt_dir / f"meta_ppo_s{seed}.json", exp=EXP, config_name=MODEL_NAME, seed=seed, timesteps=timesteps,
                   fee=FEE, tau=TAU, gamma=GAMMA, lr_init=LR_INIT, rebal=REBAL, metrics={s: out[s][0] for s in out})
    return out


def _wf_job(year: int, seed: int, timesteps: int) -> tuple[dict, dict]:
    ds = load_ds()
    precomp, meta_feats, _ = build_meta_features(ds, fee=FEE)
    tr_b = split_bounds(ds["dates"], None, TRAIN_START, f"{year - 1}-12-31")
    model, vec_norm = _train_meta_ppo(ds, precomp, meta_feats, tr_b, seed=seed, timesteps=timesteps)
    o = _evaluate_meta_ppo(model, vec_norm, ds, precomp, meta_feats, period=(f"{year}-01-01", f"{year}-12-31"))
    m = compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])
    return {"year": year, "config": "agent", "seed": seed, **m}, o


def _map_jobs(fn, jobs, n_jobs: int):
    if n_jobs <= 1:
        return [fn(*j) for j in jobs]
    with ProcessPoolExecutor(n_jobs, mp_context=get_context("spawn"), initializer=_init) as pool:
        return list(pool.map(fn, *zip(*jobs)))


def run_final(seeds: int, timesteps: int, n_jobs: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, timesteps) for s in range(seeds)]
    results = _map_jobs(_final_job, jobs, n_jobs)

    ds = load_ds()
    precomp, _, _ = build_meta_features(ds, fee=FEE)
    base = baseline_rows(("val", "test"), fee=FEE)
    mbase = _meta_baseline_rows(ds, precomp, ("val", "test"))

    for split in ("val", "test"):
        rows = base[split][0] + mbase[split][0] + [r[split][0] for r in results]
        curves = {f"{MODEL_NAME}|s{r[split][0]['seed']}": r[split][1]["values"] for r in results}
        curves.update({f"{n}|base": o["values"] for n, o in base[split][1].items()})
        curves.update({f"{n}|base": o["values"] for n, o in mbase[split][1].items()})
        t = results[0][split][1]["t"]
        np.savez_compressed(OUT / f"curves_{split}.npz", t=t, **curves)
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"metrics_{split}.csv", index=False)
        print(f"\n=== {EXP} / {split} ({seeds} seeds) ===\n{summarize(df).to_string()}")


def run_walkforward(seeds: int, timesteps: int, n_jobs: int) -> None:
    wf_dir = OUT / "walkforward"
    wf_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(y, s, timesteps) for y in YEARS for s in range(seeds)]
    results = _map_jobs(_wf_job, jobs, n_jobs)

    ds = load_ds()
    precomp, _, _ = build_meta_features(ds, fee=FEE)
    periods = [(f"{y}-01-01", f"{y}-12-31") for y in YEARS]
    base = baseline_rows(periods, fee=FEE)
    mbase = _meta_baseline_rows(ds, precomp, periods)

    rows = (
        [r for r, _ in results]
        + [{"year": int(p[0][:4]), **r} for p in periods for r in base[p][0]]
        + [{"year": int(p[0][:4]), **r} for p in periods for r in mbase[p][0]]
    )
    df = pd.DataFrame(rows)
    df.to_csv(wf_dir / "walkforward_metrics.csv", index=False)
    summ = pd.concat({y: summarize(d) for y, d in df.groupby("year")}, names=["year", "config"])
    summ.to_csv(wf_dir / "walkforward_summary.csv")

    t = np.concatenate([o["t"] for r, o in results if r["seed"] == 0])
    curves = {
        f"{MODEL_NAME} (médiane {seeds} seeds)": np.median(
            [_chain([o["values"] for r, o in results if r["seed"] == s]) for s in range(seeds)], axis=0
        )
    }
    for src in (base, mbase):
        for n in src[periods[0]][1]:
            curves[n] = _chain([src[p][1][n]["values"] for p in periods])
    pd.DataFrame(curves, index=pd.Index(ds["dates"][t], name="date")).to_csv(wf_dir / "walkforward_curves.csv")

    keep = [
        f"{MODEL_NAME} (médiane {seeds} seeds)",
        "1/5 stratégies (statique)",
        "Yang et al. (2020) 63j",
        "1/N mensuel",
        "Momentum 12-1 top-3",
    ]
    plot_results({k: curves[k] for k in keep if k in curves}, ds["dates"][t]).savefig(
        wf_dir / "walkforward_equity.png", dpi=130, bbox_inches="tight"
    )
    plt.close("all")

    wf_rows = []
    for y, d in df.groupby("year"):
        a = d[d.config == "agent"].Sharpe.to_numpy()
        ew = d[d.config == "1/N mensuel"].Sharpe.iloc[0]
        ef = d[d.config == "1/5 stratégies (statique)"].Sharpe.iloc[0]
        yg = d[d.config == "Yang et al. (2020) 63j"].Sharpe.iloc[0]
        wf_rows.append({
            "année": y,
            "Meta-PPO (moy.)": a.mean(),
            "Meta-PPO (std)": a.std(ddof=1) if len(a) > 1 else 0.0,
            "1/5 statique": ef,
            "Yang 63j": yg,
            "1/N": ew,
            "écart vs 1/N": a.mean() - ew,
            "% seeds > 1/N": 100.0 * (a > ew).mean(),
            "p (t-test vs 1/N)": stats.ttest_1samp(a, ew).pvalue if len(a) > 1 else np.nan,
        })
    wf_df = pd.DataFrame(wf_rows).round(3)
    wf_df.to_csv(wf_dir / "walkforward_vs_1n.csv", index=False)
    print(f"\n=== {EXP} / walk-forward ===\n{wf_df.to_string(index=False)}")


def report() -> None:
    ds = load_ds()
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
        meta_curves = [curves[k] for k in curves.files if k.startswith(f"{MODEL_NAME}|s")]
        meta_med = np.median(meta_curves, axis=0)
        meta_sharpes = df[df.config == MODEL_NAME]["Sharpe"].to_numpy()

        # Charge PPO-MLP BASE (final_30seeds) pour comparaison directe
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
            if p_list and len(p_list[0]) == len(meta_med):
                ppo_med = np.median(p_list, axis=0)

        summ = summarize(df_disp)
        summ.to_csv(OUT / f"summary_{split}.csv")
        print(f"\n=== {EXP} / {split} ===\n{summ.to_string()}")

        # Courbes comparatives clés
        plot_dict = {}
        for ref_name in (
            "1/5 stratégies (statique)",
            "Yang et al. (2020) 63j",
            "Yang et al. (2020) 63j softmax",
            "1/N mensuel",
            "Momentum 12-1 top-3",
        ):
            key = f"{ref_name}|base"
            if key in curves.files:
                plot_dict[ref_name] = curves[key]
        if ppo_med is not None:
            plot_dict["PPO-MLP BASE (médiane 30 seeds)"] = ppo_med
        plot_dict[f"{MODEL_NAME} (médiane {len(meta_curves)} seeds)"] = meta_med
        plot_results(plot_dict, dates).savefig(OUT / f"equity_drawdown_{split}.png", dpi=130, bbox_inches="tight")
        plt.close("all")

        # Tests statistiques (vs 1/5, Yang 63j, 1/N, Momentum, PPO-MLP BASE)
        r_meta = np.diff(meta_med) / meta_med[:-1]
        dsr_single = float(np.mean([deflated_sharpe_ratio(np.diff(v) / v[:-1] - rf_slice, 1) for v in meta_curves]))
        for ref_name in ("1/5 stratégies (statique)", "Yang et al. (2020) 63j", "1/N mensuel", "Momentum 12-1 top-3"):
            sub = df[df.config == ref_name]
            if len(sub) == 0:
                continue
            ref_sr = float(sub["Sharpe"].iloc[0])
            key = f"{ref_name}|base"
            ref_c = curves[key] if key in curves.files else None
            mem = _memmel_sharpe_test(r_meta, np.diff(ref_c) / ref_c[:-1], rf=rf_slice) if ref_c is not None else {}
            stat_rows.append({
                "split": split,
                "comparaison": f"{MODEL_NAME} vs {ref_name}",
                "Sharpe_Meta": float(meta_sharpes.mean()),
                "Sharpe_ref": ref_sr,
                "delta_Sharpe": float(meta_sharpes.mean() - ref_sr),
                "p_Welch": float(stats.ttest_1samp(meta_sharpes, ref_sr).pvalue) if len(meta_sharpes) > 1 else np.nan,
                "p_MannWhitney": np.nan,
                "Memmel_z": mem.get("z_stat", np.nan),
                "Memmel_p": mem.get("p_value", np.nan),
                "PSR_moy": dsr_single,
            })

        if ppo_sharpes is not None:
            boot = [
                rng.choice(meta_sharpes, len(meta_sharpes)).mean()
                - rng.choice(ppo_sharpes, len(ppo_sharpes)).mean()
                for _ in range(10_000)
            ]
            mem_ppo = _memmel_sharpe_test(r_meta, np.diff(ppo_med) / ppo_med[:-1], rf=rf_slice) if ppo_med is not None else {}
            stat_rows.append({
                "split": split,
                "comparaison": f"{MODEL_NAME} vs PPO-MLP BASE",
                "Sharpe_Meta": float(meta_sharpes.mean()),
                "Sharpe_ref": float(ppo_sharpes.mean()),
                "delta_Sharpe": float(meta_sharpes.mean() - ppo_sharpes.mean()),
                "IC95_bas": float(np.percentile(boot, 2.5)),
                "IC95_haut": float(np.percentile(boot, 97.5)),
                "p_Welch": float(stats.ttest_ind(meta_sharpes, ppo_sharpes, equal_var=False).pvalue),
                "p_MannWhitney": float(stats.mannwhitneyu(meta_sharpes, ppo_sharpes).pvalue),
                "Memmel_z": mem_ppo.get("z_stat", np.nan),
                "Memmel_p": mem_ppo.get("p_value", np.nan),
                "PSR_moy": dsr_single,
            })

            if split == "test":
                fig, ax = plt.subplots(figsize=(7.5, 4.5))
                ax.boxplot([ppo_sharpes, meta_sharpes], tick_labels=["PPO-MLP BASE", MODEL_NAME], showmeans=True)
                for ref_name, col, ls in (
                    ("1/N mensuel", "tab:orange", "--"),
                    ("1/5 stratégies (statique)", "tab:green", "-."),
                    ("Yang et al. (2020) 63j", "tab:red", ":"),
                ):
                    sub = df[df.config == ref_name]
                    if len(sub) > 0:
                        val_sr = float(sub["Sharpe"].iloc[0])
                        ax.axhline(val_sr, color=col, ls=ls, lw=1.5, label=f"{ref_name} ({val_sr:.2f})")
                ax.set_ylabel("Sharpe (test 2022–2026)")
                ax.set_title("Exp. 10 — Meta-PPO (5 stratégies) vs contrôles (test)")
                ax.grid(alpha=0.3)
                ax.legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(OUT / "sharpe_comparison_test.png", dpi=130, bbox_inches="tight")
                plt.close(fig)

    if stat_rows:
        st_df = pd.DataFrame(stat_rows).round(4)
        st_df.to_csv(OUT / "stats_comparison.csv", index=False)
        print(f"\n=== {EXP} / tests statistiques ===\n{st_df.to_string(index=False)}")

    # Figure des méta-poids sur les 5 stratégies (seed 0) si le checkpoint existe
    ckpt0 = CKPT / EXP / "meta_ppo_s0.zip"
    vn0 = CKPT / EXP / "vecnorm_s0.pkl"
    if ckpt0.exists() and vn0.exists():
        precomp, meta_feats, _ = build_meta_features(ds, fee=FEE)
        start, end = split_bounds(ds["dates"], "test")
        dummy = DummyVecEnv([lambda: MetaPortfolioEnv(
            ds["open"], ds["close"], ds["rf"],
            meta_features=meta_feats,
            strategy_weights=precomp["target_weights"],
            fee=FEE, tau=TAU, rebal_freq=REBAL,
            start=start, end=end,
        )])
        vec_norm = VecNormalize.load(str(vn0), dummy)
        vec_norm.training = False
        vec_norm.norm_reward = False
        model = PPO.load(ckpt0)
        o0 = _evaluate_meta_ppo(model, vec_norm, ds, precomp, meta_feats, split="test")
        plot_weights(o0["meta_alpha"], ds["dates"][o0["meta_t"]], list(META_STRATEGIES)).savefig(
            OUT / "meta_weights_seed0_test.png", dpi=130, bbox_inches="tight"
        )
        plt.close("all")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Exp. 10 : Méta-Allocation RL mensuelle + Yang et al. (2020)")
    ap.add_argument("--stage", choices=("final", "wf", "all"), default="all")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS)
    ap.add_argument("--n-jobs", type=int, default=default_jobs())
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    if not args.report_only:
        OUT.mkdir(parents=True, exist_ok=True)
        write_manifest(OUT / "manifest.json", exp=EXP, **vars(args), fee=FEE, tau=TAU, gamma=GAMMA, lr_init=LR_INIT,
                       rebal=REBAL, years=list(YEARS), train_start=TRAIN_START)
        if args.stage in ("final", "all"):
            run_final(args.seeds, args.timesteps, args.n_jobs)
        if args.stage in ("wf", "all"):
            run_walkforward(args.seeds, args.timesteps, args.n_jobs)
    report()
