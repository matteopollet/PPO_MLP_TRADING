"""Tests unitaires rapides pour la Phase 5 (Exp. 9 BPTT & Exp. 10 Meta-RL / Yang et al. 2020)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from gymnasium.utils.env_checker import check_env as gym_check_env

from experiments.exp9_bptt import _memmel_sharpe_test
from experiments.exp10_meta import linear_schedule
from src.envs.meta_env import MetaPortfolioEnv, build_meta_features
from src.envs.portfolio_env import PortfolioTradingEnv
from src.eval.baselines import run_policy
from src.eval.yang_ensemble import (
    META_STRATEGIES,
    equal_five_policy,
    precompute_base_strategies,
    yang_ensemble_policy,
    yang_meta_weights,
)
from src.models.bptt import (
    BPTTPolicy,
    compute_bptt_loss,
    evaluate_bptt,
    load_bptt,
    rollout_differentiable,
    save_bptt,
    train_bptt,
)


def _synthetic_ds(T: int = 360, N: int = 4, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=T)
    tickers = [f"ETF{i}" for i in range(N)]
    drift = np.linspace(0.0002, 0.0006, N)
    close = 100.0 * np.exp(np.cumsum(rng.normal(drift, 0.01, (T, N)), axis=0))
    open_ = close * np.exp(rng.normal(0.0, 0.003, (T, N)))
    rf = np.full(T, 0.0001) + rng.uniform(0.0, 5e-5, T)

    # Features synthétiques incluant les 4 colonnes macro attendues par MetaPortfolioEnv
    asset_feats = rng.normal(0.0, 1.0, (T, N * 2))
    vix_z = np.clip(rng.normal(0.0, 1.0, T), -4.0, 4.0)
    vix_chg5 = np.clip(rng.normal(0.0, 1.0, T), -4.0, 4.0)
    t10y2y = np.cumsum(rng.normal(0.0, 0.02, T))
    dgs3mo = np.clip(1.0 + np.cumsum(rng.normal(0.0, 0.01, T)), 0.0, 4.0)
    feats = np.column_stack([asset_feats, vix_z, vix_chg5, t10y2y, dgs3mo]).clip(-5.0, 5.0).astype(np.float32)
    fnames = [f"f_{i}" for i in range(N * 2)] + ["vix_z", "vix_chg5", "t10y2y", "dgs3mo"]
    return {
        "dates": dates,
        "tickers": tickers,
        "open": open_.astype(np.float32),
        "close": close.astype(np.float32),
        "rf": rf.astype(np.float32),
        "features": feats,
        "feature_names": fnames,
    }


# ---------------------------------------------------------------------------
# Exp. 9 : BPTT différentiable
# ---------------------------------------------------------------------------

def test_bptt_matches_portfolio_env_step_by_step():
    """La transition différentiable BPTT (smooth_eps=0) reproduit PortfolioTradingEnv à < 1e-5 près."""
    ds = _synthetic_ds(T=80, N=4, seed=7)
    start, end = 5, 65
    length = end - 1 - start
    fee = 0.001

    torch.manual_seed(42)
    obs_dim = ds["features"].shape[1] + ds["close"].shape[1] + 1
    policy = BPTTPolicy(obs_dim=obs_dim, n_actions=ds["close"].shape[1] + 1, hidden=(64, 64), tau=1.0)
    policy.eval()

    # Rollout de référence dans le vrai PortfolioTradingEnv (float64, L1 exact)
    ref = evaluate_bptt(policy, ds, bounds=(start, end), fee=fee, device="cpu")

    # 1. Comparaison en float32 (< 1e-5 sur toute la trajectoire)
    with torch.no_grad():
        roll32 = rollout_differentiable(
            policy,
            torch.as_tensor(ds["open"], dtype=torch.float32),
            torch.as_tensor(ds["close"], dtype=torch.float32),
            torch.as_tensor(ds["rf"], dtype=torch.float32),
            torch.as_tensor(ds["features"], dtype=torch.float32),
            starts=torch.tensor([start], dtype=torch.long),
            length=length,
            fee=fee,
            smooth_eps=0.0,
        )
    v32 = roll32["values"][0].numpy()
    w32 = roll32["weights"][0].numpy()
    to32 = roll32["turnovers"][0].numpy()

    assert np.max(np.abs(v32 - ref["values"])) < 1e-5
    assert np.max(np.abs(w32 - ref["weights"])) < 1e-5
    assert np.max(np.abs(to32 - ref["turnover"][1:])) < 1e-5

    # 2. Comparaison en float64 complet (identité financière exacte < 1e-12)
    policy64 = BPTTPolicy(obs_dim=obs_dim, n_actions=ds["close"].shape[1] + 1, hidden=(64, 64), tau=1.0).double()
    policy64.load_state_dict({k: v.double() for k, v in policy.state_dict().items()})
    policy64.eval()
    ref64 = evaluate_bptt(policy64, ds, bounds=(start, end), fee=fee, device="cpu")
    with torch.no_grad():
        roll64 = rollout_differentiable(
            policy64,
            torch.as_tensor(ds["open"], dtype=torch.float64),
            torch.as_tensor(ds["close"], dtype=torch.float64),
            torch.as_tensor(ds["rf"], dtype=torch.float64),
            torch.as_tensor(ds["features"], dtype=torch.float64),
            starts=torch.tensor([start], dtype=torch.long),
            length=length,
            fee=fee,
            smooth_eps=0.0,
        )
    assert np.max(np.abs(roll64["values"][0].numpy() - ref64["values"])) < 1e-12


def test_bptt_gradients_and_loss_decrease(tmp_path):
    """Un mini entraînement BPTT (2 epochs sur 60 jours) a des gradients finis non nuls et fait baisser la loss."""
    ds = _synthetic_ds(T=70, N=3, seed=11)
    obs_dim = ds["features"].shape[1] + 4

    for loss_type in ("sharpe", "log"):
        torch.manual_seed(0)
        pol = BPTTPolicy(obs_dim=obs_dim, n_actions=4, hidden=(64, 64))
        open_t = torch.as_tensor(ds["open"], dtype=torch.float32)
        close_t = torch.as_tensor(ds["close"], dtype=torch.float32)
        rf_t = torch.as_tensor(ds["rf"], dtype=torch.float32)
        feat_t = torch.as_tensor(ds["features"], dtype=torch.float32)
        starts = torch.tensor([0, 5], dtype=torch.long)

        roll0 = rollout_differentiable(pol, open_t, close_t, rf_t, feat_t, starts, length=55, fee=0.001, smooth_eps=1e-6)
        loss0 = compute_bptt_loss(roll0, loss_type=loss_type, turnover_pen=0.002)
        loss0.backward()

        grad_norms = [float(p.grad.norm()) for p in pol.parameters() if p.grad is not None]
        assert len(grad_norms) == sum(1 for _ in pol.parameters())
        assert all(np.isfinite(g) for g in grad_norms)
        assert sum(grad_norms) > 0.0

        # 2 epochs rapides sur 60 jours synthétiques : la loss doit diminuer
        opt = torch.optim.AdamW(pol.parameters(), lr=2e-2, weight_decay=1e-4)
        losses = [float(loss0.detach())]
        for _ in range(2):
            opt.zero_grad()
            roll = rollout_differentiable(pol, open_t, close_t, rf_t, feat_t, starts, length=55, fee=0.001, smooth_eps=1e-6)
            l = compute_bptt_loss(roll, loss_type=loss_type, turnover_pen=0.002)
            l.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
            losses.append(float(l.detach()))
        assert losses[-1] < losses[0], f"{loss_type}: loss n'a pas diminué ({losses})"

    # Smoke test train_bptt + save/load round-trip
    pol_tr, info = train_bptt(
        ds, train_bounds=(0, 50), val_bounds=(50, 70),
        seed=0, loss_type="sharpe", lr=1e-2, epochs=2, seq_len=30,
        batch_size=4, steps_per_epoch=2, eval_every=1, device="cpu",
    )
    assert info["epochs_run"] == 2
    p_ckpt = tmp_path / "bptt_test.pt"
    save_bptt(pol_tr, p_ckpt)
    pol_re = load_bptt(p_ckpt)
    o1 = evaluate_bptt(pol_tr, ds, bounds=(50, 70))
    o2 = evaluate_bptt(pol_re, ds, bounds=(50, 70))
    assert np.allclose(o1["values"], o2["values"], atol=1e-12)


# ---------------------------------------------------------------------------
# Exp. 10 : Yang et al. (2020) & MetaPortfolioEnv
# ---------------------------------------------------------------------------

def test_yang_ensemble_strict_causality():
    """Perturber les prix strictement après t0 ne change aucune allocation ni rendement jusqu'à t0."""
    ds = _synthetic_ds(T=360, N=4, seed=3)
    t_cut = 300

    pre1 = precompute_base_strategies(ds["open"], ds["close"], ds["rf"], ds["tickers"], fee=0.001)

    open2 = ds["open"].copy()
    close2 = ds["close"].copy()
    rf2 = ds["rf"].copy()
    # Perturbation massive strictement après t_cut
    open2[t_cut + 1:] *= np.linspace(3.0, 0.2, 4, dtype=np.float32)
    close2[t_cut + 1:] *= np.linspace(0.25, 4.0, 4, dtype=np.float32)
    rf2[t_cut + 1:] *= 5.0

    pre2 = precompute_base_strategies(open2, close2, rf2, ds["tickers"], fee=0.001)

    assert np.allclose(pre1["target_weights"][: t_cut + 1], pre2["target_weights"][: t_cut + 1], atol=1e-12)
    assert np.allclose(pre1["strategy_values"][: t_cut + 1], pre2["strategy_values"][: t_cut + 1], atol=1e-12)
    assert np.allclose(pre1["strategy_excess"][: t_cut + 1], pre2["strategy_excess"][: t_cut + 1], atol=1e-12)

    for mode in ("argmax", "softmax"):
        for t in (260, 280, t_cut):
            a1 = yang_meta_weights(pre1["strategy_excess"], t, lookback=63, mode=mode)
            a2 = yang_meta_weights(pre2["strategy_excess"], t, lookback=63, mode=mode)
            assert np.allclose(a1, a2, atol=1e-12)
            assert np.isclose(a1.sum(), 1.0) and (a1 >= 0).all()

    # Vérification bout-en-bout dans PortfolioTradingEnv : poids identiques jusqu'au pas t_cut
    env1 = PortfolioTradingEnv(ds["open"], ds["close"], ds["rf"], ds["features"], fee=0.001, start=260, end=350)
    env2 = PortfolioTradingEnv(open2, close2, rf2, ds["features"], fee=0.001, start=260, end=350)
    out1 = run_policy(env1, yang_ensemble_policy(pre1, lookback=63, mode="argmax"))
    out2 = run_policy(env2, yang_ensemble_policy(pre2, lookback=63, mode="argmax"))
    # Les indices t <= t_cut correspondent aux (t_cut - 260) premiers pas exécutés
    k_cut = t_cut - 260
    assert np.allclose(out1["values"][: k_cut + 1], out2["values"][: k_cut + 1], atol=1e-12)
    assert np.allclose(out1["weights"][: k_cut + 1], out2["weights"][: k_cut + 1], atol=1e-12)


def test_yang_picks_cash_in_bear_market():
    """En marché baissier continu (tous les actifs risqués perdent), Yang argmax choisit Cash (Sharpe=0)."""
    T = 120
    ex = np.full((T, len(META_STRATEGIES)), -0.005, dtype=np.float64)
    ex[:, 0] = 0.0  # Cash : excès de rendement nul
    alpha = yang_meta_weights(ex, t=100, lookback=63, mode="argmax")
    assert alpha[0] == 1.0 and alpha[1:].sum() == 0.0


def test_meta_env_check_env_truncated_and_parity():
    """MetaPortfolioEnv passe gymnasium check_env, renvoie terminated=False/truncated=True,
    reproduit exactement 1/5 statique et permet d'atteindre les coins du simplexe."""
    ds = _synthetic_ds(T=360, N=4, seed=5)
    precomp, meta_feats, _ = build_meta_features(ds, fee=0.001)

    env = MetaPortfolioEnv(
        ds["open"], ds["close"], ds["rf"],
        meta_features=meta_feats,
        strategy_weights=precomp["target_weights"],
        fee=0.001, start=260, end=355,
    )
    gym_check_env(env, skip_render_check=True)

    # Vérifie terminated=False et truncated=True en fin d'épisode + bornes [-5, 5]
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    steps = 0
    while True:
        obs, r, terminated, truncated, info = env.step(np.zeros(5, dtype=np.float32))
        assert env.observation_space.contains(obs)
        assert np.isfinite(r)
        assert terminated is False
        steps += 1
        if truncated:
            break
    assert steps >= 4
    assert env.t == env.last

    # Identité financière exacte avec equal_five_policy dans PortfolioTradingEnv !
    ref_env = PortfolioTradingEnv(ds["open"], ds["close"], ds["rf"], ds["features"], fee=0.001, start=260, end=355)
    ref = run_policy(ref_env, equal_five_policy(precomp, rebal=21))
    assert np.allclose(env.history["value"], ref["values"], atol=1e-12)
    assert np.allclose(env.history["turnover"], ref["turnover"], atol=1e-12)

    # Pas de bande rigide ni de compression artificielle : un coin de Box(-1, 1) met > 99 % sur Cash
    env.reset(seed=0)
    _, _, _, _, info_cash = env.step(np.array([1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32))
    assert info_cash["alpha"][0] > 0.99


def test_meta_env_strict_causality():
    """Perturber le marché après t_cut ne change ni les meta_features ni les observations jusqu'à t_cut."""
    ds1 = _synthetic_ds(T=360, N=4, seed=9)
    t_cut = 310
    ds2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ds1.items()}
    ds2["open"][t_cut + 1:] *= 2.5
    ds2["close"][t_cut + 1:] *= 0.4
    ds2["rf"][t_cut + 1:] *= 3.0
    ds2["features"][t_cut + 1:] *= -2.0

    pre1, f1, _ = build_meta_features(ds1, fee=0.001)
    pre2, f2, _ = build_meta_features(ds2, fee=0.001)
    assert np.allclose(f1[: t_cut + 1], f2[: t_cut + 1], atol=1e-6)

    env1 = MetaPortfolioEnv(ds1["open"], ds1["close"], ds1["rf"], f1, pre1["target_weights"], start=260, end=355)
    env2 = MetaPortfolioEnv(ds2["open"], ds2["close"], ds2["rf"], f2, pre2["target_weights"], start=260, end=355)
    o1, _ = env1.reset(seed=0)
    o2, _ = env2.reset(seed=0)
    assert np.allclose(o1, o2, atol=1e-6)

    act = np.array([0.2, 0.8, -0.4, 0.1, 1.2], dtype=np.float32)
    # 2 pas mensuels (42 jours : 260 -> 281 -> 302 <= t_cut=310)
    for _ in range(2):
        o1, r1, _, _, i1 = env1.step(act)
        o2, r2, _, _, i2 = env2.step(act)
        assert env1.t <= t_cut
        assert np.allclose(o1, o2, atol=1e-6)
        assert np.isclose(r1, r2, atol=1e-10)
        assert np.isclose(i1["value"], i2["value"], atol=1e-10)


def test_memmel_and_linear_schedule():
    """Sanity checks pour le test de Memmel (fallback) et le schedule linéaire de LR."""
    rng = np.random.default_rng(0)
    r1 = rng.normal(0.0005, 0.01, 500)
    same = _memmel_sharpe_test(r1, r1)
    assert same["delta_sr"] == 0.0 and same["p_value"] == 1.0

    r2 = rng.normal(-0.002, 0.01, 500)
    diff = _memmel_sharpe_test(r1, r2)
    assert diff["delta_sr"] > 0.0 and diff["p_value"] < 0.01

    sched = linear_schedule(3e-4)
    assert np.isclose(sched(1.0), 3e-4)
    assert np.isclose(sched(0.5), 1.5e-4)
    assert np.isclose(sched(0.0), 0.0)


def test_meta_ppo_vecnormalize_frozen_eval():
    """Smoke test rapide : PPO + VecNormalize(norm_obs=False, norm_reward=True) avec stats figées en eval."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from experiments.exp10_meta import _evaluate_meta_ppo

    ds = _synthetic_ds(T=360, N=4, seed=13)
    precomp, meta_feats, _ = build_meta_features(ds, fee=0.001)
    vec = DummyVecEnv([lambda: MetaPortfolioEnv(
        ds["open"], ds["close"], ds["rf"], meta_feats, precomp["target_weights"],
        fee=0.001, start=100, end=260, random_start=False,
    )])
    vec_norm = VecNormalize(vec, norm_obs=False, norm_reward=True, gamma=0.95)
    model = PPO("MlpPolicy", vec_norm, n_steps=16, batch_size=8, n_epochs=1,
                learning_rate=linear_schedule(3e-4), seed=0, verbose=0)
    model.learn(total_timesteps=32)

    ret_count_before = float(vec_norm.ret_rms.count)
    ret_mean_before = float(vec_norm.ret_rms.mean)
    o = _evaluate_meta_ppo(model, vec_norm, ds, precomp, meta_feats,
                           period=(str(ds["dates"][260].date()), str(ds["dates"][355].date())))
    assert float(vec_norm.ret_rms.count) == ret_count_before
    assert float(vec_norm.ret_rms.mean) == ret_mean_before
    assert len(o["values"]) == 96
    assert np.all(np.isfinite(o["values"]))
    assert np.allclose(o["meta_alpha"].sum(axis=1), 1.0, atol=1e-6)


def test_real_snapshot_meta_and_bptt_shapes():
    """Vérifie compatibilité exacte avec le vrai snapshot ETF hors-ligne (zéro entraînement)."""
    from src.data.dataset import build_dataset

    ds = build_dataset()
    precomp, meta_feats, names = build_meta_features(ds, fee=0.001)
    T, N = ds["close"].shape
    assert precomp["target_weights"].shape == (T, 5, N + 1)
    assert meta_feats.shape == (T, 27) and len(names) == 27
    assert np.all(np.isfinite(meta_feats))
    assert float(meta_feats.min()) >= -5.0 and float(meta_feats.max()) <= 5.0
    assert np.allclose(precomp["target_weights"].sum(axis=-1), 1.0, atol=1e-6)

