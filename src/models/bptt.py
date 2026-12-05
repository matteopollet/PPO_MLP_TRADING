"""Optimisation end-to-end différentiable (BPTT) pour l'allocation de portefeuille (Phase 5, Exp. 9).

Utilise exactement le même MLP [64, 64] (Tanh) que PPO-MLP BASE sur les mêmes features (dataset.py)
et reproduit exactement la transition financière de PortfolioTradingEnv :
  1. gap overnight close[t] -> open[t+1] sur les anciens poids + rémunération cash (1 + rf[t]) -> drift
  2. rééquilibrage à open[t+1] vers w_target, frais = fee * turnover (actifs risqués uniquement)
     - en entraînement : L1 lissé sum_i (sqrt(dw_i^2 + eps) - sqrt(eps)) (C^infini, nul en 0)
     - en évaluation   : L1 exact dans PortfolioTradingEnv via step_weights()
  3. intraday open[t+1] -> close[t+1] sur les nouveaux poids (cash : 0) -> nouveau drift
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

from src.envs.portfolio_env import PortfolioTradingEnv
from src.eval.metrics import compute_metrics
from src.train import split_bounds


class BPTTPolicy(nn.Module):
    """MLP [64, 64] Tanh (identique à SB3 MlpPolicy de BASE) projetant [features_t, w_t] sur le simplexe."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: tuple[int, ...] = (64, 64), tau: float = 1.0):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden = tuple(hidden)
        self.tau = float(tau)

        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in self.hidden:
            lin = nn.Linear(in_dim, h)
            nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(lin.bias)
            layers.extend([lin, nn.Tanh()])
            in_dim = h
        head = nn.Linear(in_dim, n_actions)
        nn.init.orthogonal_(head.weight, gain=0.01)
        nn.init.zeros_(head.bias)
        layers.append(head)
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        logits = self.net(obs)
        return torch.softmax(logits / self.tau, dim=-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, device: str | torch.device = "cpu") -> np.ndarray:
        """Retourne un vecteur de poids float64 sur le simplexe (somme = 1) pour PortfolioTradingEnv."""
        self.eval()
        p_dtype = next(self.parameters()).dtype
        x = torch.as_tensor(obs, dtype=p_dtype, device=device).unsqueeze(0)
        w = self.forward(x).squeeze(0).detach().cpu().numpy().astype(np.float64)
        w = np.clip(w, 0.0, None)
        s = w.sum()
        return w / s if s > 0 else np.eye(self.n_actions, dtype=np.float64)[0]


def rollout_differentiable(
    policy: nn.Module,
    open_t: torch.Tensor,
    close_t: torch.Tensor,
    rf_t: torch.Tensor,
    feat_t: torch.Tensor,
    starts: torch.Tensor,
    length: int,
    fee: float = 0.001,
    smooth_eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Simule en parallèle B trajectoires différentiables de longueur `length`.

    Quand smooth_eps == 0.0, la transition est strictement identique pas à pas à
    PortfolioTradingEnv.step_weights (à la précision numérique près).
    """
    if length < 1:
        raise ValueError(f"length doit être >= 1, reçu {length}")
    device = open_t.device
    dtype = open_t.dtype
    p_dtype = next(policy.parameters()).dtype
    B = int(starts.shape[0])
    N = int(close_t.shape[1])

    w_curr = torch.zeros((B, N + 1), dtype=dtype, device=device)
    w_curr[:, 0] = 1.0  # départ 100 % cash, identique à PortfolioTradingEnv.reset()
    v_curr = torch.ones((B,), dtype=dtype, device=device)
    ones_col = torch.ones((B, 1), dtype=dtype, device=device)
    eps_sqrt = math.sqrt(smooth_eps) if smooth_eps > 0.0 else 0.0

    values = [v_curr]
    weights = [w_curr]
    net_returns = []
    log_returns = []
    turnovers = []
    rfs = []

    for k in range(length):
        t_idx = starts + k
        t1_idx = t_idx + 1

        obs = torch.cat([feat_t[t_idx].to(p_dtype), w_curr.to(p_dtype)], dim=-1)
        w_target = policy(obs).to(dtype)

        # 1. overnight close[t] -> open[t+1] sur les anciens poids, cash rémunéré à rf[t]
        rf_step = rf_t[t_idx]
        ov_ratio = open_t[t1_idx] / close_t[t_idx]
        y_ov = torch.cat([(1.0 + rf_step).unsqueeze(-1), ov_ratio], dim=-1)
        g_ov = (y_ov * w_curr).sum(dim=-1)
        w_drift = (y_ov * w_curr) / g_ov.unsqueeze(-1)

        # 2. rééquilibrage à open[t+1] (actifs risqués uniquement, cash exclu)
        diff = w_target[:, 1:] - w_drift[:, 1:]
        if smooth_eps > 0.0:
            turnover = (torch.sqrt(diff * diff + smooth_eps) - eps_sqrt).sum(dim=-1)
        else:
            turnover = torch.abs(diff).sum(dim=-1)
        cost = fee * turnover
        c_fac = (1.0 - cost).clamp(min=1e-6)

        # 3. intraday open[t+1] -> close[t+1] sur les nouveaux poids (cash : 1.0)
        id_ratio = close_t[t1_idx] / open_t[t1_idx]
        y_id = torch.cat([ones_col, id_ratio], dim=-1)
        g_id = (y_id * w_target).sum(dim=-1)
        w_next = (y_id * w_target) / g_id.unsqueeze(-1)

        gross = g_ov * c_fac * g_id
        v_next = v_curr * gross
        net_ret = gross - 1.0
        log_ret = torch.log(gross.clamp(min=1e-12))

        values.append(v_next)
        weights.append(w_target)
        net_returns.append(net_ret)
        log_returns.append(log_ret)
        turnovers.append(turnover)
        rfs.append(rf_step)

        w_curr = w_next
        v_curr = v_next

    return {
        "values": torch.stack(values, dim=1),          # (B, L+1)
        "weights": torch.stack(weights, dim=1),        # (B, L+1, N+1)
        "net_returns": torch.stack(net_returns, dim=1),  # (B, L)
        "log_returns": torch.stack(log_returns, dim=1),  # (B, L)
        "turnovers": torch.stack(turnovers, dim=1),    # (B, L)
        "rf": torch.stack(rfs, dim=1),                 # (B, L)
    }


def compute_bptt_loss(
    rollout: dict[str, torch.Tensor],
    loss_type: str = "sharpe",
    turnover_pen: float = 0.0,
    periods: int = 252,
) -> torch.Tensor:
    """Calcule la perte différentiable à minimiser (Sharpe négatif ou log-rendement négatif).

    Dans les deux cas, `turnover_pen` agit comme un coût additionnel par unité de turnover
    (mêmes unités que `turnover_penalty` dans PortfolioTradingEnv, ex. 0.002 ou 0.005).
    """
    if loss_type not in ("sharpe", "log"):
        raise ValueError(f"loss_type inconnu : {loss_type!r} (attendu 'sharpe' ou 'log')")
    to = rollout["turnovers"]
    if loss_type == "sharpe":
        ex = rollout["net_returns"] - rollout["rf"] - turnover_pen * to
        mean_ex = ex.mean(dim=-1)
        # variance non biaisée + epsilon pour gradient fini même si 100 % cash
        var_ex = ex.var(dim=-1, unbiased=ex.shape[-1] > 1)
        std_ex = torch.sqrt(var_ex + 1e-8)
        sharpe = (mean_ex / std_ex) * math.sqrt(periods)
        return -sharpe.mean()
    # loss_type == "log"
    return -(rollout["log_returns"] - turnover_pen * to).mean() * periods


def evaluate_bptt(
    policy: BPTTPolicy,
    ds: dict,
    split: str | None = None,
    period: tuple[str, str] | None = None,
    bounds: tuple[int, int] | None = None,
    fee: float = 0.001,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    """Évalue `policy` dans le vrai PortfolioTradingEnv (L1 exact, comptabilité float64)."""
    if bounds is not None:
        start, end = bounds
    else:
        start, end = split_bounds(ds["dates"], split, *(period or (None, None)))
    env = PortfolioTradingEnv(
        ds["open"], ds["close"], ds["rf"], ds["features"],
        fee=fee, start=start, end=end, trade_band=0.0,
    )
    obs, _ = env.reset()
    done = False
    while not done:
        w = policy.act(obs, device=device)
        obs, _, term, trunc, _ = env.step_weights(w)
        done = term or trunc
    h = env.history
    return {
        "values": np.asarray(h["value"]),
        "weights": np.asarray(h["weights"]),
        "turnover": np.asarray(h["turnover"]),
        "t": np.asarray(h["t"]),
    }


def train_bptt(
    ds: dict,
    train_bounds: tuple[int, int],
    val_bounds: tuple[int, int] | None = None,
    seed: int = 0,
    loss_type: str = "sharpe",
    lr: float = 1e-3,
    turnover_pen: float = 0.002,
    weight_decay: float = 1e-4,
    epochs: int = 60,
    seq_len: int = 252,
    batch_size: int = 16,
    steps_per_epoch: int = 8,
    fee: float = 0.001,
    tau: float = 1.0,
    smooth_eps: float = 1e-6,
    grad_clip: float = 1.0,
    patience: int | None = 16,
    eval_every: int = 2,
    device: str = "cpu",
    hidden: tuple[int, ...] = (64, 64),
) -> tuple[BPTTPolicy, dict]:
    """Entraîne BPTTPolicy sur `train_bounds` avec early stopping optionnel strict sur `val_bounds`."""
    torch.manual_seed(seed)
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    dev = torch.device(device)
    N = int(ds["close"].shape[1])
    F = int(ds["features"].shape[1])
    obs_dim = F + N + 1

    policy = BPTTPolicy(obs_dim=obs_dim, n_actions=N + 1, hidden=hidden, tau=tau).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    # Tenseurs marché sur le device (float32 suffisant pour train rapide ; eval reste en float64)
    open_t = torch.as_tensor(ds["open"], dtype=torch.float32, device=dev)
    close_t = torch.as_tensor(ds["close"], dtype=torch.float32, device=dev)
    rf_t = torch.as_tensor(ds["rf"], dtype=torch.float32, device=dev)
    feat_t = torch.as_tensor(ds["features"], dtype=torch.float32, device=dev)

    tr_start, tr_end = int(train_bounds[0]), int(train_bounds[1])
    max_len = tr_end - 1 - tr_start
    if max_len < 2:
        raise ValueError(f"Fenêtre train trop courte : {train_bounds}")
    eff_len = min(int(seq_len), max_len)
    max_start = tr_end - 1 - eff_len  # borne inclusive

    train_losses: list[float] = []
    val_sharpes: list[tuple[int, float]] = []
    best_val_sharpe = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    stale = 0

    for epoch in range(epochs):
        policy.train()
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            if max_start > tr_start:
                s_np = rng.integers(tr_start, max_start + 1, size=batch_size)
            else:
                s_np = np.full(batch_size, tr_start, dtype=np.int64)
            starts = torch.as_tensor(s_np, dtype=torch.long, device=dev)

            opt.zero_grad(set_to_none=True)
            roll = rollout_differentiable(
                policy, open_t, close_t, rf_t, feat_t,
                starts=starts, length=eff_len, fee=fee, smooth_eps=smooth_eps,
            )
            loss = compute_bptt_loss(roll, loss_type=loss_type, turnover_pen=turnover_pen)
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
            opt.step()
            ep_loss += float(loss.detach().cpu())
        sched.step()
        train_losses.append(ep_loss / steps_per_epoch)

        if val_bounds is not None and (epoch % eval_every == 0 or epoch == epochs - 1):
            o_val = evaluate_bptt(policy, ds, bounds=val_bounds, fee=fee, device=dev)
            val_sr = compute_metrics(o_val["values"], ds["rf"][o_val["t"]], o_val["turnover"])["Sharpe"]
            val_sharpes.append((epoch, float(val_sr)))
            if np.isfinite(val_sr) and val_sr > best_val_sharpe:
                best_val_sharpe = float(val_sr)
                best_epoch = epoch
                best_state = copy.deepcopy(policy.state_dict())
                stale = 0
            else:
                stale += eval_every
                if patience is not None and stale >= patience:
                    break

    if best_state is not None:
        policy.load_state_dict(best_state)
    policy.eval()

    return policy, {
        "train_losses": train_losses,
        "val_sharpes": val_sharpes,
        "best_val_sharpe": best_val_sharpe if best_state is not None else float("nan"),
        "best_epoch": best_epoch,
        "epochs_run": len(train_losses),
    }


def save_bptt(policy: BPTTPolicy, path) -> None:
    """Sauvegarde les poids et métadonnées d'architecture."""
    torch.save({
        "state_dict": policy.state_dict(),
        "obs_dim": policy.obs_dim,
        "n_actions": policy.n_actions,
        "hidden": policy.hidden,
        "tau": policy.tau,
    }, path)


def load_bptt(path, device: str = "cpu") -> BPTTPolicy:
    """Recharge un checkpoint BPTTPolicy."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    policy = BPTTPolicy(
        obs_dim=ckpt["obs_dim"],
        n_actions=ckpt["n_actions"],
        hidden=tuple(ckpt["hidden"]),
        tau=ckpt["tau"],
    ).to(device)
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()
    return policy
