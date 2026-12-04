import numpy as np
import pytest
import torch
from gymnasium import spaces
from stable_baselines3 import PPO

from src.envs.portfolio_env import PortfolioTradingEnv
from src.models.extractors import CausalCNNExtractor, EIIEExtractor, GatedFusionExtractor

N, K, G, W = 10, 7, 4, 20
F = N * K + G
EXTRACTORS = (CausalCNNExtractor, EIIEExtractor)


def space(window=W):
    return spaces.Box(-np.inf, np.inf, (window * F + N + 1,), dtype=np.float32)


def obs(b=3, window=W, seed=0):
    return torch.randn(b, window * F + N + 1, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("cls", EXTRACTORS)
@pytest.mark.parametrize("window", (1, W))
def test_shapes_and_determinism(cls, window):
    ext = cls(space(window), window=window, features_dim=16)
    x = obs(window=window)
    y = ext(x)
    assert y.shape == (3, 16) and torch.equal(y, ext(x.clone()))


def test_causal_cnn_ignores_out_of_receptive_field_and_sees_last_step():
    torch.manual_seed(0)
    ext = CausalCNNExtractor(space(), window=W)
    x = obs(b=1)
    y = ext(x)
    # champ réceptif = 1 + 2 * (1 + 2 + 4) = 15 jours : les 5 plus anciens n'ont aucun effet
    x_old = x.clone(); x_old[:, :5 * F] += 10
    assert torch.allclose(ext(x_old), y)
    x_new = x.clone(); x_new[:, (W - 1) * F:W * F] += 10
    assert not torch.allclose(ext(x_new), y)


def test_eiie_permutation_equivariant():
    torch.manual_seed(0)
    ext = EIIEExtractor(space(), window=W)
    x = obs()
    i, j = 2, 7
    f = x[:, :W * F].view(-1, W, F).clone()
    bi, bj = f[:, :, i * K:(i + 1) * K].clone(), f[:, :, j * K:(j + 1) * K].clone()
    f[:, :, i * K:(i + 1) * K], f[:, :, j * K:(j + 1) * K] = bj, bi
    e, _, _ = ext.embed(x)
    e2, _, _ = ext.embed(torch.cat([f.flatten(1), x[:, W * F:]], dim=1))
    perm = list(range(N)); perm[i], perm[j] = j, i
    assert torch.allclose(e2, e[:, perm])


def test_bad_window_raises():
    with pytest.raises(AssertionError, match="window"):
        EIIEExtractor(space(5), window=W)


@pytest.mark.parametrize("cls", EXTRACTORS)
def test_ppo_smoke(cls):
    T = 150
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0))
    env = PortfolioTradingEnv(close * np.exp(rng.normal(0, 0.005, (T, N))), close, np.full(T, 1e-4),
                              rng.normal(size=(T, F)), window=W, random_start=True, episode_len=50)
    model = PPO("MlpPolicy", env, n_steps=256, batch_size=64, seed=0,
                policy_kwargs=dict(features_extractor_class=cls, features_extractor_kwargs=dict(window=W),
                                   net_arch=[32, 32]))
    model.learn(512)
    a, _ = model.predict(env.reset()[0], deterministic=True)
    assert a.shape == (N + 1,) and np.isfinite(a).all()


def test_gated_fusion_shapes_and_news_path():
    M, K, N = 74, 30, 10
    space = spaces.Box(-np.inf, np.inf, (M + K + N + 1,), dtype=np.float32)
    ex = GatedFusionExtractor(space, n_market=M, n_news=K)
    obs = torch.randn(4, M + K + N + 1)
    out = ex(obs)
    assert out.shape == (4, 64) and torch.isfinite(out).all()
    obs2 = obs.clone()
    obs2[:, M:M + K] += 1.0  # changer uniquement les news doit changer la sortie
    assert not torch.allclose(ex(obs2), out)
