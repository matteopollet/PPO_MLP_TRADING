"""Encodeurs SB3 pour l'Exp. 4 (obs = features[t-W+1..t] (W x F, ligne par jour) puis poids courants (N+1)).

Colonnes de features : n_assets blocs de n_asset_feats (ordre des tickers), puis n_global features globales.
"""
import torch
import torch.nn.functional as Fn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class _WindowExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, window, n_assets, n_asset_feats, n_global, features_dim):
        super().__init__(observation_space, features_dim)
        self.W, self.N, self.K, self.G = window, n_assets, n_asset_feats, n_global
        self.F = n_assets * n_asset_feats + n_global
        assert observation_space.shape == (window * self.F + n_assets + 1,), \
            f"obs {observation_space.shape} incompatible avec window={window}, F={self.F}, N={n_assets}"

    def split(self, obs):
        """-> features (B, W, F), poids (B, N+1)."""
        return obs[:, :self.W * self.F].view(-1, self.W, self.F), obs[:, self.W * self.F:]


class CausalCNNExtractor(_WindowExtractor):
    """Conv1d causales dilatées (1, 2, 4) sur le temps, sortie du dernier pas uniquement."""

    def __init__(self, observation_space, window, n_assets=10, n_asset_feats=7, n_global=4,
                 channels=32, kernel_size=3, features_dim=64):
        super().__init__(observation_space, window, n_assets, n_asset_feats, n_global, features_dim)
        self.convs = nn.ModuleList(nn.Conv1d(self.F if i == 0 else channels, channels, kernel_size, dilation=d)
                                   for i, d in enumerate((1, 2, 4)))
        self.out = nn.Sequential(nn.Linear(channels + n_assets + 1, features_dim), nn.ReLU())

    def forward(self, obs):
        x, w = self.split(obs)
        x = x.transpose(1, 2)  # (B, F, W)
        for conv in self.convs:
            # padding à gauche uniquement : la sortie en t ne voit que t, t-1, ... (pas de fuite du futur)
            x = torch.relu(conv(Fn.pad(x, ((conv.kernel_size[0] - 1) * conv.dilation[0], 0))))
        return self.out(torch.cat([x[:, :, -1], w], dim=1))


class EIIEExtractor(_WindowExtractor):
    """EIIE (Jiang et al. 2017) : même MLP (poids partagés) appliqué à la fenêtre de chaque actif."""

    def __init__(self, observation_space, window, n_assets=10, n_asset_feats=7, n_global=4,
                 hidden=32, embed_dim=8, features_dim=64):
        super().__init__(observation_space, window, n_assets, n_asset_feats, n_global, features_dim)
        self.asset_net = nn.Sequential(nn.Linear(n_asset_feats * window, hidden), nn.ReLU(),
                                       nn.Linear(hidden, embed_dim), nn.ReLU())
        self.out = nn.Sequential(nn.Linear(n_assets * embed_dim + n_global + n_assets + 1, features_dim), nn.ReLU())

    def embed(self, obs):
        """-> embeddings par actif (B, N, embed_dim), features globales du dernier pas, poids."""
        x, w = self.split(obs)
        a = x[:, :, :self.N * self.K].reshape(-1, self.W, self.N, self.K).permute(0, 2, 3, 1)  # (B, N, K, W)
        return self.asset_net(a.flatten(2)), x[:, -1, self.N * self.K:], w

    def forward(self, obs):
        e, g, w = self.embed(obs)
        return self.out(torch.cat([e.flatten(1), g, w], dim=1))


class GatedFusionExtractor(BaseFeaturesExtractor):
    """Gated Multimodal Unit (Arevalo et al. 2017), Exp. 6c. obs = [marché (n_market), news (n_news), poids].

    h = z * tanh(W_m [marché, poids]) + (1 - z) * tanh(W_n news), z = sigmoid(W_z [marché, poids, news]) :
    le réseau apprend, à chaque pas, quelle part de la représentation vient des news.
    """

    def __init__(self, observation_space, n_market, n_news, features_dim=64):
        super().__init__(observation_space, features_dim)
        self.M, self.K = n_market, n_news
        n_w = observation_space.shape[0] - n_market - n_news
        assert n_w >= 2, f"obs {observation_space.shape} trop petite pour n_market={n_market}, n_news={n_news}"
        self.market = nn.Linear(n_market + n_w, features_dim)
        self.news = nn.Linear(n_news, features_dim)
        self.gate = nn.Linear(observation_space.shape[0], features_dim)

    def forward(self, obs):
        m = torch.cat([obs[:, :self.M], obs[:, self.M + self.K:]], dim=1)
        z = torch.sigmoid(self.gate(obs))
        return z * torch.tanh(self.market(m)) + (1 - z) * torch.tanh(self.news(obs[:, self.M:self.M + self.K]))
