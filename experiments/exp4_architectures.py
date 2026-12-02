"""Exp. 4 : comparaison d'architectures (MLP vs CNN causal dilaté vs EIIE vs LSTM), val 2019-2021, 5 seeds.

Usage : python -m experiments.exp4_architectures
"""
from experiments.best_config import BASE, variant
from experiments.runner import run_configs
from src.models.extractors import CausalCNNExtractor, EIIEExtractor

W = 20
WIN = dict(env_kwargs=dict(window=W))


def extractor(cls):
    return dict(features_extractor_class=cls, features_extractor_kwargs=dict(window=W))


CONFIGS = {
    "MLP (window=1)": BASE,
    "MLP (window=20)": variant(**WIN),
    "CNN causal (window=20)": variant(**WIN, policy_kwargs=extractor(CausalCNNExtractor)),
    "EIIE (window=20)": variant(**WIN, policy_kwargs=extractor(EIIEExtractor)),
    # la mémoire temporelle vient de l'état LSTM : observation d'un seul jour
    "LSTM (RecurrentPPO)": variant(algo="RecurrentPPO"),
}

if __name__ == "__main__":
    run_configs("exp4_architectures", CONFIGS, seeds=5, splits=("val",))
