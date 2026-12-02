"""Exp. 3 : comparaison d'algorithmes RL à configuration d'env identique (BASE), val 2019-2021, 5 seeds.

Usage : python -m experiments.exp3_algos
"""
from experiments.best_config import variant
from experiments.runner import run_configs

CONFIGS = {
    "PPO": variant(),
    "A2C": variant(algo="A2C"),
    # shortcut: SAC fait 1 gradient step par pas d'env (~20x plus lent que PPO) -> 60k pas au lieu de 200k
    "SAC": variant(algo="SAC", timesteps=60_000),
    "RecurrentPPO (LSTM)": variant(algo="RecurrentPPO"),
}

if __name__ == "__main__":
    run_configs("exp3_algos", CONFIGS, seeds=5, splits=("val",))
