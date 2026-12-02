"""Exp. 5 : hybride supervisé + RL. PPO end-to-end vs LightGBM OOF (mu_hat, sigma_hat à 5 jours) -> PPO.

Usage : python -m experiments.exp5_hybrid
"""
from experiments.best_config import variant
from experiments.runner import load_ds, run_configs

CONFIGS = {
    "PPO end-to-end": variant(),
    "LGBM->PPO (features + prévisions)": variant(features="src.models.forecast:augment"),
    "LGBM->PPO (prévisions seules)": variant(features="src.models.forecast:augment_only"),
}

if __name__ == "__main__":
    load_ds("src.models.forecast:augment")  # remplit le cache OOF avant de lancer les workers parallèles
    run_configs("exp5_hybrid", CONFIGS, seeds=5, splits=("val",))
