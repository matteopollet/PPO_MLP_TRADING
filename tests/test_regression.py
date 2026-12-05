"""Non-régression : mini PPO (1 seed, 2048 pas) sur le dataset hors ligne, évalué sur la validation.

(a) Déterminisme : deux entraînements avec la même seed donnent exactement les mêmes métriques (même machine).
(b) Référence : Sharpe et valeur finale comparés à tests/regression_reference.json, avec tolérance relative REL_TOL.
    La référence est générée sur macOS arm64. Linux (CI x86_64, Docker) n'utilise pas les mêmes noyaux flottants
    (BLAS, SIMD) : l'égalité exacte entre plateformes n'est pas garantie, seule la tolérance l'est
    (écart relatif mesuré sous Docker Linux aarch64 : ~1e-6).

Régénérer la référence (après un changement voulu de l'env, de la récompense ou des versions) :
    UPDATE_REGRESSION=1 pytest tests/test_regression.py
"""
import json
import os
from pathlib import Path

import pytest
import torch

from experiments.runner import load_ds
from src.eval.metrics import compute_metrics
from src.train import make_env, run_agent, train_agent

REF = Path(__file__).with_name("regression_reference.json")
SEED, TIMESTEPS = 0, 2048
ALGO_KW = dict(n_steps=512, batch_size=64)  # 4 rollouts x 10 époques : quelques secondes
# 1000x la dérive inter-plateformes observée (~1e-6 après 320 pas de gradient), et 50x sous l'effet d'un vrai
# changement : la seed 1 ou 2 bouge le Sharpe de 5 à 13 %, la valeur finale de 4-5 %
REL_TOL = 1e-3


def _run(ds):
    model = train_agent(ds, "PPO", SEED, TIMESTEPS, algo_kwargs=ALGO_KW)
    o = run_agent(model, make_env(ds, "val"))
    return compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])


@pytest.fixture(scope="module")
def runs():
    torch.set_num_threads(1)  # réductions multi-threads non déterministes
    ds = load_ds()
    return _run(ds), _run(ds)


def test_same_seed_same_metrics(runs):
    assert runs[0] == runs[1]


def test_matches_reference(runs):
    m = {k: float(runs[0][k]) for k in ("Sharpe", "Final value")}
    if os.environ.get("UPDATE_REGRESSION") == "1":
        REF.write_text(json.dumps({"seed": SEED, "timesteps": TIMESTEPS, **ALGO_KW, **m}, indent=2) + "\n")
        pytest.skip(f"référence régénérée : {REF.name}")
    ref = json.loads(REF.read_text())
    for k, v in m.items():
        assert v == pytest.approx(ref[k], rel=REL_TOL), k
