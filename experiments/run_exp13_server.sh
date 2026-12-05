#!/usr/bin/env bash
# Exp. 13, stage PPO (serveur VLab, 18 CPU). PPO LOOSE avec / sans momentum 12-1 en feature, 30 seeds, 200k pas.
# Durée estimée : 10 ETFs = 2 configs x 30 seeds x ~3 min / 18 workers ≈ 10-12 min (+ baselines < 1 min).
# large50 (optionnel, IC ≈ 0,02 : contrôle à IC faible) : ~3,5 min par run, ≈ 12-15 min de plus.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=  # PPO-MLP est plus lent sur GPU que sur CPU
PY=${PY:-.venv/bin/python}
$PY -m experiments.exp13_factors --stage ppo --universe etf --seeds 30 --n-jobs 18 2>&1 | tee experiments/results/exp13_ppo_etf.log
# $PY -m experiments.exp13_factors --stage ppo --universe large50 --seeds 30 --n-jobs 18 2>&1 | tee experiments/results/exp13_ppo_large50.log
