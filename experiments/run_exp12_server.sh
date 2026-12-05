#!/usr/bin/env bash
# Exp. 12, étage PPO (serveur VLab, 18 CPU) : PPO LOOSE + BASE sur large50 x H {5, 21} x IC {0 ; 0,05 ; 0,10 ; 0,20},
# frais 10 bps, 30 seeds x 200k pas = 480 runs. Durée estimée : ~1 h 30 (≈ 3 min par run sur un cœur serveur,
# 480 / 18 ≈ 27 vagues, + baselines large50). Puis rapport complet (oracle + PPO) en quelques secondes.
# Lancement depuis la racine du dépôt :  nohup bash experiments/run_exp12_server.sh > exp12_ppo.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=  # PPO-MLP est plus lent sur le T4 que sur CPU
PY=${PY:-.venv/bin/python}
time "$PY" -m experiments.exp12_ic_breadth --stage ppo --seeds 30 --n-jobs 18
