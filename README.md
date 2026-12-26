# PPO_MLP_TRADING — Allocation de portefeuille par Reinforcement Learning

Projet de groupe en IA : **allocation dynamique de portefeuille boursier par Deep RL (PPO et variantes), hybride et multimodal**, évaluée sans biais de look-ahead sur 30 seeds face à des baselines.

## Livrables

- **Présentation finale** (critère principal) : 22 diapositives HTML dans [`docs/presentation/`](docs/presentation/), voir [Présentation](#présentation).
- **Notebook** [`notebooks/demo_trading_rl.ipynb`](notebooks/demo_trading_rl.ipynb) : exécutable de bout en bout hors-ligne (« Run All »), importe le code de `src/`.

## Documentation

- [Cadrage du projet](docs/cadrage_projet_trading_rl.md) · [Rapport Deep Research](docs/rapport_deep_research_trading_rl.md) · [Journal (chronologie & décisions)](docs/journal.md)
- [Fiche soutenance : questions pièges & minutage](docs/qa_soutenance.md)
- [Paper trading quotidien de la politique figée](docs/paper_trading.md)

## Phases et résultats

| Phase | Contenu | Résultats |
| :--- | :--- | :--- |
| 2 | Exp. 2 à 6 : récompenses, algos, architectures, hybride LightGBM, robustesse frais & walk-forward, test final (5 seeds) | [resultats_phase2.md](docs/resultats_phase2.md) |
| 3 | News FNSPID + FinBERT, Exp. 6c (30 seeds) | [resultats_phase3.md](docs/resultats_phase3.md) |
| 4 | Exp. 7 (ablations à 30 seeds, Holm), test final et walk-forward 30 seeds, Exp. 8 (HPO 60 configs) | [resultats_phase4.md](docs/resultats_phase4.md) |
| 5 | Diagnostics post-hoc, Exp. 9 (BPTT vs PPO), Exp. 10 (Meta-PPO mensuel + Yang et al. 2020) | [resultats_phase5.md](docs/resultats_phase5.md) |
| 6 | Exp. 11 (contrôle positif, signal synthétique d'IC 0 à 0,5), dissection de la politique, règle VIX | [resultats_phase6.md](docs/resultats_phase6.md) |
| 7A | Exp. 12 : seuil d'IC selon largeur (`etf` / `large50`), horizon, frais ; PPO sur large50 | [resultats_phase7a.md](docs/resultats_phase7a.md) |
| 7B | Exp. 13 : IC des facteurs de prix documentés, règle tilt, PPO ± momentum 12-1 | [resultats_phase7b.md](docs/resultats_phase7b.md) |

## Vue d'ensemble

| Axe | Choix retenu |
| :--- | :--- |
| **Environnement** | `PortfolioTradingEnv` (`gymnasium.Env`, NumPy) : exécution `Open[t+1]` + gap overnight, drift exact, frais 10 bps, cash rémunéré à $r_f$, simplexe via `softmax(action / tau)` et bande de non-rebalancement |
| **Univers** | Principal : 10 ETFs US (`SPY`, `QQQ`, `XLK`, `XLF`, `XLE`, `XLV`, `XLI`, `XLP`, `TLT`, `GLD`) + Cash, sans biais de survie. News (Phase 3) : 10 actions US. Largeur (Phase 7) : `large50`, 50 plus grosses capitalisations US fin 2009 (biais du survivant documenté) |
| **Données** | Yahoo Finance + FRED CSV (`VIXCLS`, `DGS3MO`, `T10Y2Y`), FNSPID + `ProsusAI/finbert`, figés dans `data/snapshot/*.csv.gz` (aucune clé API) |
| **Modèles** | `PPO`, `A2C`, `SAC`, `RecurrentPPO` ; extracteurs MLP, 1D-CNN causal, EIIE, Gated Fusion ; hybride LightGBM OOF → PPO ; BPTT-MLP, Meta-PPO, Yang et al. |
| **Évaluation** | Train 2011–2018 / Val 2019–2021 / Test 2022–2026, walk-forward annuel, 30 seeds, 8 baselines NumPy + contrôles (`1/11`, `10/11+Cash`, Yang) |
| **Métriques** (nettes de frais) | Sharpe, Sortino, Calmar, CAGR, Max Drawdown, volatilité, turnover, DSR, PSR, Welch/Holm, Memmel, Politis–Romano |

## Structure du dépôt

```text
docs/            cadrage, journal, résultats par phase, Q&A, présentation/
data/snapshot/   snapshots hors-ligne versionnés (market, stocks, news)
src/data/        téléchargement, news FinBERT, features causales
src/envs/        PortfolioTradingEnv, MetaPortfolioEnv
src/models/      extracteurs SB3, LightGBM OOF, BPTT
src/eval/        métriques, baselines, Yang et al., graphiques
src/train.py     entraînement SB3 unifié
experiments/     scripts exp2 à exp13, diagnostics, final_test, paper trading, résultats
notebooks/       notebook de démo
tests/           79 tests pytest (lancés en CI)
```

## Démarrage rapide (hors-ligne)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests
jupyter notebook notebooks/demo_trading_rl.ipynb   # puis Run All
```

Le notebook lit uniquement `data/snapshot/` et `experiments/results/` : aucun accès réseau.

## Lancer les expériences

Tous les scripts écrivent dans `experiments/results/<exp>/` ; `--report-only` régénère les figures sans réentraîner.

```bash
python -m experiments.exp2_rewards [--round2]       # Phase 2 (val, 5 seeds)
python -m experiments.exp3_algos
python -m experiments.exp4_architectures
python -m experiments.exp5_hybrid
python -m experiments.final_test [--seeds 30]       # config retenue, val + test
python -m experiments.exp6_robustness               # frais + walk-forward
python -m experiments.exp6c_news --n-jobs 18        # Phase 3
python -m experiments.exp7_seeds --n-jobs 18        # Phase 4
python -m experiments.exp8_hpo --n-jobs 18
python -m experiments.exp_diagnostics --ckpt-dir experiments/checkpoints/final_30seeds  # Phase 5
python -m experiments.exp9_bptt --seeds 30 --n-jobs 18 --device cpu
python -m experiments.exp10_meta --seeds 30 --n-jobs 18
python -m experiments.exp11_synthetic_ic --seeds 30 --n-jobs 18                        # Phase 6
python -m experiments.exp_dissection
python -m experiments.exp12_ic_breadth --stage oracle --n-jobs 4   # Phase 7 (PPO : experiments/run_exp12_server.sh)
python -m experiments.exp13_factors                                 #          (PPO : experiments/run_exp13_server.sh)
```

Les runs à 30 seeds tournent sur le serveur de l'école (18 CPU). Préparation des news (une seule fois, résultat versionné) :

```bash
python -m src.data.news extract All_external.csv nasdaq_exteral_data.csv
LD_LIBRARY_PATH=/lib/x86_64-linux-gnu python -m src.data.news score   # FinBERT sur GPU
python -m src.data.news daily
```

## Reproductibilité

- **Versions figées** : `requirements.lock` (Python 3.12), installé par la CI, `make install` et Docker.
- **Makefile** : `make test`, `make smoke` (non-régression), `make reports` (tableaux et figures Exp. 6c à 13 depuis les CSV), `make final` (réentraîne le test final, identique au bit près sur la même machine), `make paper` (un pas de paper trading).
- **Traçabilité** : chaque run écrit un manifeste JSON (commit, config, seed, hash des snapshots, versions, métriques) à côté de son checkpoint, et chaque expérience un `experiments/results/<exp>/manifest.json`.
- **Non-régression** : `tests/test_regression.py` compare un mini PPO à `tests/regression_reference.json` ; après un changement voulu, `UPDATE_REGRESSION=1 pytest tests/test_regression.py`.
- **Docker** : `docker build -t ppo-mlp-trading . && docker run --rm ppo-mlp-trading`.

## Présentation

22 diapositives (20 + 2 backup Q&A) dans [`docs/presentation/`](docs/presentation/).

- Ouvrir `docs/presentation/presentation_standalone.html` dans un navigateur (régénérer avec `python docs/presentation/build_standalone.py`). Flèches / Espace pour naviguer, `N` pour les notes orateur.
- PDF : Imprimer → Enregistrer en PDF, paysage, graphiques d'arrière-plan activés.
