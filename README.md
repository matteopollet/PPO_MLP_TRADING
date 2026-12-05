# PPO_MLP_TRADING — Stock Trading par Reinforcement Learning

Projet de groupe en IA : **allocation dynamique de portefeuille boursier par Reinforcement Learning profond (DRL) hybride et multimodal**.

## Documentation du projet
- **[Cadrage du projet (sujet, objectifs, données, métriques, expérimentations, notation)](docs/cadrage_projet_trading_rl.md)**
- **[Rapport complet de Deep Research (audité & vérifié)](docs/rapport_deep_research_trading_rl.md)**

## Modalités de notation & Livrables
- **Présentation finale (critère principal de la note) :** narration claire de la démarche, justification des choix (env, données, MDP, anti-biais), graphiques lisibles (courbes d'équité, drawdowns, allocations, tableaux multi-seeds vs baselines) et recul critique.
- **Notebook à rendre (`notebooks/demo_trading_rl.ipynb`) :** notebook Jupyter propre, commenté et exécutable de bout en bout (« Run All ») démontrant concrètement que l'environnement, l'agent `PPO` et l'évaluation face aux baselines fonctionnent. *(Le code réutilisable vit dans `src/` et est importé dans le notebook.)*

---

## Vue d'ensemble

| Axe | Choix retenu |
| :--- | :--- |
| **Environnement Phase 1 (MVP mono-actif)** | `Gym-Trading-Env` (`SPY`, actions discrètes position-cible `{-1, -0.5, 0, 0.5, 1}`) |
| **Environnement Phase 2 (Multi-actifs)** | `PortfolioTradingEnv` custom (`gymnasium.Env`, NumPy `np.float32`, exécution `Open[t+1]` + gap overnight, drift exact, frais 10 bps, cash rémunéré au taux sans risque $r_f$, simplexe $\Delta^N$ via `Box(-1, 1)` + `softmax(action / tau)`) |
| **Univers principal (zéro biais de survie)** | 10 ETFs US liquides (`SPY`, `QQQ`, `XLK`, `XLF`, `XLE`, `XLV`, `XLI`, `XLP`, `TLT`, `GLD`) + Cash |
| **Sources de données gratuites** | **Alpaca Markets API** (OHLCV 2016–2026 + News Benzinga), **Tiingo / Stooq** (OHLCV 2010–2016), **FRED API** (VIX, `DGS3MO`, `FEDFUNDS`, `T10Y2Y`, `CPIAUCSL`), **FNSPID** + **`ProsusAI/finbert`** (extension news pré-calculée hors-ligne) |
| **Algorithmes & Architectures** | `PPO`, `A2C`, `SAC`, `RecurrentPPO` (`MLP`, `1D-CNN causal dilaté`, `EIIE`, **Hybride `LightGBM` OOF $\to$ `PPO`**, *Gated Multimodal Fusion*) |
| **Évaluation** | Split chronologique **Train 2010–2018 / Val 2019–2021 / Test 2022–2026** + Walk-Forward + **5 seeds min** + 6 baselines (`VectorBT`/NumPy) |
| **Métriques (nettes de 10 bps, avec $r_f$)** | Sharpe, Sortino, Calmar, CAGR, Max Drawdown, Volatilité, Turnover, Deflated Sharpe Ratio (`DSR`) |

---

## Structure du dépôt

```text
PPO_MLP_TRADING/
├── docs/
│   ├── cadrage_projet_trading_rl.md          # Fiche de cadrage prête à présenter
│   └── rapport_deep_research_trading_rl.md   # Deep Research complète + audit
├── data/                                     # Données locales Parquet (ignorées par git)
├── src/
│   ├── data/                                 # Téléchargement (Alpaca/Tiingo/FRED/FNSPID) & features stationnaires
│   ├── envs/                                 # Gym-Trading-Env wrapper & PortfolioTradingEnv custom NumPy
│   ├── models/                               # Extracteurs PyTorch/SB3 (MLP, Causal 1D-CNN, EIIE, Gated Fusion) & LightGBM OOF
│   └── eval/                                 # Métriques (Sharpe/Calmar/DSR), 6 baselines, Walk-Forward
├── experiments/                              # Scripts d'entraînement & résultats (Exp. 1 à Exp. 6)
├── notebooks/                                # Notebook de démo/rendu exécutable de bout en bout
├── .env.example                              # Template des clés API gratuites
├── requirements.txt                          # Dépendances Python
└── README.md
```

---

## État d'avancement

- [x] Données : 10 ETFs + macro FRED, features causales, snapshot hors-ligne (`src/data/dataset.py`)
- [x] `PortfolioTradingEnv` + tests (`src/envs/portfolio_env.py`, `tests/`)
- [x] Métriques (dont DSR), 8 baselines (dont Markowitz Ledoit-Wolf et aléatoire 20 seeds), graphiques (`src/eval/`)
- [x] **Phase 2 terminée** : Exp. 2 à 6 (hors extension news), évaluation finale sur le test, notebook de démo
- [ ] Phase 1 (MVP mono-actif `Gym-Trading-Env`), sautée car l'env multi-actifs était prêt
- [x] **Phase 3 : extension news (FinBERT sur FNSPID), Exp. 6c**, calculée sur le serveur GPU de l'école
- [x] **Phase 4 : conclusions consolidées** : ablations, test et walk-forward à 30 seeds (Exp. 7), recherche de 60
  configs d'hyperparamètres (Exp. 8), sur le serveur de l'école

**Résultats et lecture critique : [docs/resultats_phase2.md](docs/resultats_phase2.md) · [docs/resultats_phase3.md](docs/resultats_phase3.md) (news) · [docs/resultats_phase4.md](docs/resultats_phase4.md) (30 seeds, hyperparamètres) · Chronologie et décisions : [docs/journal.md](docs/journal.md)**

```bash
.venv/bin/python -m pytest -q tests                      # 24 tests
.venv/bin/python -m experiments.exp2_rewards [--round2]  # Exp. 2 (val)
.venv/bin/python -m experiments.exp3_algos               # Exp. 3 (val)
.venv/bin/python -m experiments.exp4_architectures       # Exp. 4 (val)
.venv/bin/python -m experiments.exp5_hybrid              # Exp. 5 (val)
.venv/bin/python -m experiments.final_test               # config retenue sur val + test
.venv/bin/python -m experiments.exp6_robustness          # Exp. 6 a (frais) + b (walk-forward)
.venv/bin/python -m experiments.exp6c_news --n-jobs 18   # Exp. 6c news (30 seeds ; --report-only pour les figures)
.venv/bin/python -m experiments.exp7_seeds --n-jobs 18    # Exp. 7 : ablations Phase 2 à 30 seeds (val)
.venv/bin/python -m experiments.final_test --seeds 30     # test à 30 seeds -> results/final_30seeds
.venv/bin/python -m experiments.exp6_robustness --part b --seeds 30 --n-jobs 18 --out exp7_seeds/walkforward
.venv/bin/python -m experiments.exp8_hpo --n-jobs 18      # Exp. 8 : 60 configs + finale 30 seeds (--report-only)
```
Chaque script lance 5 seeds en parallèle (1 process par run) et écrit `experiments/results/<exp>/`.
Durées indicatives (12 cœurs) : Exp. 2 ≈ 3 min/tour, Exp. 3 et 4 ≈ 13 min (LSTM), Exp. 5 ≈ 1 min, final < 1 min, Exp. 6 ≈ 3 min.
Exp. 6c (120 runs) ≈ 20 min sur le serveur (quota de 18 CPU). Exp. 7 et 8 se lancent aussi sur le serveur.

Phase 3, préparation des news (une seule fois, sur le serveur GPU ; le résultat `data/snapshot/news_daily.csv.gz`
est versionné, donc l'Exp. 6c tourne ensuite hors-ligne) :
```bash
python -m src.data.news extract All_external.csv nasdaq_exteral_data.csv   # FNSPID (Hugging Face), 29 Go
LD_LIBRARY_PATH=/lib/x86_64-linux-gnu python -m src.data.news score       # FinBERT sur GPU (< 1 min sur T4)
python -m src.data.news daily
```

## Démarrage rapide

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Renseigner vos clés gratuites Alpaca / FRED / Tiingo dans .env
```

## Présentation finale

Sources des 17 diapositives (HTML/CSS, notes orateur incluses) : [`docs/presentation/`](docs/presentation/).
