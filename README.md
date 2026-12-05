# PPO_MLP_TRADING — Stock Trading par Reinforcement Learning

Projet de groupe en IA : **allocation dynamique de portefeuille boursier par Reinforcement Learning profond (DRL) hybride et multimodal**.

## Documentation du projet
- **[Cadrage du projet (sujet, objectifs, données, métriques, expérimentations, notation)](docs/cadrage_projet_trading_rl.md)**
- **[Rapport complet de Deep Research (audité & vérifié)](docs/rapport_deep_research_trading_rl.md)**
- **[Journal du projet (chronologie & décisions)](docs/journal.md)**
- **Résultats détaillés :** [Phase 2 (ablations & test)](docs/resultats_phase2.md) · [Phase 3 (news FinBERT)](docs/resultats_phase3.md) · [Phase 4 (30 seeds & HPO)](docs/resultats_phase4.md) · [Phase 5 exploratoire (diagnostics, BPTT & méta-allocation)](docs/resultats_phase5.md) · [Phase 6 (contrôle positif & dissection)](docs/resultats_phase6.md) · [Phase 7A (seuil d'IC : largeur, horizon, frais)](docs/resultats_phase7a.md) · [Phase 7B (facteurs de prix documentés)](docs/resultats_phase7b.md)
- **[Fiche soutenance : questions pièges & minutage](docs/qa_soutenance.md)**
- **[Paper trading quotidien : politique figée « en production », registre & tableau de bord](docs/paper_trading.md)**

## Modalités de notation & Livrables
- **Présentation finale (critère principal de la note) :** narration claire de la démarche, justification des choix (env, données, MDP, anti-biais), graphiques lisibles (courbes d'équité, drawdowns, allocations, tableaux multi-seeds vs baselines) et recul critique.
- **Notebook à rendre (`notebooks/demo_trading_rl.ipynb`) :** notebook Jupyter propre, commenté et exécutable de bout en bout hors-ligne (« Run All ») démontrant concrètement que l'environnement, l'agent `PPO` et l'évaluation face aux baselines fonctionnent. *(Le code réutilisable vit dans `src/` et est importé dans le notebook.)*

---

## Vue d'ensemble

| Axe | Choix retenu |
| :--- | :--- |
| **Environnement (Multi-actifs)** | `PortfolioTradingEnv` custom (`gymnasium.Env`, NumPy `np.float32` / comptabilité de valeur `float64`, exécution `Open[t+1]` + gap overnight, drift exact, frais 10 bps, cash rémunéré au taux sans risque $r_f$, simplexe $\Delta^N$ via `Box(-1, 1)` + `softmax(action / tau)` et bande de non-rebalancement) |
| **Univers d'actifs** | **Principal (zéro biais de survie) :** 10 ETFs US liquides (`SPY`, `QQQ`, `XLK`, `XLF`, `XLE`, `XLV`, `XLI`, `XLP`, `TLT`, `GLD`) + Cash.<br>**Extension news (Phase 3) :** 10 actions US (`MRK`, `QCOM`, `KO`, `MU`, `MS`, `BIIB`, `PEP`, `ORCL`, `WFC`, `FDX`) + Cash.<br>**Largeur (Phase 7) :** `large50`, les 50 plus grosses capitalisations US fin 2009 encore cotées (biais du survivant assumé et documenté) |
| **Sources de données gratuites (sans clé API)** | **Yahoo Finance** (`yfinance`, prix ajustés Open/Close) + **FRED CSV** (`VIXCLS`, `DGS3MO`, `T10Y2Y`), figés dans des snapshots hors-ligne versionnés `.csv.gz` (`data/snapshot/`), plus **FNSPID** + **`ProsusAI/finbert`** (sentiment journalier pré-calculé hors-ligne dans `data/snapshot/news_daily.csv.gz`) |
| **Algorithmes & Architectures** | `PPO`, `A2C`, `SAC`, `RecurrentPPO` (`MLP`, `1D-CNN causal dilaté`, `EIIE`, **Hybride `LightGBM` OOF $\to$ `PPO`**, *Gated Multimodal Fusion*) + Phase 5 exploratoire : **`BPTT-MLP`** (gradient exact), **`Meta-PPO`** mensuel (5 stratégies) et ensemble glissant **Yang et al. (2020)** |
| **Évaluation** | Split chronologique **Train 2011–2018 / Val 2019–2021 / Test 2022–2026** + Walk-Forward annuel (2019–2026) + **30 seeds** (Phases 3–5 ; 5 seeds en Phase 2) + **8 baselines 100 % NumPy** exécutées dans `PortfolioTradingEnv` (+ contrôles `10/11+Cash`, `1/11 Buy&Hold`, `1/5 statique`, `Yang et al.`) |
| **Métriques (nettes de 10 bps, avec $r_f$)** | Sharpe, Sortino, Calmar, CAGR, Max Drawdown, Volatilité, Turnover, Deflated Sharpe Ratio (`DSR`), `PSR`, tests de Welch/Holm et d'incertitude marché (**Memmel**, **Politis–Romano**) |

---

## Structure du dépôt

```text
PPO_MLP_TRADING/
├── docs/
│   ├── cadrage_projet_trading_rl.md          # Fiche de cadrage du projet
│   ├── rapport_deep_research_trading_rl.md   # Deep Research complète + audit
│   ├── journal.md                            # Chronologie et décisions techniques
│   ├── resultats_phase2.md                   # Synthèse Phase 2 (ablations & test 5 seeds)
│   ├── resultats_phase3.md                   # Synthèse Phase 3 (news FNSPID + FinBERT)
│   ├── resultats_phase4.md                   # Synthèse Phase 4 (30 seeds & HPO 60 configs)
│   ├── resultats_phase5.md                   # Synthèse Phase 5 exploratoire (diagnostics, BPTT, Meta-PPO & Yang)
│   ├── resultats_phase6.md                   # Synthèse Phase 6 (contrôle positif Exp. 11, dissection, règle VIX)
│   ├── resultats_phase7a.md                  # Synthèse Phase 7A (Exp. 12 : seuil d'IC vs largeur, horizon, frais ; PPO sur large50)
│   ├── resultats_phase7b.md                  # Synthèse Phase 7B (Exp. 13 : facteurs de prix vs seuil ; PPO + momentum)
│   ├── paper_trading.md                      # Paper trading quotidien de la politique figée
│   ├── qa_soutenance.md                      # Questions pièges chiffrées & minutage
│   └── presentation/                         # 22 diapositives HTML/CSS (20 principales + 2 backup Q&A, export autonome)
├── data/
│   └── snapshot/                             # Snapshots hors-ligne versionnés (.csv.gz : market, stocks, news)
├── src/
│   ├── data/                                 # Téléchargement Yahoo Finance + FRED CSV, news FinBERT & features causales
│   ├── envs/                                 # PortfolioTradingEnv & MetaPortfolioEnv (Gymnasium / NumPy)
│   ├── models/                               # Extracteurs PyTorch/SB3 (MLP, Causal 1D-CNN, EIIE, Gated Fusion), LightGBM OOF & BPTT
│   ├── eval/                                 # Métriques (Sharpe/Calmar/DSR/Memmel/PR), baselines NumPy, Yang et al., graphiques
│   └── train.py                              # Entraînement unifié SB3 (PPO, A2C, SAC, RecurrentPPO)
├── experiments/                              # Scripts d'expériences (exp2 à exp13, exp_diagnostics, exp_dissection, final_test.py, paper_trading) & résultats
├── notebooks/
│   └── demo_trading_rl.ipynb                 # Notebook de démo/rendu exécutable hors-ligne de bout en bout
├── tests/                                    # Suite de 79 tests pytest (env, causalité, stats, BPTT, meta-env, signal synthétique, seuils d'IC, facteurs, manifestes, paper trading, non-régression), lancée en CI
├── requirements.txt                          # Dépendances Python (plages lisibles)
├── requirements.lock                         # Versions exactes (installées par la CI, make install et Docker)
├── Makefile, Dockerfile                      # install / test / smoke / reports / final / paper ; image de test
└── README.md
```

---

## État d'avancement

- [x] Données : 10 ETFs + macro FRED CSV (`VIXCLS`, `DGS3MO`, `T10Y2Y`), features causales, snapshots hors-ligne `.csv.gz` (`src/data/dataset.py`)
- [x] `PortfolioTradingEnv` & `MetaPortfolioEnv` + suite de **79 tests** pytest + lint ruff (GitHub Action `.github/workflows/tests.yml`) (`src/envs/`, `tests/`)
- [x] Reproductibilité et traçabilité : `requirements.lock`, `Makefile`, `Dockerfile`, test de non-régression PPO, manifeste JSON par run et par expérience (`src/manifest.py`)
- [x] Métriques (dont DSR, PSR, Memmel, Politis–Romano), baselines 100 % NumPy (+ contrôles `1/11` et `Yang et al.`), graphiques (`src/eval/`)
- [x] **Phase 2 terminée** : Exp. 2 à 6 (récompenses, algos, architectures, hybride LightGBM, robustesse frais & walk-forward), évaluation finale sur le test, notebook de démo
- [x] **Phase 3 terminée** : extension news (FinBERT sur FNSPID), Exp. 6c (30 seeds + contrôle relâché), calculée sur le serveur GPU de l'école
- [x] **Phase 4 terminée** : conclusions consolidées à **30 seeds** (ablations Exp. 7 avec correction de Holm, test final et walk-forward 30 seeds) et recherche de 60 configs d'hyperparamètres (Exp. 8), sur le serveur de l'école
- [x] **Phase 5 exploratoire terminée** : diagnostics post-hoc (30 checkpoints VLab, contrôles `1/11`, Memmel / Politis–Romano), **Exp. 9** (gradient exact BPTT vs PPO, 30 seeds + WF) et **Exp. 10** (méta-allocation mensuelle `Meta-PPO` sur 5 stratégies + `Yang et al. 2020`, 30 seeds + WF)
- [x] **Phase 6 terminée** : **Exp. 11** (contrôle positif, signal synthétique d'IC exact de 0 à 0,5 ; PPO BASE / desserré / BPTT / règle oracle, 30 seeds) et dissection post-hoc de la politique (régressions de régime, règle « 1/N + cash si VIX > y »)
- [x] **Phase 7 terminée** : **Exp. 12** (seuil d'IC oracle selon la largeur `etf`/`large50`, l'horizon 5/21 j et les frais 0–20 bps, loi fondamentale ; PPO BASE/LOOSE sur large50, 30 seeds) et **Exp. 13** (IC des facteurs de prix documentés, règle tilt, PPO LOOSE ± momentum 12-1, 30 seeds)
- [x] **Paper trading quotidien** de la politique figée (GitHub Action en semaine → branche `paper-trading-data`, registre et tableau de bord, [docs/paper_trading.md](docs/paper_trading.md))

**Résultats et lecture critique : [docs/resultats_phase2.md](docs/resultats_phase2.md) · [docs/resultats_phase3.md](docs/resultats_phase3.md) (news) · [docs/resultats_phase4.md](docs/resultats_phase4.md) (30 seeds, HPO) · [docs/resultats_phase5.md](docs/resultats_phase5.md) (diagnostics, BPTT & méta-allocation) · [docs/resultats_phase6.md](docs/resultats_phase6.md) (contrôle positif & dissection) · [docs/resultats_phase7a.md](docs/resultats_phase7a.md) (seuil d'IC vs largeur, horizon, frais) · [docs/resultats_phase7b.md](docs/resultats_phase7b.md) (facteurs de prix) · Chronologie et décisions : [docs/journal.md](docs/journal.md)**

```bash
.venv/bin/python -m pytest -q tests                      # 79 tests pytest
.venv/bin/python -m experiments.exp2_rewards [--round2]  # Exp. 2 (val)
.venv/bin/python -m experiments.exp3_algos               # Exp. 3 (val)
.venv/bin/python -m experiments.exp4_architectures       # Exp. 4 (val)
.venv/bin/python -m experiments.exp5_hybrid              # Exp. 5 (val)
.venv/bin/python -m experiments.final_test               # config retenue sur val + test (5 seeds)
.venv/bin/python -m experiments.exp6_robustness          # Exp. 6 a (frais) + b (walk-forward)
.venv/bin/python -m experiments.exp6c_news --n-jobs 18   # Exp. 6c news (30 seeds ; --report-only pour les figures)
.venv/bin/python -m experiments.exp7_seeds --n-jobs 18    # Exp. 7 : ablations Phase 2 à 30 seeds (val)
.venv/bin/python -m experiments.final_test --seeds 30     # test à 30 seeds -> results/final_30seeds
.venv/bin/python -m experiments.exp6_robustness --part b --seeds 30 --n-jobs 18 --out exp7_seeds/walkforward
.venv/bin/python -m experiments.exp8_hpo --n-jobs 18      # Exp. 8 : 60 configs + finale 30 seeds (--report-only)
.venv/bin/python -m experiments.exp_diagnostics --ckpt-dir experiments/checkpoints/final_30seeds  # Diagnostics post-hoc
.venv/bin/python -m experiments.exp9_bptt --seeds 30 --n-jobs 18 --device cpu   # Exp. 9 : BPTT vs PPO (--report-only)
.venv/bin/python -m experiments.exp10_meta --seeds 30 --n-jobs 18               # Exp. 10 : Meta-PPO & Yang (--report-only)
.venv/bin/python -m experiments.exp11_synthetic_ic --seeds 30 --n-jobs 18       # Exp. 11 : contrôle positif (--ext IC élevés, --report-only)
.venv/bin/python -m experiments.exp_dissection                                   # Dissection post-hoc + règle VIX (checkpoints requis)
.venv/bin/python -m experiments.exp12_ic_breadth --stage oracle --n-jobs 4       # Exp. 12 : seuils d'IC oracle (~2 min) ; PPO : experiments/run_exp12_server.sh
.venv/bin/python -m experiments.exp13_factors                                    # Exp. 13 : IC des facteurs + règle (~3 s) ; PPO : experiments/run_exp13_server.sh
```
Les scripts de Phase 2 (`exp2` à `exp6`, `final_test`) lancent par défaut 5 seeds en parallèle (1 process par run), et les scripts de Phase 3/4 (`exp6c_news`, `exp7_seeds`, `final_test --seeds 30`, `exp8_hpo`) utilisent **30 seeds** ; tous écrivent dans `experiments/results/<exp>/`.
**Traçabilité :** chaque run lancé via `experiments/runner.py` écrit à côté de son checkpoint un manifeste `checkpoints/<exp>/<config>_s<seed>.json` (commit git + état « dirty », date UTC, config résolue, seed, timesteps, SHA-256 des snapshots `data/snapshot/`, versions de Python/torch/SB3/gymnasium/numpy/pandas, machine, métriques par split), et chaque expérience un `experiments/results/<exp>/manifest.json` (commit, configs, seeds, splits, hash des données) : un résultat se rattache ainsi à son code et à ses données exacts. Toutes les expériences qui entraînent sont couvertes, y compris celles qui entraînent hors du runner : Exp. 9 (`checkpoints/exp9_bptt/bptt_s<seed>.json`), Exp. 10 (`checkpoints/exp10_meta/meta_ppo_s<seed>.json`), étape BPTT de l'Exp. 11 (`checkpoints/exp11_synthetic_ic/bptt_<ic>_s<seed>.json` + `bptt_manifest.json`) et walk-forward de l'Exp. 6 (`manifest.json` de lancement, aucun checkpoint sauvegardé) ; `--report-only` n'écrit aucun manifeste.
Durées indicatives (12 cœurs) : Exp. 2 ≈ 3 min/tour, Exp. 3 et 4 ≈ 13 min (LSTM), Exp. 5 ≈ 1 min, final < 1 min, Exp. 6 ≈ 3 min.
Exp. 6c (120 runs) ≈ 20 min sur le serveur (quota de 18 CPU). Exp. 7 et 8 se lancent aussi sur le serveur.

Phase 3, préparation des news (une seule fois, sur le serveur GPU avec les paquets optionnels de `requirements.txt` ; le résultat `data/snapshot/news_daily.csv.gz` est versionné, donc l'Exp. 6c tourne ensuite hors-ligne) :
```bash
python -m src.data.news extract All_external.csv nasdaq_exteral_data.csv   # FNSPID (Hugging Face), 29 Go
LD_LIBRARY_PATH=/lib/x86_64-linux-gnu python -m src.data.news score       # FinBERT sur GPU (< 1 min sur T4)
python -m src.data.news daily
```

---

## Démarrage rapide (hors-ligne, sans clé API)

Aucune clé API ni fichier `.env` n'est nécessaire : les snapshots hors-ligne `.csv.gz` (`data/snapshot/`) sont versionnés dans le dépôt.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests
```

### Exécuter le notebook hors-ligne

```bash
jupyter notebook notebooks/demo_trading_rl.ipynb
```
*(Ou ouvrir `notebooks/demo_trading_rl.ipynb` dans JupyterLab / VS Code avec le noyau `.venv`, puis cliquer sur **Run All**.)*
Le notebook lit directement les snapshots `.csv.gz` versionnés dans `data/snapshot/` ainsi que les tableaux/figures consolidés dans `experiments/results/` : il s'exécute **100 % hors-ligne**, sans accès réseau.

### Reproductibilité

- **Versions figées** : `requirements.txt` garde les plages lisibles, `requirements.lock` fixe chaque paquet (`==`, Python 3.12). La CI installe torch CPU à la version du lock puis `pip install -r requirements.lock`.
- **Makefile** : `make install` (crée `.venv` depuis le lock), `make test`, `make smoke` (test de non-régression, quelques secondes), `make reports` (régénère tableaux et figures des Exp. 6c à 13 depuis les CSV de `experiments/results/`, sans réentraîner), `make final` (**réentraîne** l'évaluation finale, 5 seeds : ~35 s sur 12 cœurs, résultats identiques au bit près sur la même machine), `make paper` (un pas de paper trading, télécharge Yahoo + FRED).
- **Vérifier un chiffre** : le `manifest.json` du dossier de résultats donne le commit, la config, les seeds et le hash des données ; `make reports` reconstruit le tableau depuis les CSV versionnés, et `make final` réentraîne l'évaluation finale.
- **Docker** : `docker build -t ppo-mlp-trading . && docker run --rm ppo-mlp-trading` lance les tests dans un Linux `python:3.12-slim` avec les versions du lock.
- **Non-régression** (`tests/test_regression.py`) : mini PPO (seed 0, 2 048 pas) évalué sur la validation ; deux runs de même seed doivent donner exactement les mêmes métriques, et le Sharpe / la valeur finale doivent rester à 0,1 % (relatif) de `tests/regression_reference.json` (l'écart macOS / Linux mesuré est ~1e-6). Après un changement voulu : `UPDATE_REGRESSION=1 pytest tests/test_regression.py`.

---

## Présentation finale

Les **22 diapositives** (20 principales + 2 backup Q&A, HTML/CSS, notes orateur incluses) vivent dans [`docs/presentation/`](docs/presentation/) (`deck.json`, `deck.css`, `slides/*.html`).

- **Ouvrir la présentation :** ouvrir le fichier autonome hors-ligne `docs/presentation/presentation_standalone.html` directement dans n'importe quel navigateur (si absent ou après modification d'une slide, le régénérer via `python docs/presentation/build_standalone.py`). Navigation clavier : `←` / `→` / `Espace`, touche `N` pour afficher les notes orateur. On peut également servir le dossier localement avec `python3 -m http.server -d docs/presentation`.
- **Exporter en PDF :** depuis `presentation_standalone.html` dans Chrome/Edge/Safari, utiliser **Imprimer** (`Cmd+P` / `Ctrl+P`) → **Enregistrer en PDF** (format paysage 16:9, option *Graphiques d'arrière-plan* activée — 1 diapositive par page).
