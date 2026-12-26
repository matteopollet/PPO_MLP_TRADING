# Milestone 2 — Allocation de portefeuille par apprentissage par renforcement (PPO-MLP)

## Contenu

| Fichier | Rôle |
|---|---|
| `01_dataset_exploration.ipynb` | Partie A : description, exploration, prétraitement, splits, limites (exécuté) |
| `02_baseline_experiment.ipynb` | Partie B : baselines + première version de PPO-MLP (exécuté) |
| `results/metrics_val_test.csv` | Métriques de toutes les stratégies sur la validation et le test |
| `results/splits.csv` | Bornes des splits train / val / test |
| `results/config_ppo.json` | Configuration d'entraînement de PPO |
| `results/figures/` | 6 figures (prix et splits, corrélations, queues épaisses et régimes, VIX, courbes de valeur, Sharpe) |

## Obtenir les données et reproduire

Les données sont publiques (Yahoo Finance via `yfinance`, FRED). Elles ne sont pas redistribuées dans ce zip.
Les notebooks s'appuient sur le code du dépôt du projet (`src/`, `experiments/`) :

```bash
git clone <dépôt du projet> && cd PPO_MLP_TRADING
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
python -m src.data.dataset --refresh   # télécharge yfinance + FRED → data/snapshot/market.csv.gz
# placer ce dossier Milestone_2_GroupXX à la racine du dépôt (ou dans un sous-dossier), puis :
jupyter nbconvert --to notebook --execute --inplace 01_dataset_exploration.ipynb 02_baseline_experiment.ipynb
```

Les notebooks trouvent automatiquement la racine du dépôt. Tout tourne sur CPU en environ 1 minute (entraînement PPO compris). Seed fixé à 0.
Remarque : `--refresh` retélécharge les données. Si Yahoo a révisé ses prix ajustés, les chiffres peuvent légèrement différer de ceux du snapshot utilisé ici (arrêté au 01/12/2026).

## Rapport expérimental

**Données utilisées.** Prix journaliers ajustés (open/close) de 10 ETF : SPY, QQQ, 6 ETF sectoriels, TLT (obligations) et GLD (or), plus cash. Ajout de 3 séries macro FRED (VIX, taux 3 mois, pente 10y–2y). La période va de 2010 à 2026 (≈ 4 250 jours ; ≈ 4 000 après retrait de la première année de fenêtres glissantes), avec 74 features causales (rendements multi-horizons, volatilité, SMA, RSI, macro), normalisées par z-score glissant sur 252 jours. Le découpage est **chronologique** : train 2010–2018, validation 2019–2021, test 2022–2026, ce dernier utilisé une seule fois. Pour éviter la fuite de données : aucune statistique n'est calculée sur tout l'échantillon, les séries FRED sont décalées d'un jour et l'exécution a lieu à l'open de t+1.

**Baseline implémentée.** Toutes les stratégies passent par le même environnement Gymnasium, avec 10 bps de frais et une exécution à t+1. (1) Les baselines annoncées dans notre synthèse de projet : cash (DGS3MO), buy & hold SPY, 1/N mensuel, min-variance de Markowitz (Ledoit-Wolf), momentum 12-1, politique aléatoire (20 seeds). On y ajoute 60/40 et risk parity. (2) Une première version de la méthode : PPO avec politique MLP [64, 64] (Stable-Baselines3), 200 000 pas sur des épisodes d'un an tirés dans le train, softmax à température 2, bande de non-rebalancement de 20 %, récompense = log-rendement net de frais.

**Performance initiale (test 2022 → 2026, Sharpe annualisé).**

| Stratégie | Sharpe | CAGR | Max DD | Turnover/an |
|---|---|---|---|---|
| PPO-MLP (seed 0) | 0,571 | 10,7 % | −15,3 % | 0,71 |
| Momentum 12-1 top-3 | 0,567 | 13,1 % | −17,5 % | 6,46 |
| 1/N mensuel | 0,526 | 10,6 % | −17,8 % | 0,54 |
| Buy & Hold SPY | 0,430 | 10,7 % | −24,8 % | 0,20 |
| 60/40 SPY/TLT | −0,022 | 3,1 % | −26,9 % | 0,42 |
| Aléatoire (moy. 20 seeds) | −1,277 | −12,0 % | −48,7 % | 217,7 |

Sur la validation (2019–2021), PPO (1,145) fait à peu près jeu égal avec le 1/N (1,183). La politique aléatoire (turnover ≈ 218×/an) perd fortement à cause des frais : le simulateur pénalise bien le sur-trading et ne présente pas de biais favorable. La première version de PPO se situe au niveau du 1/N, avec un drawdown un peu plus faible. Avec un seul seed, l'écart n'est **pas** significatif.

**Problèmes rencontrés.** (1) **Sur-trading** : avec les réglages par défaut, PPO rebalance tous les jours (turnover > 100×/an) et les frais détruisent la performance. On l'a corrigé avec la température du softmax, la bande de non-trading et une pénalité de turnover. (2) **Variance entre seeds** : il faut plusieurs dizaines de seeds pour conclure. (3) **Glissement de régime** : en 2022, actions et obligations baissent ensemble, alors que TLT protégeait le portefeuille pendant le train. (4) **Faible signal** : rendements quasi imprévisibles, à queues épaisses, et univers très corrélé, donc peu de marge face au 1/N.

**Prochaine expérience.** On suit le plan de la synthèse de projet, en faisant varier un facteur à la fois et en choisissant toujours sur la validation : Exp. 2 (fonction de récompense : log-rendement, pénalité de drawdown, excès sur 1/N, DiffSR), Exp. 3 (PPO vs A2C vs SAC vs RecurrentPPO), Exp. 4 (MLP vs 1D-CNN causal vs EIIE vs LSTM), Exp. 5 (hybride LightGBM → PPO), Exp. 6 (frais 0–25 bps, walk-forward 2019–2026, news FinBERT). Chaque comparaison se fera sur plusieurs seeds (≥ 5, puis 30 pour la configuration finale), avec le Deflated Sharpe Ratio et des tests de différence de Sharpe corrigés de Holm.
