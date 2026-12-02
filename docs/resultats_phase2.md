# Résultats — Phase 2 (multi-actifs)

Univers : 10 ETFs US + cash rémunéré (DGS3MO). Exécution à `Open[t+1]`, frais 10 bps sur le turnover.
Split : **train 2011-03 → 2018 / val 2019–2021 / test 2022 → 2026-12**. Toutes les sélections sont faites sur
la **validation** ; le test n'est utilisé que pour l'évaluation finale et l'Exp. 6. Chaque config : **5 seeds**,
200k pas, moyenne ± écart-type. Données brutes : `experiments/results/<exp>/metrics_*.csv`.

## Message principal

1. **Le sur-trading était le problème n°1.** PPO « naïf » change de portefeuille ~166 fois par an ; les frais
   effacent tout (Sharpe val 0,34).
2. **Contrôler le turnover** (température du softmax `tau`, bande de non-rebalancement, pénalité, faible bruit
   d'exploration) le ramène à 0,5 /an et le Sharpe val à **1,17**, au niveau du 1/N.
3. **L'agent converge vers un quasi-1/N légèrement incliné** (distance L1 moyenne au 1/N ≈ 0,14, ~9 % de cash).
4. **Sur le test 2022–2026, il égale le 1/N** avec un drawdown un peu plus faible, mais **sans gain significatif**
   (Deflated Sharpe Ratio ≈ 0,34, loin du seuil 0,95).
5. Ni l'algorithme, ni l'architecture, ni le modèle hybride LightGBM ne sortent du bruit des seeds.

## Exp. 2 — Récompense et contrôle du turnover (val)

| Config | Sharpe | Turnover /an |
|---|---|---|
| log (tau=0,2), point de départ | 0,34 ± 0,13 | 166 |
| log_dd / excess_1n / diffsr (tau=0,2) | 0,04 à 0,38 | 150–170 |
| log + tau=1 | 0,83 ± 0,12 | 56 |
| log + tau=1 + bande 10 % + pénalité + std faible | 1,03 ± 0,04 | 18 |
| **tau=2 + bande 20 % + pénalité + std faible (retenue)** | **1,17 ± 0,02** | **0,5** |
| tau=5 + bande 10 % (…) | 1,19 ± 0,02 | 0,6 |
| log_dd / excess_1n / diffsr, turnover contrôlé (tau=1) | 1,04 ± 0,04 (les trois) | 19 |
| *1/N mensuel / 60/40 (baselines)* | *1,18 / 1,54* | *0,7 / 0,7* |

- La **récompense ne change rien** une fois le turnover contrôlé : le levier est la paramétrisation des actions.
- On retient tau=2 plutôt que tau=5 : le Sharpe est le même aux erreurs près, mais avec tau=5 les poids ne
  peuvent presque plus s'écarter de 1/N (logits bornés à ±0,2).

## Exp. 3 — Algorithmes (val, config retenue)

| PPO | A2C | SAC (60k pas) | RecurrentPPO |
|---|---|---|---|
| 1,17 ± 0,02 | 1,19 ± 0,05 | 0,97 ± 0,04 (turnover 34) | 1,18 ± 0,03 |

SAC sur-trade (exploration par entropie maximale) et a reçu moins de pas, car il est ~20× plus lent par pas. Les
autres sont indiscernables.

## Exp. 4 — Architectures (val)

| MLP (w=1) | MLP (w=20) | CNN causal dilaté (w=20) | EIIE (w=20) | LSTM |
|---|---|---|---|---|
| 1,17 ± 0,02 | 1,21 ± 0,07 | 1,15 ± 0,01 | 1,17 ± 0,04 | 1,18 ± 0,03 |

Aucun encodeur temporel ou structuré ne bat nettement un MLP compact : l'écart (0,04 au mieux) est de l'ordre d'un
écart-type.

## Exp. 5 — Hybride LightGBM → PPO (val)

- **Qualité des prévisions (hors échantillon).** LightGBM prédit bien la **volatilité** à 5 jours (IC de Spearman
  0,57 en val) mais **pas le rendement** (IC ≈ 0,00), ce qui est cohérent avec l'efficience faible des marchés.
- **Effet sur l'agent :**

| PPO seul | Features + prévisions | Prévisions + macro seules |
|---|---|---|
| 1,17 ± 0,02 | 1,20 ± 0,02 | 1,19 ± 0,04 |

Léger mieux, mais à ~1 écart-type : non concluant.

## Évaluation finale — test 2022 → 2026-12 (config retenue, 5 seeds)

| Stratégie | Sharpe | Calmar | MDD | Turnover /an |
|---|---|---|---|---|
| Momentum 12-1 top-3 | 0,57 | 0,75 | −17,5 % | 6,5 |
| **PPO-MLP (retenu)** | **0,56 ± 0,03** | **0,66 ± 0,04** | **−16,0 %** | **0,5** |
| 1/N mensuel | 0,53 | 0,60 | −17,8 % | 0,5 |
| Risk parity 60j | 0,45 | 0,53 | −17,3 % | 1,1 |
| Buy&Hold SPY | 0,43 | 0,43 | −24,8 % | 0,2 |
| Markowitz min-var (LW) | 0,18 | 0,29 | −19,4 % | 1,9 |
| 60/40 SPY/TLT | −0,02 | 0,12 | −26,9 % | 0,4 |
| Aléatoire (20 seeds) | −1,28 | — | −48,7 % | 218 |

- **Deflated Sharpe Ratio** (16 configs essayées sur la val) : 0,34 sur le test, 0,76 sur la val. Aucun des deux
  n'atteint le seuil de significativité de 0,95.
- Le 60/40, meilleure baseline en validation, est le pire du test (2022 : actions et obligations chutent
  ensemble). C'est un rappel de la non-stationnarité.
- Figures : `experiments/results/final/equity_drawdown_test.png`, `weights_seed0_test.png`.

## Exp. 6 — Robustesse

**(a) Frais 0 / 5 / 10 / 25 bps** (`exp6_robustness/fees_sharpe.png`). Le Sharpe test de l'agent reste stable
(0,57 → 0,55), parce qu'il trade très peu. Le momentum perd 0,09 et l'aléatoire s'effondre (0,45 → −3,87), ce qui
confirme que le simulateur facture bien les frais.

**(b) Walk-forward annuel, fenêtre expansive** (réentraînement chaque année) :

| Année | Agent | 1/N | SPY | 60/40 | Momentum |
|---|---|---|---|---|---|
| 2019 | 2,37 | 2,41 | 2,14 | 3,02 | 1,78 |
| 2020 (COVID) | 0,72 | 0,64 | 0,66 | 1,12 | 0,84 |
| 2021 | 2,08 | 2,16 | 2,13 | 1,69 | 1,16 |
| 2022 (bear) | −0,51 | −0,53 | −0,84 | −1,55 | 0,59 |
| 2023 | 1,19 | 1,11 | 1,44 | 0,80 | 0,50 |
| 2024 | 1,12 | 1,15 | 1,50 | 0,72 | 0,82 |
| 2025 | 1,03 | 0,99 | 0,71 | 0,66 | 1,07 |
| 2026 (partiel) | 0,65 | 0,64 | 0,40 | 0,02 | 0,62 |

L'agent bat le 1/N 5 années sur 8, toujours de très peu : c'est un 1/N robuste, pas un générateur d'alpha.

## Limites et recul critique

- **Compromis central :** `softmax(action/tau)` avec un tau élevé stabilise l'agent mais borne son écart au 1/N.
  L'agent « gagne » surtout en n'abîmant pas le 1/N.
- Les features (rendements, vol, RSI, VIX, taux) portent peu d'information prédictive sur les rendements
  (IC ≈ 0), ce qui limite tout agent.
- **Hyperparamètres RL** non optimisés au-delà de l'Exp. 2 (lr, gamma, n_steps). SAC a moins de pas que les autres.
- **Non fait :** ensemble glissant à la Yang et al. (Exp. 3), MVP mono-actif (phase 1), extension news (phase 3).
- **Données Yahoo ajustées :** l'historique ajusté peut changer à chaque re-téléchargement. Le snapshot
  versionné fige les chiffres.
