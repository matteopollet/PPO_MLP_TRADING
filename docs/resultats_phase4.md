# Résultats — Phase 4 (conclusions consolidées : 30 seeds et recherche d'hyperparamètres)

Question : **les conclusions de la Phase 2, tirées avec 5 seeds et des écarts « à environ un écart-type »,
tiennent-elles avec plus de seeds et des hyperparamètres optimisés ?**
Calculs faits sur le serveur de l'école (18 CPU). Scripts : `experiments/exp7_seeds.py`,
`experiments/final_test.py --seeds 30`, `experiments/exp6_robustness.py --part b --seeds 30`,
`experiments/exp8_hpo.py`. Données brutes : `experiments/results/exp7_seeds/`, `final_30seeds/`, `exp8_hpo/`.

## Message principal

1. **Avec 30 seeds, aucune alternative ne bat la config retenue (BASE).** Plusieurs encodeurs plus riches (LSTM,
   MLP sur 20 jours, CNN causal) font même **significativement moins bien** après correction de Holm. Avec 5 seeds,
   le MLP sur 20 jours paraissait le meilleur (1,21) : c'était du bruit.
2. **Toutes les configs moins bonnes tradent davantage.** Le mécanisme est celui de l'Exp. 2 : plus de liberté
   donne plus de rotation, donc plus de frais, sans signal en face.
3. **Sur le test, l'agent bat le 1/N de façon reproductible mais minime** : +0,015 de Sharpe, 70 % des seeds
   au-dessus. Le Deflated Sharpe Ratio reste à 0,33 : l'avance n'est pas significative face au bruit des marchés.
4. **En walk-forward annuel, c'est 4 années sur 8** (et non 5 sur 8 comme avec 5 seeds), avec un écart moyen de
   −0,005. L'agent gagne les années de baisse (2020, 2022) et perd les années de forte hausse, ce qui colle à ses
   ~9 % de cash.
5. Recherche d'hyperparamètres : **optimiser les hyperparamètres n'apporte rien.** Sur 60 configs tirées au hasard, BASE
   est 5e, à 0,009 de Sharpe de la meilleure. Réévaluée avec 30 seeds, la gagnante (t033) fait jeu égal avec BASE
   sur la validation (−0,007, p = 0,33) comme sur le test (−0,002, p = 0,76). BASE était déjà au plateau.

## Exp. 7 — Ablations de la Phase 2 avec 30 seeds (validation 2019–2021)

| Config | Sharpe val (30 seeds) | Écart vs BASE [IC 95 %] | p Welch (Holm) | Turnover /an | Phase 2 (5 seeds) |
|---|---|---|---|---|---|
| **PPO-MLP (BASE)** | **1,196 ± 0,030** | — | — | 0,49 | 1,17 ± 0,02 |
| LGBM → PPO (prévisions seules) | 1,212 ± 0,031 | +0,016 [+0,001 ; +0,031] | 0,13 | 0,45 | 1,19 ± 0,04 |
| LGBM → PPO (features + prévisions) | 1,198 ± 0,030 | +0,002 [−0,014 ; +0,016] | 0,84 | 0,52 | 1,20 ± 0,02 |
| A2C | 1,176 ± 0,051 | −0,020 [−0,041 ; +0,001] | 0,15 | 3,68 | 1,19 ± 0,05 |
| EIIE (20 j) | 1,177 ± 0,037 | −0,019 [−0,036 ; −0,002] | 0,12 | 0,93 | 1,17 ± 0,04 |
| LSTM (RecurrentPPO) | 1,173 ± 0,030 | −0,023 [−0,038 ; −0,008] | **0,024** | 0,82 | 1,18 ± 0,03 |
| MLP (20 j) | 1,170 ± 0,039 | −0,027 [−0,044 ; −0,009] | **0,024** | 1,06 | 1,21 ± 0,07 |
| CNN causal (20 j) | 1,150 ± 0,039 | −0,047 [−0,064 ; −0,029] | **< 0,001** | 1,99 | 1,15 ± 0,01 |
| SAC (60k pas) | 0,976 ± 0,070 | −0,220 [−0,247 ; −0,194] | **< 0,001** | 32,3 | 0,97 ± 0,04 |
| *1/N mensuel* | *1,183* | | | *0,71* | |

- p de Holm : 8 comparaisons à la même référence, donc on corrige pour ne pas déclarer un écart par hasard. Le
  seul gain apparent (LightGBM, prévisions seules, p brut 0,04) ne survit pas à la correction.
- Avec 30 seeds, l'IC 95 % de l'écart fait environ ±0,015 de Sharpe : on détecte des écarts environ 2,5 fois plus petits (√6)
  qu'avec 5 seeds.

## Évaluation finale — test 2022 → 2026-12, 30 seeds

| Stratégie | Sharpe | Calmar | MDD | Turnover /an |
|---|---|---|---|---|
| Momentum 12-1 top-3 | 0,567 | 0,75 | −17,5 % | 6,5 |
| **PPO-MLP (BASE), 30 seeds** | **0,542 ± 0,027** | **0,65 ± 0,04** | **−16,0 %** | **0,46** |
| 1/N mensuel | 0,526 | 0,60 | −17,8 % | 0,54 |
| Risk parity 60 j | 0,445 | 0,53 | −17,3 % | 1,1 |
| Buy&Hold SPY | 0,430 | 0,43 | −24,8 % | 0,2 |

- **Deux questions différentes, deux réponses :**
  - *L'avance sur le 1/N est-elle reproductible d'un entraînement à l'autre ?* Oui : +0,015, 70 % des seeds
    au-dessus, p = 0,004 (t-test des 30 seeds contre la valeur du 1/N).
  - *Est-elle réelle, ou due à la chance sur cette période de marché ?* On ne peut pas le dire : DSR = 0,33 (seuil
    0,95). Le t-test sur les seeds ne mesure que l'aléa d'entraînement, pas l'aléa des rendements.
- Le chiffre de la Phase 2 (0,56 ± 0,03 sur 5 seeds) était un peu optimiste ; 0,54 est l'estimation fiable.
- Toujours un quasi-1/N : distance L1 moyenne au 1/N de 0,13, 8,9 % de cash en moyenne.

## Walk-forward annuel, 30 seeds par année (réentraînement chaque année, fenêtre expansive)

| Année | Agent (moy. ± std) | 1/N | Écart | % seeds > 1/N | p |
|---|---|---|---|---|---|
| 2019 | 2,374 ± 0,049 | 2,406 | −0,032 | 23 % | 0,001 |
| 2020 (COVID) | 0,709 ± 0,049 | 0,637 | **+0,072** | 93 % | < 0,001 |
| 2021 | 2,087 ± 0,069 | 2,159 | −0,072 | 20 % | < 0,001 |
| 2022 (baisse) | −0,511 ± 0,044 | −0,528 | +0,017 | 67 % | 0,04 |
| 2023 | 1,135 ± 0,050 | 1,110 | +0,025 | 73 % | 0,01 |
| 2024 | 1,116 ± 0,044 | 1,150 | −0,034 | 20 % | < 0,001 |
| 2025 | 1,010 ± 0,039 | 0,992 | +0,018 | 67 % | 0,02 |
| 2026 (partiel) | 0,602 ± 0,080 | 0,639 | −0,037 | 30 % | 0,02 |

Avec 30 seeds, chaque écart annuel est net, mais leur signe alterne : 4 années gagnées, 4 perdues, écart moyen
−0,005. L'agent n'a pas d'avance : il a un profil légèrement défensif (du cash), qui paie en 2020 et 2022 et coûte
les années de forte hausse (2019, 2021, 2024).

## Exp. 8 — Recherche d'hyperparamètres

Recherche aléatoire (Bergstra & Bengio 2012) de **60 configs** PPO, plus BASE comme repère. 12 hyperparamètres
tirés : pas d'entraînement, τ, bande de non-trading, pénalité de turnover, largeur du réseau, `log_std_init`, taux
d'apprentissage (10⁻⁵ à 10⁻³), γ, `n_steps`, `n_epochs`, `clip_range`, `ent_coef`. Chaque config est jugée en
walk-forward sur 2019, 2020 et 2021 (réentraînement annuel, 2 seeds), donc sans jamais toucher au test.
Objectif : Sharpe moyen de ces 6 évaluations.

**Top des essais** (objectif walk-forward 2019–2021)

| Rang | Essai | Objectif | 2019 | 2020 | 2021 | Turnover /an | Taux d'appr. | τ |
|---|---|---|---|---|---|---|---|---|
| 1 | t033 | 1,745 | 2,442 | 0,721 | 2,071 | 1,13 | 1,0·10⁻⁵ | 1,31 |
| 2 | t045 | 1,738 | 2,420 | 0,642 | 2,154 | 1,62 | 1,1·10⁻⁵ | 1,92 |
| 3 | t037 | 1,738 | 2,434 | 0,695 | 2,084 | 1,12 | 1,5·10⁻⁴ | 4,29 |
| 4 | t019 | 1,736 | 2,402 | 0,662 | 2,143 | 1,23 | 1,8·10⁻⁵ | 2,25 |
| **5** | **BASE** | **1,735** | 2,385 | 0,736 | 2,085 | 1,12 | 3·10⁻⁴ | 2,00 |
| | *1/N (même période)* | *1,734* | *2,406* | *0,637* | *2,159* | | | |
| 61 | t043 (le pire) | 0,724 | | | | 130 | 9,6·10⁻⁴ | 0,59 |

- Les 10 premiers tiennent en 0,022 de Sharpe. Avec seulement 2 seeds par année, l'objectif a un bruit de cet
  ordre : le haut du classement tient en bonne partie au hasard (malédiction du gagnant). Médiane des 61 essais :
  1,685.
- BASE fait jeu égal avec le 1/N sur cette période (1,735 contre 1,734), comme dans le walk-forward à 30 seeds.

**Ce qui compte** (corrélation de rang de Spearman entre chaque hyperparamètre et l'objectif, 61 essais)

| Hyperparamètre | ρ | p |
|---|---|---|
| Taux d'apprentissage | **−0,60** | < 0,001 |
| τ (température du softmax) | +0,35 | 0,006 |
| `clip_range` | −0,35 | 0,006 |
| Pénalité de turnover | +0,24 | 0,07 |
| Les 8 autres | ≤ 0,15 en valeur absolue | ≥ 0,25 |

- Un taux d'apprentissage élevé éloigne la politique du quasi-1/N vers des allocations qui tournent beaucoup : les
  pires essais tradent jusqu'à 130 fois le portefeuille par an. Turnover et objectif sont très liés (ρ = −0,78).
  C'est toujours le mécanisme de l'Exp. 2 : s'écarter du quasi-1/N coûte en frais sans rien rapporter.
- Les autres réglages (architecture, γ, `n_steps`, entropie…) n'ont pas d'effet mesurable.

**Meilleure config (t033) contre BASE, 30 seeds, entraînées toutes deux sur 2011–2018**

| | Sharpe val | Sharpe test | Turnover test /an | MDD test |
|---|---|---|---|---|
| BASE | 1,196 ± 0,030 | 0,542 ± 0,027 | 0,46 | −16,0 % |
| HPO (t033) | 1,189 ± 0,026 | 0,540 ± 0,021 | 0,37 | −15,9 % |
| Écart [IC 95 %] | −0,007 [−0,021 ; +0,006] | −0,002 [−0,014 ; +0,010] | | |
| p Welch / Mann-Whitney | 0,33 / 0,52 | 0,76 / 0,96 | | |

- Aucune différence, ni en validation ni en test. La petite avance de t033 dans la recherche (+0,009) ne se
  reproduit pas.
- **DSR du test corrigé de 76 essais** (16 de l'Exp. 2 + 60 ici) : 0,423 pour BASE, 0,422 pour t033, loin du
  seuil de 0,95. Il est plus haut que le 0,33 de l'évaluation finale alors qu'on compte plus d'essais : le DSR
  dépend aussi de la dispersion des Sharpe entre essais, et les 60 configs de la recherche sont bien plus
  groupées (écart-type 0,20) que les 16 variantes de l'Exp. 2 (0,41). Les deux chiffres disent la même chose :
  pas de preuve d'un Sharpe réellement supérieur.
- Conclusion : BASE n'était pas un réglage chanceux. Elle est sur un large plateau où beaucoup de configs donnent
  le même quasi-1/N, et l'optimisation ne fait pas apparaître un signal qui n'est pas dans les données.

## Limites

- Les seeds ne mesurent que l'aléa d'entraînement. L'incertitude dominante reste celle des marchés (une seule
  trajectoire historique), d'où le DSR.
- Les runs du serveur et ceux du Mac ne donnent pas exactement les mêmes nombres pour une même seed (arithmétique
  flottante différente). Les écarts restent dans le bruit des seeds (BASE val : 1,196 ici, 1,17 en Phase 2).
