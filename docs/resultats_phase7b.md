# Résultats — Phase 7B (facteurs de prix documentés, Exp. 13)

## Cadre

La Phase 6 a fixé un seuil : il faut un signal d'IC d'environ **0,09** (IC de Pearson série temporelle, règle
oracle, 10 ETFs, 5 jours, net de 10 bps) pour seulement égaler le 1/N. La question de la Phase 7B est simple :
**les facteurs de prix classiques de la littérature atteignent-ils ce seuil sur nos univers ?** Si oui, cela vaut la
peine de les donner à PPO. Sinon, on a une raison de plus (et indépendante de PPO) de dire que le verrou est
l'information.

Étude **exploratoire**, sans aucun changement de code hors `experiments/`. Script : `experiments/exp13_factors.py`.
Données : `experiments/results/exp13_factors/`. Les étapes IC et règle tournent en ~3 s sur un Mac ; seul le stage
PPO (optionnel, cf. § 4) demande le serveur.

## Message principal

1. **Un seul facteur a un IC non trivial : le momentum 12-1, et seulement sur les 10 ETFs.** IC de Spearman en coupe
   à 5 jours : **0,051** en train (t NW = 2,4), **0,021** en val (t = 0,7), **0,066** en test (t = 3,0). C'est à peu
   près le seuil oracle exprimé en IC de coupe (≈ 0,05, cf. encadré), mais pas au-dessus, et pas sur la val.
2. **Sur 50 grandes actions, tous les facteurs sont sous le seuil.** Le meilleur (momentum 12-1) fait 0,024 / −0,011
   / 0,025 (train / val / test, 5 j) : moitié du seuil, et de signe instable.
3. **Retournement 1 mois, faible volatilité et plus haut 52 semaines n'ont aucun IC positif exploitable.** La « faible
   volatilité » a même un IC **négatif** (−0,05 à −0,10 sur les ETFs), parce que sur 10 ETFs elle oppose surtout
   classes d'actifs (TLT, GLD, XLP contre XLK, QQQ) : c'est un pari de bêta, pas l'anomalie action.
4. **La règle tilt mensuelle ne bat jamais le 1/N de façon significative** (16 comparaisons, Memmel-Holm et
   Politis-Romano-Holm ≥ 0,11). Meilleur cas : momentum sur ETFs en test, +0,13 de Sharpe (p brut 0,40), mais −0,02
   en val. Le seul effet visible, faible volatilité sur ETFs en val (+0,26), vient du risque, pas de l'IC (qui est
   négatif) et disparaît en test (−0,11).
5. **Conséquence.** Les facteurs de prix documentés sont **au mieux au niveau du seuil** pour passer devant le 1/N, et
   loin des IC 0,20–0,30 dont PPO LOOSE a eu besoin en Exp. 11 pour exploiter un signal de façon significative. Le
   stage PPO (§ 4, ETFs, 30 seeds) le confirme : ajouter le momentum à PPO LOOSE donne +0,011 de Sharpe en test
   (0,310 contre 0,299, p 0,25) et +0,013 en val (p 0,31), non significatif, très loin du 1/N (0,526).

> **IC série temporelle vs IC en coupe.** Exp. 11 contrôle l'IC de Pearson **dans le temps**, actif par actif. Les
> facteurs, eux, se mesurent **entre actifs** (Spearman en coupe, comme `realized_ic`, colonne « IC Spearman coupe »).
> Pour le signal synthétique, un IC temporel de 0,075 / 0,10 donne un IC de coupe de 0,040 / 0,055 en test
> (`exp11_synthetic_ic/signal_ic_realized.csv`) : le seuil oracle 0,092 correspond donc à **≈ 0,05 en coupe**. C'est
> un repère approximatif (un signal purement de coupe n'apporte pas de timing de marché, une partie de ce que
> l'oracle exploite) ; la cartographie fine du seuil selon l'univers, l'horizon et les frais est l'objet d'Exp. 12.

---

## 1. Facteurs (causaux)

Tous calculés sur les clôtures ajustées connues en *t* ; la décision est prise à la clôture de *t* et exécutée à
`Open[t+1]`, comme pour l'agent.

| Facteur | Définition | Référence |
|---|---|---|
| `mom_12_1` | `Close[t−21] / Close[t−252] − 1` | Jegadeesh & Titman (1993) |
| `rev_1m` | `−(Close[t] / Close[t−21] − 1)` | Jegadeesh (1990) |
| `lowvol` | `−σ(log-rendements journaliers sur 60 j)` | Ang et al. (2006) |
| `high52` | `Close[t] / max(Close[t−251..t]) − 1` | George & Hwang (2004) |

Les snapshots hors ligne ne contiennent que l'ouverture et la clôture : pas de volume, pas de fondamentaux, donc pas
de value, qualité, taille ni liquidité.

**Pas de look-ahead (testé, `tests/test_exp13.py`).** Pour chaque facteur, on multiplie aléatoirement tous les prix
après *t* : le facteur jusqu'à *t* inclus est identique au bit près (et il change bien après, pour que le test ne soit
pas vide). Un second test vérifie les formules, la cible `Open[t+1] → Open[t+1+h]` et l'IC (1 pour le signal parfait,
−1 pour son opposé).

Le dataset commence le 2011-03-29 (fenêtre de z-score de 252 j) et les facteurs à 252 j démarrent un an plus tard :
l'IC de train couvre 2012-03 → 2018 (1 701 jours), val 2019–2021 (757), test 2022 → 2026-12 (~1 220).

## 2. IC de Spearman en coupe

Définition identique à `realized_ic` (Exp. 11) et `information_coefficient` (Exp. 6c) : chaque jour, corrélation de
Spearman entre le facteur et le rendement tradable `Open[t+1] → Open[t+1+h]` des N actifs, puis moyenne par split.

**Statistique de test.** À h > 1, les rendements de deux jours consécutifs se chevauchent sur h − 1 jours : les IC
quotidiens sont autocorrélés et un t-stat naïf serait gonflé d'environ √h. On donne donc le **t de Newey-West**
(noyau de Bartlett, **h retards**) comme statistique principale. En contrôle, `ic_table.csv` donne aussi le t sur un
jour sur h (échantillon non chevauchant, méthode d'Exp. 6c) : les deux concordent à h = 5 ; à h = 21 le
sous-échantillon ne garde que ~58 points en test et dépend de la phase choisie (0,43 contre 1,91 pour NW).
« % jours IC > 0 » est le taux de réussite.

### Résultats (IC moyen, t NW entre parenthèses)

| Univers | Facteur | h | Train 2012–2018 | Val 2019–2021 | Test 2022–2026 | % IC > 0 (test) |
|---|---|---|---|---|---|---|
| etf | **mom_12_1** | 5 | **0,051** (2,4) | 0,021 (0,7) | **0,066** (3,0) | 56 % |
| etf | **mom_12_1** | 21 | 0,067 (1,6) | 0,029 (0,6) | 0,074 (1,9) | 58 % |
| etf | rev_1m | 5 | 0,005 (0,3) | −0,009 (−0,3) | −0,014 (−0,7) | 47 % |
| etf | rev_1m | 21 | −0,005 (−0,1) | −0,019 (−0,4) | −0,052 (−1,4) | 44 % |
| etf | lowvol | 5 | −0,001 (0,0) | −0,050 (−1,6) | −0,052 (−2,3) | 45 % |
| etf | lowvol | 21 | 0,020 (0,6) | −0,104 (−1,6) | −0,069 (−1,6) | 41 % |
| etf | high52 | 5 | 0,027 (1,6) | −0,023 (−0,8) | 0,019 (0,9) | 53 % |
| etf | high52 | 21 | 0,057 (1,7) | −0,032 (−0,7) | 0,009 (0,2) | 51 % |
| large50 | **mom_12_1** | 5 | 0,024 (2,0) | −0,011 (−0,5) | 0,025 (1,9) | 56 % |
| large50 | mom_12_1 | 21 | 0,020 (1,0) | −0,023 (−0,6) | 0,023 (1,0) | 55 % |
| large50 | rev_1m | 5 | −0,002 (−0,2) | 0,002 (0,1) | 0,001 (0,1) | 50 % |
| large50 | rev_1m | 21 | −0,005 (−0,3) | 0,034 (1,2) | −0,009 (−0,5) | 48 % |
| large50 | lowvol | 5 | −0,002 (−0,1) | −0,006 (−0,3) | −0,017 (−1,2) | 47 % |
| large50 | lowvol | 21 | −0,005 (−0,2) | −0,013 (−0,3) | −0,036 (−1,4) | 42 % |
| large50 | high52 | 5 | 0,010 (1,0) | −0,008 (−0,4) | 0,005 (0,4) | 53 % |
| large50 | high52 | 21 | 0,009 (0,4) | −0,040 (−1,0) | −0,002 (−0,1) | 53 % |

Repère : seuil oracle d'Exp. 11 ≈ **0,05** en IC de coupe (5 j, 10 ETFs, 10 bps).

### Décroissance de l'IC avec l'horizon (h = 1 à 63 jours)

![Décroissance de l'IC](../experiments/results/exp13_factors/ic_decay.png)

- Le momentum ETF croît avec l'horizon en test (0,04 à 1 j, 0,14 à 63 j) mais reste plat autour de 0,02–0,04 en
  val. Un IC plus grand à long horizon ne se traduit pas en plus de gain : il porte sur moins de paris indépendants
  (t NW ≈ 2 à 42–63 j).
- Sur large50, aucune courbe ne sort durablement de ±0,03 sur les deux périodes à la fois.

**Biais du survivant (large50).** L'univers retient les 50 plus grosses capitalisations de fin 2009 **encore cotées
aujourd'hui** (documenté dans `src/data/dataset.py`). Les perdants radiés sont exclus, ce qui gonfle le rendement
moyen de l'univers et donc le 1/N. Pour un IC *en coupe*, l'effet n'a pas de signe garanti : retirer les titres qui
se sont effondrés supprime surtout des perdants à faible momentum et à forte volatilité, ce qui peut aussi bien
renforcer le momentum que masquer une partie de l'effet faible volatilité. Les chiffres large50 ne sont donc pas
une estimation propre de la prime de ces facteurs ; ils suffisent à montrer qu'aucun n'approche le seuil ici.

## 3. Règle tilt mensuelle (référence non apprise)

`tilt_rule` d'Exp. 11 : `w ∝ exp(0,5 · z)`, où `z` est le facteur standardisé en coupe le jour du rééquilibrage
(borné à ±5), long-only, sans cash, rééquilibré tous les 21 jours comme le 1/N mensuel. Frais 10 bps. Tests vs 1/N :
Memmel et Politis-Romano (2 000 bootstraps, blocs de 10 j), Holm par split sur les 8 règles (4 facteurs × 2 univers).

| Split | Univers | Règle | Sharpe | 1/N | Gain | Turnover/an | Memmel p (Holm) | PR p (Holm) |
|---|---|---|---|---|---|---|---|---|
| val | etf | mom_12_1 | 1,164 | 1,183 | −0,019 | 2,3 | 0,90 (1,00) | 0,89 (1,00) |
| val | etf | rev_1m | 0,834 | 1,183 | −0,349 | 6,2 | 0,03 (0,23) | 0,03 (0,21) |
| val | etf | lowvol | 1,438 | 1,183 | +0,255 | 1,8 | 0,11 (0,74) | 0,09 (0,61) |
| val | etf | high52 | 1,267 | 1,183 | +0,084 | 2,1 | 0,51 (1,00) | 0,46 (1,00) |
| val | large50 | mom_12_1 | 0,787 | 0,879 | −0,093 | 2,6 | 0,49 (1,00) | 0,47 (1,00) |
| val | large50 | rev_1m | 0,723 | 0,879 | −0,156 | 6,9 | 0,14 (0,83) | 0,09 (0,61) |
| val | large50 | lowvol | 0,894 | 0,879 | +0,015 | 1,9 | 0,86 (1,00) | 0,87 (1,00) |
| val | large50 | high52 | 0,833 | 0,879 | −0,046 | 2,2 | 0,65 (1,00) | 0,66 (1,00) |
| test | etf | mom_12_1 | 0,652 | 0,526 | **+0,126** | 2,0 | 0,41 (1,00) | 0,39 (1,00) |
| test | etf | rev_1m | 0,274 | 0,526 | −0,253 | 6,5 | 0,04 (0,31) | 0,01 (0,12) |
| test | etf | lowvol | 0,414 | 0,526 | −0,112 | 1,6 | 0,25 (1,00) | 0,23 (1,00) |
| test | etf | high52 | 0,550 | 0,526 | +0,023 | 2,9 | 0,84 (1,00) | 0,83 (1,00) |
| test | large50 | mom_12_1 | 0,661 | 0,647 | +0,014 | 2,4 | 0,94 (1,00) | 0,95 (1,00) |
| test | large50 | rev_1m | 0,505 | 0,647 | −0,142 | 6,9 | 0,22 (1,00) | 0,18 (1,00) |
| test | large50 | lowvol | 0,548 | 0,647 | −0,099 | 1,8 | 0,29 (1,00) | 0,33 (1,00) |
| test | large50 | high52 | 0,636 | 0,647 | −0,010 | 2,1 | 0,91 (1,00) | 0,92 (1,00) |

- Cohérent avec l'IC : le momentum ETF gagne en test (IC 0,066) et perd légèrement en val (IC 0,021) ; le
  retournement perd partout (en plus il tourne 3 fois plus).
- Pour comparaison, la baseline de la Phase 1 « Momentum 12-1 top-3 » (concentrée sur 3 ETFs) fait 1,061 en val et
  0,567 en test (`final_30seeds`), elle aussi sans battre le 1/N de façon nette.

## 4. Stage PPO (serveur VLab)

Puisque le momentum 12-1 est le seul facteur à IC non trivial, et seulement sur les ETFs, on le donne à PPO LOOSE
(config d'Exp. 11 : τ = 1, bande 5 %, sans pénalité de turnover, épisodes tronqués), en ajoutant 10 colonnes
`<ticker>_mom_12_1` (z-score en coupe, 0 avant que le facteur soit défini, soit la première année de train) aux 74
features. **Choix du facteur sur train + val seulement** (meilleur IC moyen train + val à 5 jours dans les deux univers), sans
regarder le test. Témoin : PPO LOOSE sans le facteur, mêmes seeds.

Sur large50 (IC ≈ 0,02, moitié du seuil) le stage est jugé inutile : la ligne existe dans le script, commentée, pour
servir de contrôle à IC faible si l'on veut.

Attendu, d'après Exp. 11 : PPO LOOSE n'a exploité un signal synthétique de façon significative qu'à partir d'IC
temporel 0,20 (≈ 0,12 en coupe), et un facteur d'IC ≈ 0,05 en coupe est 2 à 3 fois plus faible. Le gain devrait
être indiscernable de zéro ; un résultat positif serait une surprise à vérifier.

```bash
experiments/run_exp13_server.sh        # 2 configs x 30 seeds x 200k pas, --n-jobs 18, CUDA_VISIBLE_DEVICES=
# ≈ 10–12 min sur VLab (60 runs x ~3 min / 18 workers) ; + ~15 min si on décommente large50
python -m experiments.exp13_factors --report-only    # tableaux + significance_{val,test}.csv dans ppo_etf/
```

Smoke local (1 seed, 8 192 pas, etf et large50, avec et sans facteur) : les 4 runs s'entraînent et s'évaluent sans
erreur (~1,2 s chacun).

### Résultats PPO (VLab, 30 seeds, 200k pas, 10 bps)

Sorties : `experiments/results/exp13_factors/ppo_etf/` (métriques, courbes, manifeste,
`significance_{val,test}.csv`), log brut `experiments/results/exp13_ppo_etf.log`.

| Config | Sharpe val | Sharpe test | Turnover/an (val · test) |
|---|---|---|---|
| PPO LOOSE (etf) | 1,000 ± 0,051 | 0,299 ± 0,038 | 27,7 · 29,1 |
| PPO LOOSE + mom_12_1 (etf) | 1,013 ± 0,043 | 0,310 ± 0,035 | 26,7 · 28,4 |
| Écart [IC 95 % bootstrap] | +0,013 [−0,011 ; +0,035] | +0,011 [−0,007 ; +0,029] | |
| p Welch (Mann-Whitney) | 0,31 (0,35) | 0,25 (0,30) | |
| *1/N mensuel* | *1,183* | *0,526* | *0,7 · 0,5* |
| *Momentum 12-1 top-3 (baseline Phase 1)* | *1,061* | *0,567* | *6,4 · 6,5* |
| *Règle tilt mom_12_1 (§ 3)* | *1,164* | *0,652* | *2,3 · 2,0* |

Une seule comparaison par split : p Holm = p brut.

- **Le facteur n'apporte rien de mesurable à PPO** : +0,01 de Sharpe en val comme en test, dans le bruit des seeds,
  avec un intervalle de confiance qui contient 0. C'est exactement l'attendu d'après l'Exp. 11 (IC de coupe ≈ 0,05,
  sous l'IC de coupe ≈ 0,12 auquel PPO LOOSE commençait à exploiter un signal).
- **PPO LOOSE reste loin derrière les références simples**, avec ou sans le facteur : −0,22 en test et −0,17 à −0,18 en val
  contre le 1/N, et la règle tilt non apprise *sur le même facteur* fait 0,652 en test, deux fois mieux que PPO. Le
  facteur ne manque pas à l'agent ; l'agent ne sait pas s'en servir, et ses ~28 rotations/an coûtent plus que ce
  que le facteur rapporte.
- Le seul effet visible est un turnover un peu plus bas avec le facteur (−0,7 à −1,0 rotation/an), sans effet sur
  le Sharpe.

## 5. Synthèse

| Question | Réponse |
|---|---|
| Un facteur de prix documenté atteint-il le seuil ? | **Au mieux à la limite** : momentum 12-1 sur ETFs, IC de coupe 0,05–0,07 en train et test (≈ seuil 0,05), mais 0,02 en val. |
| Et sur 50 grandes actions ? | Non : tous ≤ 0,025, signe instable entre périodes. |
| Une règle simple en tire-t-elle un gain significatif ? | Non : 0 comparaison sur 16 significative après Holm. |
| Faut-il les donner à PPO ? | Fait pour le momentum ETF : +0,011 de Sharpe en test (p 0,25), +0,013 en val (p 0,31), non significatif ; PPO LOOSE reste à 0,31 en test contre 0,526 pour le 1/N et 0,652 pour la règle sur le même facteur. |

### Reproduction

```bash
python -m experiments.exp13_factors                  # IC + règle + rapport, ~3 s
python -m experiments.exp13_factors --report-only    # aussi dans `make reports`
experiments/run_exp13_server.sh                      # stage PPO, serveur
```
