# Résultats — Phase 7A (IC minimal exploitable : largeur, horizon, frais)

## Cadre

La Phase 6 a établi qu'il faut un IC d'environ **0,09** (règle oracle, 10 ETFs, horizon 5 jours, 10 bps) pour égaler
le 1/N, et de **0,20–0,30** pour le battre significativement. La Phase 7A demande **comment ce seuil bouge** quand on
change :

1. la **largeur** de l'univers : 10 ETFs (`etf`) contre 50 grandes actions US (`large50`) ;
2. l'**horizon** du signal : 5 jours contre 21 jours (rééquilibrage tous les H jours) ;
3. les **frais** : 0 (brut), 5, 10 et 20 bps ;

et si ce déplacement suit la **loi fondamentale de la gestion active** (Grinold) : IR ≈ IC·√BR, avec BR = N·252/H
paris indépendants par an.

Étude **exploratoire**, comme les Phases 5–6 : rien ne change dans le code des Phases 1–4 ni dans l'Exp. 11 (l'Exp. 12
importe son signal et sa règle). Script : `experiments/exp12_ic_breadth.py`. Données :
`experiments/results/exp12_ic_breadth/`. L'étage oracle tourne en ~2 min sur 4 cœurs ; l'étage PPO (480 runs) a pris 84 min sur le serveur VLab.

## Message principal

1. **La largeur abaisse le seuil comme le prédit la loi fondamentale.** À 10 bps et H = 5, passer de 10 ETFs à
   50 actions fait passer l'IC qui égale le 1/N de **0,069 à 0,040** en test (0,093 → 0,037 en val), soit un facteur
   0,4–0,6 pour un facteur prédit de 1/√5 = 0,45. L'IC qui bat le 1/N significativement passe de **0,30 à 0,15**.
2. **Un horizon plus long abaisse aussi le seuil, contrairement à la loi « nue ».** Moins de paris (BR ÷ 4,2) devrait
   *doubler* le seuil ; il est au contraire divisé par 2 à 4 (ETF : 0,069 → **0,030** en test), car le turnover, donc
   le coût, est divisé par 4,2. Une loi corrigée des coûts (seuil ∝ 1/√(N·H)) donne la bonne direction et le bon
   ordre de grandeur.
3. **Le seuil est presque proportionnel aux frais** (ETF, H = 5 : 0,034 / 0,069 / 0,140 à 5 / 10 / 20 bps) et quasi
   nul sans frais : le seuil est d'abord une affaire de coûts.
4. **Mais la significativité ne suit pas.** À H = 21, le gain moyen devient positif dès IC ≈ 0,02–0,03, mais la
   période de test (≈ 59 rééquilibrages) suffit rarement à le rendre significatif face au 1/N : jamais sur la grille
   (IC ≤ 0,30) pour les ETFs à 10 bps, 0,20 en test et jamais en val pour large50. Le cas le plus favorable reste
   **large50 à H = 5 : IC ≥ 0,15**.
5. **La pente IR/IC suit √BR à 10–25 % près** (mesurée 0,46 / 2,5 / 1,2–1,3 contre 0,49 / 2,24 / 1,09 prédit), avec
   une efficacité de transfert de 0,52–0,77, plus forte sur les actions (moins corrélées entre elles que les ETFs).
6. **Conséquence pour le projet.** Même dans la configuration la plus favorable (50 actions, mensuel, 10 bps), il
   faut un IC d'environ **0,025** pour égaler le 1/N et **0,15–0,20** pour le battre de façon démontrable sur 4 ans.
   Les prédicteurs du projet sont à IC ≈ 0 : la conclusion « le verrou est l'information » tient, mais l'élargissement
   de l'univers est le levier qui rapproche le plus le seuil des IC réalistes.
7. **PPO ne profite pas de cet abaissement.** Sur large50 (30 seeds, H = 5 et 21), ni PPO BASE ni PPO LOOSE ne tirent
   de gain du signal, même à IC = 0,20 (5 à 8 fois le seuil oracle) : Δ Sharpe vs IC = 0 ≤ 0,006 en test, aucun
   significatif. BASE reste à 0,66 (1/N : 0,647), LOOSE à 0,42–0,43 avec ~32 rotations/an. Sur 10 ETFs (Exp. 11),
   LOOSE exploitait encore un IC de 0,20 ; la largeur aide l'oracle, pas l'agent.

---

## 1. Protocole

### Signal et règle oracle (repris de l'Exp. 11)

- Signal : `s = IC·z + √(1−IC²)·e⊥`, où `z` est le rendement tradable standardisé `Open[t+1+H]/Open[t+1] − 1` et
  `e⊥` un bruit gaussien orthogonalisé. L'IC de Pearson série temporelle vaut **exactement** l'IC demandé, actif par
  actif et split par split (`synthetic_signal(..., horizon=H, seed=...)` de l'Exp. 11, inchangée).
- Règle : `w ∝ exp(κ·s)`, rééquilibrée tous les H jours, sans cash. Référence : **1/N mensuel** (mêmes frais).
- **20 tirages du bruit** (seeds 2026 à 2045). Le tirage 2026 avec κ = 0,5, H = 5, 10 bps reproduit exactement la
  règle de l'Exp. 11 (0,285 / 0,548 / 1,086 en test à IC 0 / 0,10 / 0,30).

### Grille

| Facteur | Valeurs |
|---|---|
| Univers | `etf` (10 ETFs), `large50` (50 plus grosses capitalisations US fin 2009 encore cotées) |
| Horizon H | 5, 21 jours de bourse |
| Frais | 0, 5, 10, 20 bps |
| IC | 0 ; 0,01 à 0,10 par pas de 0,01 ; 0,15 ; 0,20 ; 0,30 |
| κ | 0,25 ; 0,5 ; 1 ; 2 ; 4 |
| Tirages du bruit | 20 |

Soit 2 × 2 × 4 × 14 × 5 × 20 × 2 splits = 44 800 simulations (~2 min sur 4 cœurs).

**Choix de κ sur la val uniquement** : pour chaque (univers, H, frais, IC), le κ qui maximise le Sharpe moyen des
20 tirages en val 2019–2021. Le test 2022–2026 ne sert jamais à choisir. Les seuils de val sont donc légèrement
optimistes ; ceux du test sont propres. Contrôle : les mêmes seuils à κ = 0,5 fixe (colonnes `[κ=0,5]` de
`ic_thresholds.csv`) diffèrent de moins de 0,01 pour le passage du gain au-dessus de 0. Le κ retenu augmente avec
l'IC : 0,25 sous IC ≈ 0,04, puis jusqu'à 2 (ETF) ou 4 (large50, borne de la grille, seulement à IC ≥ 0,09, donc
loin des seuils).

### Seuils mesurés

Pour chaque (univers, H, frais, split) :

- **IC gain > 0** : IC où le gain de Sharpe moyen (sur les tirages) face au 1/N devient durablement positif,
  interpolé linéairement entre deux points de grille (`crossing`, testé dans `tests/test_exp12.py`).
- **IC battant 1/N** : plus petit IC à partir duquel la **majorité** des tirages bat le 1/N avec Memmel-Holm < 5 %
  (Holm sur la grille d'IC, par tirage et par split), et ce jusqu'au bout de la grille (`sustained_from`).
- **IC exploité vs IC = 0** : même critère face à la même règle sur le bruit seul (même tirage). Ce test apparié
  est extrêmement puissant (nombres aléatoires communs : les deux séries diffèrent à peine) : il vaut **0,01 partout**,
  comme dans l'Exp. 11. Il n'apporte rien de plus ici et n'est pas commenté plus bas.

Le Politis-Romano n'est pas recalculé sur les 44 800 simulations (bootstrap trop coûteux) ; seul le Memmel l'est.

---

## 2. Résultats oracle

### Seuils d'IC (κ choisi sur la val)

**IC où le gain vs 1/N devient > 0** (test · val) :

| Frais | ETF, H = 5 | ETF, H = 21 | large50, H = 5 | large50, H = 21 |
|---|---|---|---|---|
| 0 bps | 0,000 · 0,022 | 0,000 · 0,000 | 0,003 · 0,000 | 0,009 · 0,010 |
| 5 bps | 0,034 · 0,059 | 0,011 · 0,010 | 0,021 · 0,017 | 0,016 · 0,020 |
| **10 bps** | **0,069 · 0,093** | **0,030 · 0,023** | **0,040 · 0,037** | **0,024 · 0,030** |
| 20 bps | 0,140 · 0,157 | 0,066 · 0,048 | 0,076 · 0,077 | 0,038 · 0,049 |

**Plus petit IC battant le 1/N** (Memmel-Holm < 5 % pour la majorité des 20 tirages ; « — » = jamais sur la
grille, IC ≤ 0,30) :

| Frais | ETF, H = 5 | ETF, H = 21 | large50, H = 5 | large50, H = 21 |
|---|---|---|---|---|
| 0 bps | 0,15 · 0,30 | 0,30 · — | 0,15 · 0,15 | 0,15 · — |
| 5 bps | 0,20 · 0,30 | 0,30 · — | 0,15 · 0,15 | 0,15 · — |
| **10 bps** | **0,30 · 0,30** | **— · —** | **0,15 · 0,20** | **0,20 · —** |
| 20 bps | 0,30 · — | — · — | 0,20 · 0,20 | 0,20 · — |

Le 0,092 de la Phase 6 (un seul tirage du bruit) se retrouve dans la fourchette : 0,069 (test) – 0,093 (val) en
moyenne sur 20 tirages. De même, le « 0,20 pour battre le 1/N » de la Phase 6 devient 0,30 pour la majorité des
tirages : le tirage 2026 était plutôt favorable. **La réalisation du bruit compte** : l'écart-type du Sharpe entre
tirages est de 0,03 à IC ≈ 0 et de 0,15–0,40 dès que la règle tilte fort.

![Gain de Sharpe vs IC selon largeur, horizon et frais](../experiments/results/exp12_ic_breadth/ic_threshold_breadth.png)

### Gain de Sharpe vs 1/N à 10 bps (moyenne des 20 tirages, test · val)

| IC | ETF, H = 5 | ETF, H = 21 | large50, H = 5 | large50, H = 21 |
|---|---|---|---|---|
| 0 | −0,10 · −0,10 | −0,02 · −0,01 | −0,10 · −0,05 | −0,03 · −0,02 |
| 0,05 | −0,03 · −0,05 | +0,02 · +0,03 | +0,08 · +0,03 | +0,10 · +0,04 |
| 0,10 | +0,10 · +0,02 | +0,15 · +0,14 | +0,68 · +0,47 | +0,45 · +0,21 |
| 0,20 | +0,74 · +0,46 | +0,50 · +0,41 | +2,02 · +1,47 | +1,17 · +0,60 |
| *Sharpe 1/N* | *0,53 · 1,18* | *0,53 · 1,18* | *0,65 · 0,88* | *0,65 · 0,88* |

Turnover annuel de la règle à 10 bps : ≈ 14 (H = 5) et ≈ 3–4 (H = 21) aux IC faibles (κ = 0,25), jusqu'à 70–95
(H = 5) et 17–23 (H = 21) aux IC élevés (κ = 2–4).

---

## 3. Loi fondamentale : IR ≈ IC·√BR

### Pente de l'IR actif en fonction de l'IC (brut de frais, κ = 0,5)

IR actif = rendement de la règle moins celui du 1/N, annualisé, divisé par sa volatilité (tracking error). Pente
d'une régression linéaire sur IC ≤ 0,10. À κ fixé, cet IR ne dépend presque pas de l'échelle du tilt.

| Univers | H | BR (paris/an) | √BR | Pente mesurée test · val | Efficacité (pente/√BR) test · val | Pente relative mesurée | Prédite (√BR) |
|---|---|---|---|---|---|---|---|
| etf | 5 | 504 | 22,4 | 14,2 · 11,9 | 0,63 · 0,53 | 1 | 1 |
| etf | 21 | 120 | 11,0 | 6,5 · 5,7 | 0,60 · 0,52 | 0,46 · 0,47 | 0,49 |
| large50 | 5 | 2 520 | 50,2 | 36,6 · 30,3 | 0,73 · 0,60 | 2,57 · 2,53 | 2,24 |
| large50 | 21 | 600 | 24,5 | 18,9 · 14,0 | 0,77 · 0,57 | 1,33 · 1,17 | 1,09 |

- **L'effet horizon est exactement celui de la loi** (0,46–0,47 pour 0,49).
- **L'effet largeur est un peu plus fort que prévu** (2,5 pour 2,24) : les 10 ETFs sont très corrélés entre eux
  (SPY, QQQ, XLK, XLI…), ce qui réduit leur nombre de paris *effectivement* indépendants. L'« efficacité » (le
  coefficient de transfert de Grinold-Kahn, ici < 1 car le tilt exponentiel n'est pas le portefeuille optimal et
  les actifs ne sont pas indépendants) passe de 0,53–0,63 (ETF) à 0,60–0,77 (actions).

### Seuils relatifs à ETF / H = 5 (κ = 0,5 fixe, frais > 0)

Si le coût annuel à surmonter était fixe, le seuil serait ∝ 1/√BR. Mais à κ fixé le turnover est ∝ 1/H et ne
dépend pas de N (mesuré : 26 → 6,4 de H = 5 à H = 21, identique pour 10 et 50 actifs). Le seuil ≈ coût / pente
est alors ∝ (1/H) / √(N/H) = **1/√(N·H)**.

| Cellule | Seuil relatif mesuré (5 / 10 / 20 bps, test) | val | Prédit 1/√BR | Prédit 1/√(N·H) |
|---|---|---|---|---|
| ETF, H = 21 | 0,29 / 0,40 / 0,46 | 0,23 / 0,28 / 0,33 | 2,05 | 0,49 |
| large50, H = 5 | 0,59 / 0,55 / 0,53 | 0,37 / 0,45 / 0,51 | 0,45 | 0,45 |
| large50, H = 21 | 0,48 / 0,35 / 0,29 | 0,36 / 0,34 / 0,32 | 0,92 | 0,22 |

- **Largeur** : mesuré 0,37–0,59 pour 0,45 prédit. La loi fonctionne.
- **Horizon** : la loi nue se trompe de sens (elle prédit un seuil ×2). Avec les coûts, la prédiction 0,49 a la
  bonne direction ; le mesuré est encore plus favorable (0,23–0,46). Un signal plus lent coûte bien moins cher, et
  ce gain l'emporte sur la perte de paris.
- **Largeur × horizon** : les deux effets ne se multiplient pas tout à fait (0,29–0,48 mesuré pour 0,22 prédit).

---

## 4. Étage PPO (VLab, 30 seeds)

Objectif : vérifier si la largeur aide aussi l'agent appris, ou seulement l'oracle. Dans l'Exp. 11 (10 ETFs, H = 5),
PPO LOOSE exploitait significativement le signal à partir d'IC = 0,20 (+0,031 de Sharpe vs IC = 0, p-Holm 0,006),
sans jamais battre le 1/N.

Configs : PPO **LOOSE** (τ = 1, bande 5 %, sans pénalité, épisodes tronqués) et PPO **BASE** (config gelée), 200k pas,
30 seeds, frais 10 bps, sur **large50** × H ∈ {5, 21} × IC ∈ {0 ; 0,05 ; 0,10 ; 0,20}. Soit 480 runs, **84 min** sur
18 CPU (VLab). 0,05 ≈ 1,25–2× le seuil oracle à 10 bps, 0,20 = seuil d'apprentissage de PPO LOOSE dans l'Exp. 11 et
5 à 8 fois le seuil oracle de large50. large50 à H = 5 isole l'effet de la largeur (même horizon que l'Exp. 11) ;
H = 21 l'effet de l'horizon. Observation : 354 features + 50 colonnes de signal + 51 poids = 455 dimensions.

Sorties : `experiments/results/exp12_ic_breadth/ppo_large50_h{5,21}/` (métriques, courbes, manifeste),
`ppo_summary.csv` (Sharpe des seeds, gain vs 1/N, Δ vs IC = 0 : Welch sur les seeds et Memmel sur le portefeuille
ensemble, Holm par split), log brut `experiments/results/exp12_ppo.log`.

### Sharpe moyen des 30 seeds (test 2022–2026 · val 2019–2021, 10 bps)

1/N mensuel : **0,647** en test, **0,879** en val.

| Méthode | IC 0 | IC 0,05 | IC 0,10 | IC 0,20 | Turnover/an |
|---|---|---|---|---|---|
| PPO BASE, H = 5 | 0,660 · 0,883 | 0,664 · 0,892 | 0,666 · 0,885 | 0,666 · 0,883 | 0,5–0,6 |
| PPO BASE, H = 21 | 0,664 · 0,887 | 0,662 · 0,890 | 0,663 · 0,888 | 0,653 · 0,893 | 0,5–0,6 |
| PPO LOOSE, H = 5 | 0,429 · 0,754 | 0,420 · 0,757 | 0,430 · 0,754 | 0,435 · 0,757 | 32–33 |
| PPO LOOSE, H = 21 | 0,422 · 0,759 | 0,426 · 0,756 | 0,429 · 0,752 | 0,425 · 0,752 | 32–33 |

Écart-type entre seeds : 0,015–0,029.

### Gain vs 1/N et gain attribuable au signal (test 2022–2026)

Δ = Sharpe moyen à cet IC moins Sharpe moyen de la même méthode à IC = 0 ; p = Memmel sur le portefeuille moyen
des 30 seeds, brut (Holm par split = 1,00 partout, sauf 0,94 pour deux cellules LOOSE H = 21 en val).

| Test 2022–2026, 10 bps | IC 0 | IC 0,05 | IC 0,10 | IC 0,20 |
|---|---|---|---|---|
| Oracle large50, H = 5 : gain vs 1/N | −0,10 | +0,08 | +0,68 | +2,02 |
| PPO LOOSE large50, H = 5 : gain vs 1/N (Δ vs IC = 0, p) | −0,218 | −0,226 (−0,009, 0,08) | −0,217 (+0,001, 0,86) | −0,212 (+0,006, 0,24) |
| PPO BASE large50, H = 5 | +0,013 | +0,017 (+0,003, 0,54) | +0,019 (+0,006, 0,32) | +0,020 (+0,006, 0,25) |
| Oracle large50, H = 21 : gain vs 1/N | −0,03 | +0,10 | +0,45 | +1,17 |
| PPO LOOSE large50, H = 21 | −0,225 | −0,221 (+0,003, 0,48) | −0,218 (+0,006, 0,17) | −0,222 (+0,002, 0,65) |
| PPO BASE large50, H = 21 | +0,017 | +0,015 (−0,002, 0,75) | +0,016 (−0,001, 0,93) | +0,006 (−0,011, 0,12) |

En val, même image : |Δ vs IC = 0| ≤ 0,009 (BASE H = 5 à IC 0,05, p 0,15), aucun p brut < 0,07.

### Lecture

1. **Aucun gain attribuable au signal, ni pour BASE ni pour LOOSE, sur les deux horizons, jusqu'à IC = 0,20.** Les
   24 écarts vs IC = 0 (test et val) restent dans ±0,011 de Sharpe, sans signe constant, aucun significatif après
   Holm. À IC = 0,20, l'oracle gagne +2,1 de Sharpe sur son propre IC = 0 (H = 5) ; PPO LOOSE en capte moins de 1 %.
2. **PPO BASE reste sourd**, comme dans l'Exp. 11 : 0,66 en test à tous les IC, turnover ≈ 0,5/an. Son léger
   avantage sur le 1/N (+0,013 à +0,020) est le même à IC = 0 : c'est l'effet mécanique déjà décrit (poche de cash,
   pas de rééquilibrage), non significatif (Memmel p ≥ 0,42 en test).
3. **PPO LOOSE fait significativement moins bien que le 1/N** (−0,21 à −0,23 en test, −0,12 à −0,13 en val ;
   Memmel p < 0,001) : ~32 rotations/an à 10 bps coûtent ≈ 3,2 % par an, sans contrepartie.
4. **La largeur aide l'oracle mais pas l'agent.** Sur 10 ETFs (Exp. 11), PPO LOOSE tirait +0,031 d'un IC de 0,20 ;
   sur 50 actions, plus rien, alors que le seuil oracle y est presque divisé par 2 (0,069 → 0,040) et que l'oracle y gagne près de 3 fois plus
   (+2,02 contre +0,74 à IC = 0,20). Le
   seuil d'*apprentissage* de PPO s'éloigne quand le seuil d'*exploitabilité* se rapproche.
5. **L'horizon n'y change rien non plus** : H = 21 réduit le coût de la règle oracle, mais PPO LOOSE tourne autant
   (32/an) aux deux horizons. Il ne découvre pas qu'un signal lent appelle un rééquilibrage lent.

Hypothèses, **non testées ici** : l'observation passe de 84 à 455 dimensions et l'action de 11 à 51, avec le même
budget de 200k pas ; chaque colonne de signal ne concerne qu'un actif sur 50, donc un poids d'action sur 50 ; la
récompense journalière d'un portefeuille de 50 titres est bruitée par tous les autres. Un budget plus grand, une
architecture partagée entre actifs (type EIIE) ou une récompense relative au 1/N pourraient changer le résultat ;
ce n'est pas mesuré.

**Conséquence.** Le diagnostic se précise : l'information disponible est sous le seuil (§ 2, Exp. 13), *et* PPO,
tel qu'entraîné ici, n'exploite pas des signaux 5 à 8 fois au-dessus de ce seuil sur un univers large. Les deux
verrous s'additionnent : trouver un meilleur signal ne suffirait pas sans un agent plus efficace en échantillons.

---

## 5. Limites

- **Biais du survivant** de `large50` (les 50 plus grosses capitalisations de fin 2009 *encore cotées*) : il gonfle
  le 1/N actions, mais touche de la même façon la règle et sa référence. Le signal étant synthétique, le seuil d'IC
  en dépend peu.
- L'IC contrôlé est celui de Pearson **dans le temps**, actif par actif. La loi fondamentale parle d'IC **en coupe**.
  Les deux sont proportionnels ici (Exp. 11 : l'IC de Spearman en coupe vaut environ la moitié de l'IC TS sur les
  ETFs). Les *rapports* de seuils restent comparables, pas leurs niveaux absolus.
- Un seul test (2022–2026, ~4,9 ans) : à H = 21, il ne contient que ~59 décisions, d'où le manque de puissance.
- La règle oracle connaît l'IC (κ est choisi par IC sur la val). C'est une borne haute de ce qu'un agent peut tirer
  du signal, pas une stratégie réalisable.

## Reproduction

```bash
python -m experiments.exp12_ic_breadth --stage oracle --n-jobs 4   # ~2 min, réécrit oracle_runs.csv.gz + rapport
bash experiments/run_exp12_server.sh                               # étage PPO, serveur (84 min sur 18 CPU)
python -m experiments.exp12_ic_breadth --report-only               # tableaux + figure depuis les CSV (~6 s)
```
