# Résultats — Phase 3 (news et FinBERT, Exp. 6c)

Question : **ajouter le sentiment des news financières aux features de prix apporte-t-il un gain significatif ?**
Calculs faits sur le serveur de l'école (GPU Tesla T4 pour FinBERT, 18 CPU pour les 180 entraînements PPO).
Données brutes : `experiments/results/exp6c_news/` et `exp6c_news_loose/`. Script : `experiments/exp6c_news.py`.

## Message principal

1. **Le sentiment FinBERT mesure quelque chose de réel.** Le jour de la news, il est corrélé aux rendements en
   coupe transverse (IC de Spearman 0,08 à 0,11, t-stat de 5 à 8, stable sur train, val et test).
2. **Mais l'information est déjà dans les prix quand l'agent peut agir.** Dès l'ouverture suivante, l'IC tombe à
   ~0 (|t| ≤ 2,1 à 1, 5 et 20 jours, sur les trois périodes).
3. **Logiquement, l'agent n'en tire rien.** Marché seul, marché + news, placebo (news périmées d'un an) et fusion
   gated sont indiscernables : écarts de Sharpe de ±0,003 sur 30 seeds, p > 0,6 sur la validation comme sur le test.
4. **Ce n'est pas un artefact des contraintes d'action.** Avec un agent moins bridé (τ = 1, bande 10 %), les news le
   font trader 32 à 42 % de plus et dégradent légèrement son Sharpe (−0,02 à −0,03, p ≈ 0,04 à 0,13).
5. Cela renforce la conclusion de la Phase 2 : le facteur limitant est l'**information** disponible au moment de
   décider, pas l'algorithme ni l'architecture.

## Données

| Étape | Détail |
|---|---|
| Source | **FNSPID** (Dong et al., KDD 2024, Hugging Face) : `All_external.csv` (5,7 Go) + `nasdaq_exteral_data.csv` (23 Go), 28,6 M de lignes |
| Univers | 10 actions US, choisies par une **règle indépendante des rendements** : le plus grand nombre *minimal* de news par an sur 2013–2023 (ETFs et ADRs exclus) → MRK, QCOM, KO, MU, MS, BIIB, PEP, ORCL, WFC, FDX |
| Volume | 89 294 titres (78 154 uniques), de 2011 à 2023-12-16, de 2 à 2 100 par action et par an. Au moins une news sur 78 % des couples action × jour |
| Sentiment | `ProsusAI/finbert` sur les titres, en fp16 sur le T4 (< 1 min) ; score = P(positif) − P(négatif) |
| Période | Train 2011-03 → 2018, val 2019–2021, **test 2022 → 2023-12-14** (fin des news FNSPID) |

**Pourquoi pas les actions du cadrage (AAPL, MSFT, AMZN…) ?** FNSPID n'a presque aucune news pour elles avant
2022 (MSFT : aucune de 2011 à 2021 ; AAPL, AMZN et META : seulement en 2020). Les ETFs de la Phase 2 ont aussi des trous (SPY : rien avant 2017,
XLV : rien en 2021–2022). Entraîner sur 2011–2018 avec des features news vides n'aurait rien mesuré.

**Alignement temporel (anti look-ahead, testé dans `tests/test_news.py`).** Une news est utilisable à la clôture
du premier jour de bourse où elle est publiée avant 16h00 ET. 99,8 % des news FNSPID sont datées **sans heure** :
elles ne sont utilisées qu'à la clôture du **jour de bourse suivant** leur date (hypothèse prudente).

**Features par action** (3 × 10 = 30 colonnes ajoutées aux 74 de la Phase 2) : sentiment à décroissance
exponentielle `S/(N+1)` (demi-vie 3 jours ; le +1 ramène vers 0 quand les news vieillissent), `log(1 + nb news)`
en z-score glissant 252 jours, et un indicateur `has_news`.

## Le signal existe-t-il ? (IC de Spearman, `ic_sentiment.png`)

IC moyen par jour entre le sentiment des news devenues connues en t et le rendement des 10 actions :

| Fenêtre de rendement | Train | Val | Test | Tradable ? |
|---|---|---|---|---|
| Jour de la news (C[t−2] → C[t−1]) | **0,079** (t=8,3) | **0,114** (t=7,6) | **0,086** (t=5,1) | non |
| Lendemain (C[t−1] → C[t]) | 0,033 (t=3,4) | 0,027 (t=1,9) | 0,005 (t=0,3) | non (déjà passé) |
| Ouverture t+1 → t+2 | 0,006 | 0,001 | −0,005 | **oui** |
| Ouverture t+1 → t+6 | 0,011 | 0,006 | 0,005 | oui |
| Ouverture t+1 → t+21 | 0,004 | 0,003 | −0,048 | oui |

Pour les horizons de 5 et 20 jours, la t-stat est calculée sur des jours non chevauchants : avec des horizons qui se
chevauchent, des news *aléatoires* donnaient t = 4 lors d'un test à blanc.

Lecture : le marché réagit aux news le jour même (et un peu le lendemain sur 2011–2021), puis plus rien.
Attention, une partie de la corrélation du jour même est **inverse** : certains titres *décrivent* le mouvement de
prix (« X shares rise after… »).

## L'agent en tire-t-il quelque chose ? (30 seeds par config, 200k pas, config BASE de la Phase 2)

| Config | Sharpe val | Sharpe test | MDD test | Turnover test /an |
|---|---|---|---|---|
| Marché seul | 0,973 ± 0,033 | 0,141 ± 0,037 | −20,5 % | 0,95 |
| Marché + news | 0,970 ± 0,031 | 0,143 ± 0,039 | −20,2 % | 0,85 |
| Marché + news périmées (placebo) | 0,977 ± 0,026 | 0,144 ± 0,038 | −20,3 % | 0,90 |
| Fusion gated marché / news (GMU) | 0,971 ± 0,048 | 0,144 ± 0,044 | −20,4 % | 1,25 |
| *1/N mensuel* | *0,954* | *0,153* | *−22,6 %* | *1,10* |
| *Risk parity 60 j* | *0,959* | *0,218* | *−17,1 %* | *1,69* |
| *Markowitz min-var (LW)* | *0,702* | *0,248* | *−12,6 %* | *1,84* |
| *Momentum 12-1 top-3* | *0,257* | *−0,170* | *−24,8 %* | *4,33* |

Tests contre « Marché seul » (Sharpe des 30 seeds) :

| Config | Écart val [IC 95 % bootstrap] | p Welch val | Écart test [IC 95 %] | p Welch test |
|---|---|---|---|---|
| Marché + news | −0,003 [−0,019 ; +0,012] | 0,68 | +0,001 [−0,018 ; +0,020] | 0,91 |
| Placebo | +0,003 [−0,011 ; +0,018] | 0,66 | +0,002 [−0,017 ; +0,021] | 0,83 |
| Fusion gated | −0,003 [−0,023 ; +0,018] | 0,80 | +0,003 [−0,017 ; +0,023] | 0,80 |

- Avec 30 seeds, on aurait détecté un écart d'environ 0,02 de Sharpe. Il n'y en a pas : les news réelles ne font
  pas mieux que les mêmes news décalées d'un an.
- Comme en Phase 2, l'agent reste proche du 1/N (val : légèrement au-dessus ; test : légèrement en dessous). Sur
  ce test 2022–2023, ce sont les stratégies défensives (min-variance, risk parity) qui gagnent.
- Figures : `sharpe_seeds_{val,test}.png`, `equity_drawdown_{val,test}.png`.

## Contrôle : l'agent n'est-il pas simplement bridé près du 1/N ?

Objection naturelle : avec τ = 2 et une bande de 20 %, l'agent ne peut presque pas s'écarter du 1/N, donc même un bon
signal serait inexploitable. On refait la comparaison avec les contraintes relâchées de l'Exp. 2 (τ = 1,
bande 10 % ; en Exp. 2, turnover de 18 /an contre 0,5) :

| Config (τ = 1, bande 10 %) | Sharpe val | Turnover val /an | Sharpe test | Turnover test /an |
|---|---|---|---|---|
| Marché seul | 0,883 ± 0,050 | 20,9 | 0,056 ± 0,059 | 20,9 |
| Marché + news | 0,860 ± 0,066 | 29,7 | 0,027 ± 0,069 | 27,5 |
| Écart [IC 95 %], p Welch / Mann-Whitney | −0,023 [−0,052 ; +0,007], p = 0,13 / 0,04 | | −0,029 [−0,061 ; +0,003], p = 0,09 / 0,11 | |

- Libéré, l'agent **réagit** aux news : il trade 32 à 42 % de plus. Mais ces ordres supplémentaires ne rapportent
  rien et coûtent des frais : le Sharpe baisse légèrement (à la limite de la significativité).
- Les deux versions relâchées font moins bien que la config bridée (0,97 en val) et que le 1/N. C'est le même
  constat que l'Exp. 2 : plus l'agent s'écarte du 1/N, plus il perd en frais ce qu'il ne gagne pas en signal.
- Le résultat nul de la config bridée ne vient donc pas des contraintes. Sans contraintes, les news nuisent plutôt.

## Limites

- **Horodatage** : sans l'heure de publication, on ne peut pas utiliser une news le jour même. L'IC du lendemain
  (0,03 sur 2011–2021) aurait peut-être été partiellement exploitable avec des horodatages précis (Alpaca/Benzinga
  en fournit, mais demande une clé API).
- **Titres seulement**, et FNSPID rattache parfois à un ticker des news sur d'autres sociétés (« Amgen Revenue
  Slipped » classé BIIB). Scorer le texte complet est possible sur le GPU, mais ça ne change pas le problème de fond
  (l'information arrive trop tard).
- **Univers différent de la Phase 2** (imposé par la couverture des news) et **test court** (2 ans, fin des données
  FNSPID en décembre 2023).
- **Biais de survie** léger : les 10 actions sont cotées sur toute la période (comme toute sélection faite a
  posteriori).
