# Résultats — Phase 6 (contrôle positif, dissection de la politique, règle interprétable)

## Cadre

La Phase 6 répond aux deux dernières questions qu'un jury pose forcément :

1. **« Votre agent sait-il exploiter un signal quand il en existe un, ou la cage `tau = 2 / trade_band = 20 %`
   l'en empêche-t-elle ? »** → Exp. 11, contrôle positif avec un signal synthétique d'IC connu.
2. **« Concrètement, qu'est-ce que le RL a appris ? »** → dissection post-hoc des 30 checkpoints `final_30seeds`
   et des 30 checkpoints `Meta-PPO`, puis une règle simple à 2 paramètres calibrée sans toucher au test.

Comme la Phase 5, c'est une étude **exploratoire** (conçue après le test) : elle ne modifie aucune conclusion
confirmatoire des Phases 1–4 et aucun code de ces phases (seul ajout dans `src/` : un flag `truncate` désactivé par
défaut). Tout a été calculé sur le serveur de l'école (VLab, 18 CPU). Scripts : `experiments/exp11_synthetic_ic.py`,
`experiments/exp_dissection.py`. Données : `experiments/results/exp11_synthetic_ic/`,
`experiments/results/dissection/`.

## Message principal

1. **PPO BASE est sourd par construction.** Même avec un signal d'IC 0,5 qu'une règle triviale transforme en Sharpe
   **1,65** en test, BASE reste à **0,54** (écart à IC = 0 : ≤ 0,01, p > 0,18). La cage `tau = 2 / bande 20 %`
   l'empêche d'exploiter *n'importe quel* signal. Son résultat nul ne dit donc rien, à lui seul, sur l'information
   contenue dans les features.
2. **Desserré, PPO apprend le signal, mais très mal.** PPO LOOSE (τ = 1, bande 5 %, sans pénalité, épisodes
   tronqués) exploite le signal de façon significative dès **IC = 0,20** (Memmel-Holm < 1 %). À IC = 0,5, il ne capte
   pourtant que **12 %** du gain de la règle oracle (+0,16 contre +1,36 de Sharpe) et ne bat jamais le 1/N : ses
   ~39 rotations par an coûtent environ 0,3 de Sharpe.
3. **L'IC minimal exploitable net de 10 bps est d'environ 0,09** (règle oracle, test ; 0,055 en val) pour passer
   devant le 1/N, et de **0,20–0,30** pour le battre de façon significative. Les meilleurs prédicteurs réels du
   projet ont un IC de rendement ≈ 0 (LightGBM, Phase 2 ; FinBERT à l'ouverture suivante, Phase 3). Ils sont donc
   un ordre de grandeur sous le seuil : **le verrou reste l'information**, et la Phase 6 le démontre par un
   argument indépendant de PPO.
4. **Ce que le RL a appris : un portefeuille constant.** La poche cash *voulue* par BASE vaut **9,1 % ± 0,1 %** et
   ne dépend d'aucune variable de régime (R² = 0,02 en test). L'écart actif voulu au 1/N n'est que de **0,8 %**.
   Les variations du cash *exécuté* (R² = 0,59) viennent de la dérive des prix, pas d'une décision. Meta-PPO, lui,
   fait un vrai timing (R² 0,24–0,41 en test), mais instable d'une période à l'autre (0,06–0,17 en val).
5. **Une règle « 1/N + 50 % de cash si VIX > 25 » ne fait pas mieux que l'agent.** Calibrée sur 2011–2021 seulement,
   elle fait 0,40 en test (BASE 0,54 ; 1/N 0,53) et 0,72 en walk-forward recalibré chaque année (BASE 0,82 ;
   1/N 0,81), sans écart significatif (Memmel p ≥ 0,11). Ne pas faire de timing était le bon choix.

---

## 1. Exp. 11 — Contrôle positif avec signal synthétique

### Construction du signal (IC exact)

Pour chaque actif *i* et chaque jour *t*, la cible est le rendement **tradable** à 5 jours
`f_i(t) = Open[t+6] / Open[t+1] − 1` (décision à la clôture de *t*, exécution à `Open[t+1]`, comme l'agent). On
standardise `f` en `z`, on tire un bruit gaussien `e`, on le **projette orthogonalement à `z`**, puis on le
re-standardise :

$$ s_i(t) = \mathrm{IC} \cdot z_i(t) + \sqrt{1-\mathrm{IC}^2}\; e_i^{\perp}(t) $$

La corrélation empirique `corr(s_i, f_i)` vaut alors **exactement** l'IC demandé, actif par actif et sur chaque
split (train, val, test). C'est vérifié par un test unitaire (`tests/test_exp11.py`, tolérance 1e-6, précision
float32) et mesuré dans `signal_ic_realized.csv`. Le même bruit sert pour tous les IC (nombres aléatoires communs) :
seule l'intensité du signal change. Les 10 colonnes `<ticker>_synth` s'ajoutent aux 74 features
(`cfg["features"] = "experiments.exp11_synthetic_ic:icXXX"`).

> **IC série temporelle vs IC en coupe.** L'IC contrôlé est celui de Pearson dans le temps. L'IC de Spearman *entre
> actifs* (celui qui compte pour choisir les actifs) est plus faible : 0,05 en test pour un IC de 0,10, 0,12 pour
> 0,20 et 0,31 pour 0,50.

Grille d'IC : {0 ; 0,02 ; 0,05 ; 0,10} comme prévu. Comme aucun agent ne décolle à 0,10, on l'a étendue à
{0,20 ; 0,30 ; 0,50} (`--ext`) pour trouver le point où l'apprentissage commence.

### Méthodes comparées (30 seeds chacune, frais 10 bps)

| Méthode | Description |
|---|---|
| PPO BASE | config gelée (τ = 2, bande 20 %, pénalité 0,005), 200k pas |
| PPO LOOSE | τ = 1, bande 5 %, **sans** pénalité de turnover, `truncate=True` (fin d'épisode = limite de temps, valeur bootstrapée) |
| BPTT-MLP | gradient exact, config retenue en Exp. 9 (early stopping sur la val) |
| Règle tilt signal | **référence oracle non apprise** : `w ∝ exp(0,5·s)`, rééquilibrée tous les 5 jours (1 run, déterministe) |

### Résultats — Sharpe moyen (30 seeds)

| IC | PPO BASE val / test | PPO LOOSE val / test | BPTT val* / test | Règle val / test |
|---|---|---|---|---|
| 0 | 1,186 / **0,540** | 0,942 / 0,231 | 1,212 / 0,307 | 1,066 / 0,285 |
| 0,02 | 1,191 / 0,544 | 0,939 / 0,235 | 1,216 / 0,294 | 1,109 / 0,337 |
| 0,05 | 1,191 / 0,536 | 0,940 / 0,238 | 1,226 / 0,305 | 1,173 / 0,416 |
| 0,10 | 1,187 / 0,543 | 0,954 / 0,243 | 1,256 / 0,265 | 1,281 / 0,548 |
| 0,20 | 1,191 / 0,537 | 0,990 / 0,262 | 1,418 / 0,126 | 1,503 / 0,815 |
| 0,30 | 1,197 / 0,549 | 1,030 / 0,300 | 1,665 / 0,202 | 1,732 / 1,086 |
| 0,50 | 1,188 / 0,542 | 1,125 / 0,392 | 2,404 / **0,590** | 2,201 / **1,647** |
| *1/N mensuel* | *1,183 / 0,526* | | | |

\* La val de BPTT est optimiste : elle sert à son early stopping. Seul son test est propre.

Turnover annuel : BASE ≈ 0,45, LOOSE ≈ 39, BPTT 12–35, règle ≈ 26.

![Gain de Sharpe vs IC](../experiments/results/exp11_synthetic_ic/sharpe_gain_vs_ic.png)

### Tests statistiques (Holm sur toutes les comparaisons d'un split)

**Gain attribuable au signal** (même méthode à IC = 0 comme référence, ce qui retire les effets mécaniques : cash de
BASE, frais de LOOSE) :

| Test 2022–2026 | IC 0,10 | IC 0,20 | IC 0,30 | IC 0,50 |
|---|---|---|---|---|
| PPO BASE : Δ Sharpe (p Welch) | +0,003 (0,60) | −0,002 (0,68) | +0,009 (0,19) | +0,002 (0,74) |
| PPO LOOSE : Δ Sharpe (Memmel-Holm) | +0,012 (0,58) | **+0,031 (0,006)** | **+0,069 (< 0,001)** | **+0,161 (< 0,001)** |
| BPTT : Δ Sharpe (p Welch) | −0,042 (0,58) | −0,181 (0,01) | −0,105 (0,10) | **+0,283 (< 0,001)** |
| Règle oracle : Δ Sharpe | +0,263 | +0,530 | +0,801 | +1,362 |

**Gain contre le 1/N** (Memmel sur l'ensemble des 30 seeds, Holm) : aucun agent ne bat significativement le 1/N, à
aucun IC. PPO LOOSE et BPTT (IC ≤ 0,3) font *significativement moins bien* (p-Holm < 0,05). La règle oracle le bat
significativement à partir d'IC = 0,20 en test (p-Holm = 0,018) et 0,30 en val.

### IC minimal exploitable (net de 10 bps)

| Méthode | IC où le gain vs 1/N devient > 0 (interp.) | Plus petit IC battant 1/N (Memmel-Holm < 5 %) | Plus petit IC exploité vs IC = 0 |
|---|---|---|---|
| Règle oracle | **0,092** (test) · 0,055 (val) | 0,20 (test) · 0,30 (val) | 0,01 |
| PPO LOOSE | jamais (≤ 0,5) | jamais | **0,20** (val et test) |
| BPTT-MLP | 0,47 (test) | 0,50 (val*) | 0,50 (val*) |
| PPO BASE | — (gain constant ≈ +0,01 : effet cash mécanique) | jamais | jamais |

### Lecture

- **La cage est un filtre total.** τ = 2 borne chaque poids dans [3,6 % ; 21,4 %], et la bande de 20 % supprime tout
  ordre plus petit (Phase 5). Avec la pénalité de turnover, PPO apprend la politique la moins risquée : ne rien
  faire. C'est optimal quand IC ≈ 0 (cas réel), mais cela rend BASE aveugle à tout signal.
- **PPO desserré a une très faible efficacité d'extraction.** Avec 84 features dont 74 de bruit et 200k pas, il
  s'oriente vers le signal (gain significatif dès IC = 0,20), mais beaucoup trop lentement par rapport au coût de
  son turnover. Un gradient exact (BPTT) extrait bien mieux le signal sur la période où il est sélectionné (val, qui
  suit l'oracle de près), mais ne le généralise en test qu'à IC = 0,5 : sous changement de régime (2022), les 74
  features de bruit l'emportent.
- **Conséquence pour le projet.** L'argument « le verrou est l'information » ne repose plus seulement sur l'Exp. 9.
  Il faudrait un IC d'au moins ~0,09 (oracle, coûts compris), et plutôt 0,2–0,5 pour qu'un agent appris en profite.
  Les meilleurs prédicteurs réels du projet sont à IC ≈ 0.

---

## 2. Dissection de la politique (post-hoc, zéro entraînement)

### PPO BASE — 30 checkpoints `final_30seeds`

On rejoue chaque checkpoint et on enregistre, chaque jour, les poids **voulus** (`softmax(action/τ)`, avant la bande)
et les poids **exécutés**. On régresse la moyenne des 30 seeds sur 4 variables de régime causales et standardisées
(VIX z-score, volatilité réalisée SPY 20 j, momentum SPY 60 j, turbulence de Kritzman & Li). Les erreurs sont de
Newey-West (20 lags).

| Cible (test 2022–2026) | Moyenne | Écart-type | R² | t VIX | t Vol. réal. | t Mom. 60j | t Turb. |
|---|---|---|---|---|---|---|---|
| Cash voulu | 9,1 % | **0,1 %** | 0,02 | 2,0 | −1,6 | 0,2 | 0,3 |
| Écart actif voulu vs 1/N (½·L1) | **0,8 %** | 0,2 % | 0,03 | −2,6 | −1,3 | −1,6 | 1,2 |
| Cash exécuté | 8,8 % | 0,5 % | 0,59 | 2,2 | 3,0 | −3,0 | −1,0 |

(Val : R² 0,075 / 0,020 / 0,451, mêmes ordres de grandeur.)

- La politique sort un portefeuille **constant** (cash à 9,1 % ± 0,1 %), avec quelques t-stats « significatives »
  sur des effets économiquement nuls (un dixième de point de cash).
- Le cash **exécuté** varie davantage (R² 0,59), mais c'est la **dérive** : quand les actions baissent (momentum
  négatif, vol élevée), la part du cash monte mécaniquement entre deux rééquilibrages.
- Les tilts voulus entre actifs sont minuscules et légèrement **contrariens** : corrélation de rang moyenne avec le
  momentum 60 j de −0,04 (val) et −0,02 (test), avec l'écart à la SMA50 de −0,05 / −0,02. C'est un léger
  rééquilibrage, pas une stratégie.

### Meta-PPO (Exp. 10) — 30 checkpoints

| Poids moyen des 30 seeds (test) | Moyenne | Écart-type | R² | t VIX | t Vol. réal. |
|---|---|---|---|---|---|
| Momentum 12-1 top-3 | 43,6 % | 30,4 % | 0,41 | **+3,6** | **−4,7** |
| Risk Parity 60 j | 19,3 % | 12,0 % | 0,41 | −3,2 | +5,3 |
| Min-Var Ledoit-Wolf | 19,6 % | 15,3 % | 0,24 | −3,4 | +2,2 |
| 1/N mensuel | 14,9 % | 9,9 % | 0,28 | −1,4 | +4,2 |
| Cash | 2,6 % | 12,7 % | 0,24 | −1,3 | −0,1 |

Meta-PPO fait un **vrai timing de régime** : quand la volatilité réalisée monte, il quitte le momentum pour les
stratégies défensives. Mais la relation est instable : R² de 0,06 à 0,17 seulement en val. Il ne se sert presque pas
du cash (2–3 %).

### Règle interprétable à 2 paramètres : « 1/N + x de cash quand VIX(t−1) > y »

Rééquilibrage mensuel et à chaque changement de régime. Grille x ∈ {0, 5, 10, 20, 30, 50 %} × y ∈ {15, 18, 20, 22,
25, 30, 35}, calibrée **uniquement sur 2011–2021** (train + val). Résultat : **x = 50 %, y = 25** (Sharpe de
calibration 0,98).

| | Val 2019–2021 (dans la calibration) | Test 2022–2026 | WF 2019–2026 (recalibré chaque année) |
|---|---|---|---|
| Règle VIX | 1,505 | **0,397** (MDD −16,4 %) | **0,718** |
| PPO BASE | 1,196 | 0,542 (MDD −16,0 %) | 0,823 |
| 1/N mensuel | 1,183 | 0,526 (MDD −17,8 %) | 0,808 |
| Règle − BASE (Memmel p / PR p) | +0,31 (0,13 / 0,14) | −0,15 (0,24 / 0,16) | −0,10 (0,11 / 0,08) |

Walk-forward : la règle choisit x = 0 (pur 1/N) en 2019–2020, puis 20–50 % de cash à VIX > 25. Elle perd surtout
en **2022** (−1,04 contre −0,51 pour BASE) : le VIX dépasse 25 pendant les rebonds autant que pendant les baisses,
et les allers-retours coûtent. Le timing par le VIX qui marchait sur 2011–2021 (Covid 2020) ne se généralise pas.
**Ne pas faire de timing, comme PPO BASE, était le bon choix hors échantillon.**

---

## 3. Synthèse

| Question du jury | Réponse chiffrée |
|---|---|
| La cage empêche-t-elle d'apprendre ? | **Oui** : BASE ignore même un signal d'IC 0,5 (oracle : 1,65 en test). C'est voulu, car les vrais prédicteurs sont à IC ≈ 0. |
| PPO sait-il exploiter un signal s'il existe ? | Desserré, **oui mais mal** : significatif dès IC 0,20, mais seulement 12 % du gain oracle à IC 0,5, et le turnover l'empêche de battre le 1/N. |
| IC minimal exploitable net de 10 bps ? | **≈ 0,09** pour égaler le 1/N, **0,20–0,30** pour le battre significativement (règle oracle hebdomadaire). |
| Qu'a appris BASE ? | Un portefeuille constant : 9,1 % de cash ± 0,1 %, 0,8 % d'écart actif, aucune dépendance au régime. |
| Une règle simple fait-elle mieux ? | Non : la règle VIX (50 %, > 25) perd en test (0,40) et en WF (0,72). |

### Reproduction (serveur)

```bash
python -m experiments.exp11_synthetic_ic --stage ppo  --seeds 30 --n-jobs 18          # 240 runs, ~37 min
python -m experiments.exp11_synthetic_ic --stage bptt --seeds 30 --n-jobs 18          # 120 runs, ~9 min
python -m experiments.exp11_synthetic_ic --ext --stage ppo  --seeds 30 --n-jobs 18    # IC 0,2-0,5, ~28 min
python -m experiments.exp11_synthetic_ic --ext --stage bptt --seeds 30 --n-jobs 18
python -m experiments.exp11_synthetic_ic --stage rule                                 # règle + rapport
python -m experiments.exp_dissection                                                   # ~3 min, checkpoints requis
```

Mettre `CUDA_VISIBLE_DEVICES=` sur le serveur : PPO-MLP est plus lent sur le T4 que sur CPU.
