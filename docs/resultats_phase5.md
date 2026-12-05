# Résultats — Phase 5 (étude exploratoire post-diagnostic : décomposition causale, BPTT et méta-allocation RL)

## Cadre méthodologique

> **Protocole confirmatoire vs étude exploratoire.** Les Phases 1 à 4 (`docs/resultats_phase2.md`,
> `docs/resultats_phase3.md`, `docs/resultats_phase4.md`) constituent le **protocole confirmatoire gelé** du projet :
> toutes les décisions de conception y ont été prises sur la validation (2019–2021) avant une évaluation finale
> unique sur le test (2022–2026). La **Phase 5** est une **étude exploratoire post-diagnostic** conçue après avoir
> observé le jeu de test. Toute performance observée sur 2022–2026 est donc interprétée avec prudence et soumise
> systématiquement à :
> 1. des tests d'**incertitude de marché** — Memmel (2003) et Politis–Romano (1994, bootstrap par blocs stationnaires)
>    — en plus des tests inter-seeds (Welch / Mann-Whitney) ;
> 2. **30 seeds** systématiques et le **Deflated Sharpe Ratio** (DSR) cumulé ;
> 3. un **walk-forward annuel chaîné sur 2019–2026** (8 années × 30 seeds = 240 entraînements par méthode, fenêtre
>    expansive strictement causale).

Question d'ensemble : **pourquoi `PPO-MLP BASE` est-il si proche du `1/N`, le verrou vient-il de PPO / de ses
contraintes ou de l'information journalière, et un problème de méta-allocation mensuelle mieux posé permet-il d'en
sortir ?** Calculs effectués sur le serveur de l'école (VLab, 18 CPU ; zéro entraînement pour les diagnostics).
Scripts : `experiments/exp_diagnostics.py`, `experiments/exp9_bptt.py`, `experiments/exp10_meta.py`. Données brutes :
`experiments/results/diagnostics/`, `experiments/results/exp9_bptt/`, `experiments/results/exp10_meta/`.

## Message principal

1. **`PPO-MLP BASE` est quasi-indiscernable d'un portefeuille `10/11·(1/N) + 1/11·Cash` figé.** Sur le test, sa
   régression sur `1/N` donne $R^2 = 0{,}9987$, $\beta_{1/N} = 0{,}907 \approx 10/11$, un alpha non significatif de
   $+0{,}20\,\%$/an ($p = 0{,}304$) et une Tracking Error de $0{,}42\,\%$/an face au contrôle `10/11 + Cash`. Les
   30 checkpoints VLab n'envoient aucun ordre sur **99,39 %** des jours de test (7,5 jours de trade sur 1 232).
2. **Aléa d'entraînement ≠ aléa de marché.** Le petit écart de Sharpe de BASE sur `1/N` ($+0{,}016$) est reproductible
   d'une seed à l'autre ($p = 0{,}004$), mais **non significatif face à l'incertitude de marché** : Memmel
   $z = 1{,}01$ ($p = 0{,}314$) et Politis–Romano $p = 0{,}241$ en test ; Memmel $z = 0{,}75$ ($p = 0{,}452$) et
   Politis–Romano $p = 0{,}410$ en walk-forward 2019–2026, où un simple **`1/11 Buy&Hold` sans aucun ordre** atteint
   `0,840` contre `0,825` pour l'agent.
3. **Exp. 9 (BPTT) tranche la cause : le verrou est l'information journalière, pas PPO.** Sans la « cage »
   (`tau = 2`, bande 20 %) et avec un gradient analytique exact à travers la mécanique du portefeuille, le même MLP
   `[64, 64]` égalise BASE en validation (`1,205` vs `1,196`) mais **s'effondre en test (`0,351 ± 0,252`,
   Memmel $p = 0{,}001$) et en walk-forward (`+0,131`, $p = 0{,}004$)** par sur-apprentissage du bruit quotidien.
4. **Exp. 10 (Méta-allocation RL mensuelle) apprend une vraie rotation active et domine nettement l'ensemble glissant
   de Yang et al. (2020), mais ne bat pas significativement un mix statique hors-échantillon.** `Meta-PPO` termine
   #1 sur le test (Sharpe `0,572 ± 0,068`, ensemble `0,591`, Calmar `0,776`, MDD `−15,3 %`), mais son avance reste
   dans le bruit de marché (Memmel $p = 0{,}724$ vs `1/N`, $p = 0{,}406$ vs `1/5 statique`) et il passe derrière
   `1/5 statique`, `1/N` et `PPO BASE` en validation (`1,091`) comme en walk-forward 2019–2026 (`0,763`).

---

## 1. Décomposition causale de `PPO-MLP BASE` & tests d'incertitude marché

Analyse 100 % post-hoc des courbes `final_30seeds` (validation 2019–2021, test 2022–2026) et `exp7_seeds/walkforward`
(chaîné 2019–2026), augmentée de deux baselines contrôles évaluées dans le même `PortfolioTradingEnv` :
- **`10/11·(1/N) + 1/11·Cash` (mensuel)** : fixe 1/11 sur le cash et 1/11 sur chacun des 10 ETFs, rebalancé tous les
  21 jours ;
- **`1/11 Buy&Hold` (drift libre)** : achat initial à 1/11 sur les 11 slots, puis zéro ordre jusqu'à la fin.

### Mécanisme structurel : bornes du softmax et inactivité de la bande morte

- **Bornes mathématiques (`Box(-1, 1)` + `softmax(a / 2,0)` sur 11 slots)** : pour toute action $a \in [-1, 1]^{11}$,
  le rapport maximal entre deux poids vaut $e^{2/\tau} = e \approx 2{,}72$. Chaque poids (cash inclus) est donc
  mathématiquement confiné dans **`[3,55 % ; 21,37 %]`** (exposition aux 10 actifs risqués bornée à
  `[78,63 % ; 96,45 %]`, distance $L_1$ maximale à l'équipondéré $1/11$ de `0,489`).
- **Effet de `trade_band = 0,20` (vérifié sur les 30 checkpoints VLab de `final_30seeds`)** :
  - **Test (1 232 jours)** : **`99,39 %`** des jours ont `turnover == 0` (en moyenne **7,5 jours de trade** sur
    4,9 ans ; poids cash moyen **`8,79 %`**, très proche de $1/11 = 9{,}09\,\%$).
  - **Validation (756 jours)** : **`99,51 %`** des jours à `turnover == 0` (**3,7 jours de trade** sur 3 ans ;
    cash moyen `7,94 %`).

### Décomposition OLS et comparaison aux contrôles

Régression OLS en excès du taux sans risque $(r_p - r_f) = \alpha + \beta (r_{1/N} - r_f) + \varepsilon$ de
l'ensemble équipondéré des 30 seeds (en validation et test) et de la courbe médiane chaînée (en walk-forward, hors
7 pas de transition inter-annuels soit 1 982 jours intra-annuels) :

| Période | $\rho$ vs `1/N` | $R^2$ | $\beta_{1/N}$ | $\alpha_{\text{ann}}$ ($p$) | TE vs `10/11+Cash` | IR vs `10/11+Cash` | Memmel vs `1/N` ($z$, $p$) | PR vs `1/N` ($p$, IC 95 %) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Validation (2019–2021, ens. 30 seeds) | 0,9993 | 0,9985 | 0,924 | +0,25 % (0,492) | 0,74 %/an | 0,80 | $z = 0{,}65$, $p = 0{,}516$ | $p = 0{,}618$ $[-0{,}050\,;\,+0{,}055]$ |
| **Test (2022–2026, ens. 30 seeds)** | **0,9994** | **0,9987** | **0,907** | **+0,20 % (0,304)** | **0,42 %/an** | **0,48** | **$z = 1{,}01$, $p = 0{,}314$** | **$p = 0{,}241$ $[-0{,}012\,;\,+0{,}043]$** |
| Walk-forward (2019–2026, méd. 30 seeds) | 0,9984 | 0,9967 | 0,912 | +0,23 % (0,414) | 0,80 %/an | 0,35 | $z = 0{,}75$, $p = 0{,}452$ | $p = 0{,}410$ $[-0{,}025\,;\,+0{,}049]$ |

Comparaison directe de `PPO-MLP BASE` aux deux contrôles et aux principales baselines (données exactes de
`experiments/results/diagnostics/summary_test.csv`, `summary_walkforward.csv` et `causal_decomposition.json`) :

| Stratégie | Sharpe val | Sharpe test | CAGR test | MDD test | Sharpe WF 19–26 | MDD WF | Memmel $p$ vs `1/N` (test / WF) |
|---|---:|---:|---:|---:|---:|---:|---|
| Momentum 12-1 top-3 | 1,061 | 0,567 | 13,1 % | −17,5 % | 0,856 | −23,4 % | 0,879 / 0,839 |
| **PPO-MLP BASE (ens. / méd. 30 seeds)** | **1,198** | **0,543** | **10,3 %** | **−16,0 %** | **0,825** | **−25,7 %** | **0,314 / 0,452** |
| `1/N` mensuel | 1,183 | 0,526 | 10,6 % | −17,8 % | 0,810 | −28,5 % | — |
| **`10/11·(1/N) + 1/11·Cash` (mensuel)** | **1,188** | **0,525** | **10,1 %** | **−16,2 %** | **0,811** | **−26,0 %** | 0,367 / 0,595 |
| **`1/11 Buy&Hold` (drift libre)** | **1,212** | **0,522** | **10,2 %** | **−15,7 %** | **0,840** | **−24,6 %** | 0,939 / 0,373 |
| Risk parity inverse-vol 60j | 1,227 | 0,445 | 9,1 % | −17,3 % | 0,771 | −25,0 % | 0,166 / 0,458 |
| Buy&Hold SPY | 1,136 | 0,430 | 10,7 % | −24,8 % | 0,741 | −33,7 % | 0,498 / 0,468 |
| Markowitz min-variance (LW) | 1,208 | 0,180 | 5,6 % | −19,4 % | 0,512 | −19,8 % | 0,168 / 0,196 |

- **Aléa d'entraînement vs aléa de marché :** en Phase 4, le t-test des 30 seeds contre la constante `1/N` donnait
  $p = 0{,}004$ (70 % des seeds au-dessus). Ce test ne mesure que la **reproductibilité entre seeds** sur une même
  trajectoire historique. Dès qu'on tient compte de la variance des rendements de marché, l'écart $+0{,}016$ n'est
  pas significatif : Memmel $p = 0{,}314$, Politis–Romano $p = 0{,}241$ (et face au contrôle `10/11+Cash` :
  Memmel $z = 1{,}09$, $p = 0{,}274$, PR $p = 0{,}215$, IC 95 % $[-0{,}010\,;\,+0{,}046]$). Prises individuellement,
  seules **1/30 seed** (Memmel) et **2/30** (Politis–Romano) atteignent $p < 0{,}05$ contre `1/N` sur le test.
- En validation (`1,212` vs `1,198`) comme en walk-forward 2019–2026 (`0,840` vs `0,825`, MDD `−24,6 %` vs `−25,7 %`),
  le simple contrôle **`1/11 Buy&Hold`** sans aucun apprentissage fait jeu égal voire légèrement mieux que `PPO BASE`.

---

## 2. Exp. 9 — Optimisation End-to-End Différentiable (BPTT) vs PPO

### Hypothèse testée et protocole (zéro *hindsight bias*)

Le diagnostic précédent laisse deux interprétations possibles : (A) PPO et sa « cage » (`tau = 2`, bande 20 %)
empêchent le réseau d'exploiter un signal présent dans les features journalières ; ou (B) les features journalières
ne contiennent pas assez de signal exploitable net de 10 bps, de sorte qu'un optimiseur plus direct sur-apprendra le
bruit.

Pour trancher proprement, `src/models/bptt.py` et `experiments/exp9_bptt.py` remplacent PPO par une
**rétropropagation directe à travers le temps (BPTT)** dans un cadre strictement comparable :
- **Même architecture et mêmes données** : MLP `[64, 64]` Tanh sur les mêmes 74 features de `dataset.py` + poids
  courants (`obs_dim = 85`), sortie sur le simplexe libre (`softmax(logits / 1,0)`, **sans `trade_band`**).
- **Même transition financière** : gap overnight `Close[t] → Open[t+1]` avec rémunération cash $(1 + r_{f,t})$,
  rééquilibrage à `Open[t+1]` avec frais `10 bps` sur le turnover des actifs risqués (norme $L_1$ lissée
  $\sum_i (\sqrt{\Delta w_i^2 + \varepsilon} - \sqrt{\varepsilon})$, $\varepsilon = 10^{-6}$ en entraînement ;
  $L_1$ exact dans `PortfolioTradingEnv` en évaluation), puis intraday `Open[t+1] → Close[t+1]`.
- **Entraînement** : AdamW (`weight_decay = 1e-4`), `CosineAnnealingLR` sur 60 époques (8 pas/époque, batch de
  16 fenêtres de 252 jours), gradient clipping à 1,0, early stopping (`patience = 16`, évalué toutes les 2 époques)
  strictement sur la validation 2019–2021 — et **sans aucun early stopping sur l'année évaluée** en walk-forward.

### Grille de sélection sur validation (6 configs × 5 seeds, 2019–2021)

Sélection effectuée exclusivement sur la validation (`experiments/results/exp9_bptt/grid_val.csv`) :

| Config (`loss`, `lr`, `turnover_pen`) | Sharpe val (5 seeds) | CAGR val | MDD val | Turnover /an | `best_epoch` moy. |
|---|---:|---:|---:|---:|---:|
| **`sharpe_lr1e-3_pen5e-3` (retenue)** | **1,247 ± 0,128** | **16,7 %** | **−20,5 %** | **14,0** | **12,8** |
| `log_lr1e-3_pen5e-3` | 1,215 ± 0,076 | 25,1 % | −28,4 % | 13,2 | 11,2 |
| `sharpe_lr1e-3_pen2e-3` | 1,160 ± 0,015 | 18,3 % | −23,8 % | 11,8 | 4,8 |
| `sharpe_lr3e-4_pen2e-3` | 1,157 ± 0,001 | 20,3 % | −26,9 % | 1,95 | 0,0 |
| `log_lr1e-3_pen2e-3` | 1,150 ± 0,005 | 20,4 % | −27,5 % | 2,50 | 0,0 |
| `sharpe_lr1e-3_pen0` | 1,146 ± 0,008 | 18,5 % | −24,8 % | 14,6 | 3,2 |

### Évaluation 30 seeds — Validation (2019–2021) et Test (2022–2026)

| Stratégie | Sharpe val | Turnover val /an | Sharpe test | CAGR test | MDD test | Turnover test /an |
|---|---:|---:|---:|---:|---:|---:|
| Momentum 12-1 top-3 | 1,061 | 6,36 | 0,567 | 13,1 % | −17,5 % | 6,46 |
| **PPO-MLP BASE (30 seeds)** | **1,196 ± 0,030** | **0,49** | **0,542 ± 0,027** | **10,3 %** | **−16,0 %** | **0,46** |
| `1/N` mensuel | 1,183 | 0,71 | 0,526 | 10,6 % | −17,8 % | 0,54 |
| Risk parity inverse-vol 60j | 1,227 | 1,34 | 0,445 | 9,1 % | −17,3 % | 1,08 |
| Buy&Hold SPY | 1,136 | 0,33 | 0,430 | 10,7 % | −24,8 % | 0,20 |
| **`BPTT-MLP [64,64]` (30 seeds, moy.)** | **1,205 ± 0,089** | **9,40 ± 9,82** | **0,351 ± 0,252** | **8,0 ± 3,1 %** | **−17,6 ± 2,0 %** | **10,64 ± 11,74** |
| *— dont Ensemble 30 seeds (rend. moy.)* | *1,227* | — | *0,367* | *8,0 %* | *−17,5 %* | — |
| *— dont Courbe médiane 30 seeds* | *1,155* | — | *0,519* | *10,1 %* | *−16,4 %* | — |

Tests statistiques (`experiments/results/exp9_bptt/stats_comparison.csv` + ensemble 30 seeds) :

| Split & comparaison | $\Delta\text{SR}$ (moy. seeds) | $p$ Welch / MW (seeds) | Ensemble Memmel ($z$, $p$) | Ensemble PR ($p$, IC 95 %) | DSR ($N=6$ / cumul $N=82$) |
|---|---:|---|---|---|---|
| Val : BPTT vs `1/N` | +0,022 | 0,190 / — | $+0{,}57$, $p = 0{,}569$ | $p = 0{,}547$ $[-0{,}079\,;\,+0{,}214]$ | 0,971 / 0,833 |
| Val : BPTT vs `PPO BASE` | +0,009 | 0,615 / 0,091 | $+0{,}37$, $p = 0{,}713$ | $p = 0{,}725$ $[-0{,}102\,;\,+0{,}236]$ | 0,971 / 0,833 |
| **Test : BPTT vs `1/N`** | **−0,176** | **0,0006** / — | **$-3{,}31$, $p = 0{,}001$** | **$p = 0{,}001$ $[-0{,}254\,;\,-0{,}067]$** | **0,723 / 0,309** |
| **Test : BPTT vs `PPO BASE`** | **−0,191** | **0,0003 / < 0,0001** | **$-3{,}44$, $p = 0{,}001$** | **$p < 0{,}001$ $[-0{,}274\,;\,-0{,}082]$** | **0,723 / 0,309** |

- **Anatomie du décrochage (régime bimodal des 30 seeds) :** l'examen direct de `metrics_val.csv` et
  `metrics_test.csv` révèle exactement ce qui se passe :
  - **19 seeds sur 30** déclenchent l'early stopping dès **`best_epoch = 0`** (initialisation orthogonale quasi-`1/11`,
    illustrée sur la seed 0 dans `weights_seed0_test.png`) : elles obtiennent `1,153 ± 0,003` en val et
    `0,520 ± 0,002` en test (turnover `1,99 /an`). C'est uniquement pour cette raison que la *courbe médiane*
    point-à-point reste à `0,519` (Memmel vs `1/N` sur la médiane : $z = -0{,}65$, $p = 0{,}513$).
  - Les **11 seeds sur 30** qui entraînent effectivement (`best_epoch` entre 14 et 34) sur-performent en validation
    (`1,295 ± 0,093`, turnover `22,0 /an`, jusqu'à `1,462` pour la seed 2), puis **s'effondrent en test à
    `0,059 ± 0,188`** (turnover **`25,6 /an`**, jusqu'à **`−0,413`** pour cette même seed 2).

### Walk-forward annuel chaîné (2019–2026, 240 runs, sans early stopping sur l'année testée)

En walk-forward, aucune sélection a posteriori n'est possible sur l'année évaluée : toutes les seeds entraînent sur
2011..$Y-1$ et sont testées sur l'année $Y$ (`experiments/results/exp9_bptt/walkforward/walkforward_vs_1n.csv`) :

| Année | BPTT (moy. ± std) | `1/N` | Écart | % seeds > `1/N` | $p$ (t-test) | Turnover BPTT /an |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 1,078 ± 0,462 | 2,406 | −1,327 | 0 % | < 0,001 | 26,3 |
| 2020 | 0,242 ± 0,449 | 0,637 | −0,395 | 23 % | < 0,001 | 23,4 |
| 2021 | 2,224 ± 0,449 | 2,159 | +0,065 | 57 % | 0,434 | 25,7 |
| 2022 | −0,826 ± 0,513 | −0,528 | −0,298 | 20 % | 0,004 | 34,7 |
| 2023 | 1,004 ± 0,498 | 1,110 | −0,107 | 40 % | 0,251 | 19,8 |
| 2024 | −0,791 ± 0,557 | 1,150 | −1,941 | 0 % | < 0,001 | 30,7 |
| 2025 | −0,454 ± 0,337 | 0,992 | −1,446 | 0 % | < 0,001 | 29,6 |
| 2026 (partiel) | −0,269 ± 0,406 | 0,639 | −0,908 | 3 % | < 0,001 | 24,8 |

- **Chaîné 2019–2026 (médiane 30 seeds, 1 982 jours intra-annuels)** : Sharpe **`+0,131`** (CAGR `+3,8 %`, MDD
  `−25,4 %`), contre `0,810` pour `1/N` (**Memmel $z = -2{,}87$, $p = 0{,}004$**, PR $p = 0{,}005$) et `0,825` pour
  `PPO BASE` (**Memmel $z = -2{,}92$, $p = 0{,}004$**, PR $p = 0{,}004$).
- **Verdict Exp. 9 :** dès qu'on retire la « cage » de `PPO BASE` et qu'on donne au même MLP `[64, 64]` un gradient
  analytique exact sur les rendements nets, le modèle mémorise le bruit journalier et perd en rotation (`20–35 /an`).
  **Le verrou du problème journalier est bien informationnel, pas algorithmique.**

---

## 3. Exp. 10 — Méta-Allocation RL mensuelle (5 stratégies) & Ensemble glissant Yang et al. (2020)

### Motivation et architecture du protocole

Deux objectifs motivent l'Exp. 10 (`src/envs/meta_env.py`, `src/eval/yang_ensemble.py`, `experiments/exp10_meta.py`) :
1. **Combler l'écart du cadrage** en implémentant et évaluant l'ensemble glissant de **Yang et al. (2020)** (sélection
   périodique selon le Sharpe réalisé glissant, testée en trois variantes : `63j argmax`, `63j softmax` et `126j argmax`).
2. **Mieux poser le problème RL** : au lieu d'allouer quotidiennement 11 actifs bruités sous bande morte rigide,
   l'agent **`Meta-PPO`** décide à **fréquence mensuelle (21 jours)** un vecteur sur le simplexe $\Delta^4$ combinant
   **5 stratégies de base strictement causales** (`Cash`, `1/N mensuel`, `Risk Parity 60j`, `Min-Var Ledoit-Wolf`,
   `Momentum 12-1 top-3`), soit une réduction de dimension $11 \to 5$ :
   - **Action libre** : logits centrés + `softmax(z / 0,2)` (capable de placer $>99{,}9\,\%$ sur n'importe quelle
     stratégie), **sans bande de non-trading de 20 %** ;
   - **Exécution exacte** : les méta-poids $\alpha_t$ sont traduits en poids cibles d'actifs
     $w_t = \sum_{k=1}^5 \alpha_{k,t} w_t^{(k)}$ et exécutés jour par jour sur les 10 ETFs + Cash avec **frais réels
     de 10 bps sur le turnover net** (puis drift libre entre rebalancements mensuels) ;
   - **Corrections RL propres** : 33 observations stationnaires et causales (VIX, $\Delta$VIX, variations 20j/60j de
     T10Y2Y et DGS3MO sans niveau brut, turbulence causale de Kritzman & Li 2010, rendements/volatilités 21j/63j des
     5 stratégies, $\alpha$ courant, drawdown), fin d'épisode avec **`terminated=False, truncated=True`** (pas de biais
     de bootstrapping), **`VecNormalize(norm_obs=False, norm_reward=True)`** strictement figé en évaluation, et
     `learning_rate` linéaire décroissant (`3e-4 → 0`, 50 000 pas, $\gamma = 0{,}95$, MLP `[64, 64]`).

### Comparaison globale — Validation (2019–2021), Test (2022–2026) et Walk-forward (2019–2026)

Données exactes de `experiments/results/exp10_meta/summary_{val,test}.csv` et `walkforward/walkforward_curves.csv`
(30 seeds pour `Meta-PPO` et `PPO BASE` ; Sharpe WF calculé sur les 1 982 jours intra-annuels) :

| Stratégie | Sharpe val | MDD val | Sharpe test | Calmar test | CAGR test | MDD test | Turn. test /an | Sharpe WF 19–26 | MDD WF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Meta-PPO (5 stratégies)` (moy. 30 seeds)** | **1,091 ± 0,106** | **−24,1 %** | **0,572 ± 0,068** | **0,776** | **11,7 %** | **−15,3 %** | **5,60** | **0,763** *(méd.)* | **−23,5 %** |
| *— dont Ensemble 30 seeds (rend. moy.)* | *1,134* | *−23,8 %* | ***0,591*** | *0,807* | *11,8 %* | *−14,6 %* | — | — | — |
| *— dont Courbe médiane 30 seeds* | *1,109* | *−23,4 %* | *0,585* | *0,807* | *11,8 %* | *−14,6 %* | — | *0,763* | *−23,5 %* |
| Momentum 12-1 top-3 | 1,061 | −23,4 % | 0,567 | 0,748 | 13,1 % | −17,5 % | 6,46 | 0,856 | −23,4 % |
| PPO-MLP BASE (30 seeds) | 1,196 ± 0,030 | −25,9 % | 0,542 ± 0,027 | 0,645 | 10,3 % | −16,0 % | 0,46 | 0,825 *(méd.)* | −25,7 % |
| `1/N` mensuel | 1,183 | −28,5 % | 0,526 | 0,598 | 10,6 % | −17,8 % | 0,54 | 0,810 | −28,5 % |
| **`1/5` stratégies (statique)** | **1,260** | **−18,8 %** | **0,484** | **0,708** | **8,7 %** | **−12,3 %** | **1,80** | **0,820** | **−18,8 %** |
| Risk parity inverse-vol 60j | 1,227 | −25,0 % | 0,445 | 0,525 | 9,1 % | −17,3 % | 1,08 | 0,771 | −25,0 % |
| Buy&Hold SPY | 1,136 | −33,7 % | 0,430 | 0,430 | 10,7 % | −24,8 % | 0,20 | 0,741 | −33,7 % |
| `Yang et al. (2020) 126j` | 0,838 | −22,4 % | 0,378 | 0,603 | 8,6 % | −14,3 % | 7,56 | 0,401 | −22,4 % |
| `Yang et al. (2020) 63j softmax` | 1,016 | −21,1 % | 0,314 | 0,641 | 7,1 % | −11,0 % | 4,42 | 0,622 | −21,1 % |
| Markowitz min-variance (LW) | 1,208 | −19,8 % | 0,180 | 0,287 | 5,6 % | −19,4 % | 1,85 | 0,512 | −19,8 % |
| `Yang et al. (2020) 63j` | 0,568 | −22,6 % | −0,032 | 0,198 | 3,0 % | −14,9 % | 9,53 | 0,334 | −22,6 % |

### Tests statistiques : aléa d'entraînement (seeds) vs aléa de marché

| Split & comparaison | $\Delta\text{SR}$ (moy. seeds) | $p$ Welch (seeds) | $\Delta\text{SR}$ (Ens. / Méd. WF) | Memmel ($z$, $p$) | Politis–Romano ($p$, IC 95 %) |
|---|---:|---:|---:|---|---|
| **Test** : `Meta-PPO` vs `1/5 statique` | +0,088 | < 0,0001 | +0,107 | $+0{,}83$, $p = 0{,}406$ | $p = 0{,}373$ $[-0{,}137\,;\,+0{,}338]$ |
| **Test** : `Meta-PPO` vs `Yang 63j` | +0,604 | < 0,0001 | +0,623 | $+1{,}93$, $p = 0{,}053$ | $p = 0{,}054$ $[-0{,}017\,;\,+1{,}253]$ |
| **Test** : `Meta-PPO` vs `Yang 63j softmax` | +0,258 | — | +0,276 | $+1{,}50$, $p = 0{,}135$ | $p = 0{,}128$ $[-0{,}086\,;\,+0{,}632]$ |
| **Test** : `Meta-PPO` vs `Yang 126j` | +0,194 | — | +0,213 | $+0{,}85$, $p = 0{,}393$ | $p = 0{,}379$ $[-0{,}239\,;\,+0{,}696]$ |
| **Test** : `Meta-PPO` vs `1/N` | +0,046 | 0,0010 | +0,064 | $+0{,}35$, $p = 0{,}724$ | $p = 0{,}712$ $[-0{,}281\,;\,+0{,}386]$ |
| **Test** : `Meta-PPO` vs `PPO BASE` | +0,030 | 0,0309 *(MW 0,016)* | +0,048 | $+0{,}27$, $p = 0{,}785$ | $p = 0{,}780$ $[-0{,}291\,;\,+0{,}361]$ |
| **Test** : `Meta-PPO` vs `Momentum` | +0,005 | 0,667 | +0,024 | $+0{,}13$, $p = 0{,}896$ | $p = 0{,}898$ $[-0{,}372\,;\,+0{,}424]$ |
| **Val** : `Meta-PPO` vs `1/5 statique` | −0,169 | < 0,0001 | −0,126 | $-0{,}99$, $p = 0{,}320$ | $p = 0{,}394$ $[-0{,}448\,;\,+0{,}107]$ |
| **Val** : `Meta-PPO` vs `Yang 63j` | +0,523 | < 0,0001 | +0,565 | $+1{,}71$, $p = 0{,}088$ | $p = 0{,}081$ $[-0{,}019\,;\,+1{,}286]$ |
| **WF** : `Meta-PPO` vs `1/N` | — | — | −0,047 | $-0{,}26$, $p = 0{,}795$ | $p = 0{,}782$ |
| **WF** : `Meta-PPO` vs `PPO BASE` | — | — | −0,062 | $-0{,}34$, $p = 0{,}731$ | $p = 0{,}711$ |
| **WF** : `Meta-PPO` vs `1/5 statique` | — | — | −0,057 | $-0{,}48$, $p = 0{,}628$ | $p = 0{,}609$ |
| **WF** : `Meta-PPO` vs `Yang 63j` | — | — | +0,429 | $+1{,}72$, $p = 0{,}086$ | $p = 0{,}082$ |
| **WF** : `Meta-PPO` vs `Yang 126j` | — | — | +0,362 | $+1{,}59$, $p = 0{,}112$ | $p = 0{,}088$ |

*(Note : `stats_comparison.csv` reporte également le test de Memmel sur la courbe médiane point-à-point, aux
conclusions identiques : en test, $p = 0{,}518$ vs `1/5`, $p = 0{,}772$ vs `1/N`, $p = 0{,}826$ vs `PPO BASE`,
$p = 0{,}063$ vs `Yang 63j` ; PSR moyen sur les 30 seeds de `0,894` en test et `0,965` en validation.)*

### Détail du walk-forward annuel (2019–2026, 30 seeds/an)

| Année | Meta-PPO (moy. ± std) | `1/5` statique | `Yang 63j` | `1/N` | Écart vs `1/N` | % seeds > `1/N` | $p$ (vs `1/N`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2019 | 2,225 ± 0,466 | 2,730 | 1,771 | 2,406 | −0,180 | 27 % | 0,043 |
| **2020 (COVID)** | **0,842 ± 0,086** | 0,766 | −0,433 | 0,637 | **+0,205** | **100 %** | < 0,001 |
| 2021 | 1,169 ± 0,236 | 1,703 | 1,742 | 2,159 | −0,990 | 0 % | < 0,001 |
| **2022 (baisse)** | **−0,316 ± 0,355** | −0,341 | 0,245 | −0,528 | **+0,212** | **70 %** | 0,003 |
| 2023 | 0,722 ± 0,237 | 0,719 | −0,582 | 1,110 | −0,388 | 3 % | < 0,001 |
| 2024 | 0,925 ± 0,327 | 1,008 | 0,008 | 1,150 | −0,225 | 27 % | 0,001 |
| **2025** | **1,153 ± 0,115** | 0,999 | 0,801 | 0,992 | **+0,161** | **93 %** | < 0,001 |
| 2026 (partiel) | 0,308 ± 0,214 | 0,641 | 0,063 | 0,639 | −0,330 | 10 % | < 0,001 |

### Analyse des poids appris (30 checkpoints VLab & `meta_weights_seed0_test.png`)

Contrairement à `PPO BASE` (quasi-figé à `1/11` sur 99,4 % des jours), `Meta-PPO` apprend une **véritable rotation
mensuelle de stratégies**, avec un écart-type temporel intra-seed $\sigma_{\text{temp}}$ compris entre 13 % et 38 %
(mesuré sur les 30 checkpoints VLab) :

| Stratégie de base | Poids moy. test (2022–2026) | $\sigma_{\text{temp}}$ test | Poids moy. val (2019–2021) | $\sigma_{\text{temp}}$ val |
|---|---:|---:|---:|---:|
| Momentum 12-1 top-3 | 43,59 ± 18,76 % | 37,8 % | 56,57 ± 26,69 % | 30,8 % |
| Min-Var Ledoit-Wolf | 19,57 ± 17,73 % | 22,0 % | 13,38 ± 15,44 % | 16,5 % |
| Risk Parity 60j | 19,35 ± 14,59 % | 23,3 % | 14,07 ± 13,59 % | 17,9 % |
| `1/N` mensuel | 14,90 ± 10,75 % | 20,7 % | 12,94 ± 12,63 % | 17,9 % |
| Cash | 2,60 ± 1,31 % | 13,1 % | 3,03 ± 0,31 % | 16,2 % |

Visuellement (`experiments/results/exp10_meta/meta_weights_seed0_test.png`), l'agent bascule activement entre
`Min-Var` et `Risk Parity` durant les marchés baissiers/volatils de 2022–2023, puis surpondère largement `Momentum`
durant la tendance haussière 2024–2026 avant de repasser en défensif fin 2026, tout en maintenant le Cash résiduel
(hors initialisation) très bas.

### Lecture critique équilibrée

- **Ce qui fonctionne :** reformuler le problème à l'échelle mensuelle sur 5 stratégies résout l'inactivité de `PPO BASE`
  (vraie rotation, turnover maîtrisé à `5,6 /an` contre `10,6–35 /an` pour BPTT), place `Meta-PPO` **#1 sur le test
  2022–2026** (Sharpe `0,572 ± 0,068`, Ensemble `0,591`, Calmar `0,776`, MDD `−15,3 %`, 80 % des seeds > `1/N`,
  87 % > `1/5`) et **surpasse nettement les trois variantes de Yang et al. (2020) sur tous les splits**. La règle
  rétrospective `Yang 63j argmax` souffre d'un retard structurel : elle bascule vers la stratégie gagnante *après* les
  retournements (Sharpe `−0,032` en test, `0,334` en WF, turnover `9,5 /an`).
- **Ce qui ne tient pas la preuve statistique :** malgré ce profil encourageant sur 2022–2026, **l'écart en test n'est
  pas significatif face à l'incertitude de marché** (Ensemble Memmel $p = 0{,}724$ vs `1/N`, $p = 0{,}406$ vs `1/5`,
  $p = 0{,}785$ vs `PPO BASE`, $p = 0{,}896$ vs `Momentum`), et **`Meta-PPO` est devancé par `1/5 statique`, `1/N` et
  `PPO BASE` en validation (`1,091` vs `1,260`/`1,183`/`1,196`) comme en walk-forward 2019–2026 (`0,763` vs
  `0,820`/`0,810`/`0,825`)** — où il ne gagne que 3 années sur 8 face à `1/N` (2020, 2022, 2025) et souffre notamment
  en 2021 (`1,169` vs `2,159`) par sur-exposition au Momentum qui sous-performe cette année-là.
- **Enseignement méthodologique :** même dans un problème RL mieux posé (mensuel, faible dimension, sans cage, zéro
  biais de bootstrapping), battre durablement un mix statique diversifié (`1/5` ou `1/N`) hors-échantillon reste très
  difficile. Surtout, ce résultat illustre pourquoi il est indispensable de confronter un succès sur le split test au
  walk-forward complet et aux tests de Memmel / Politis–Romano.

---

## 4. Synthèse globale de la Phase 5

| Volet | Question exploratoire | Résultat vérifié | Verdict |
|---|---|---|---|
| **Diagnostics BASE** | D'où vient le Sharpe `0,542` de `PPO-MLP BASE` et résiste-t-il à l'aléa de marché ? | $R^2 = 0{,}9987$, $\beta = 0{,}907$, TE `0,42 %/an` vs `10/11+Cash`, 99,39 % de jours inactifs ; Memmel $p = 0{,}314$ (test) et $p = 0{,}452$ (WF) ; `1/11 Buy&Hold` `0,840` > `0,825` en WF. | L'agent est un quasi-`10/11+Cash` figé ; son avance sur `1/N` est reproductible inter-seeds mais indistinguable du bruit de marché. |
| **Exp. 9 (BPTT)** | Retirer PPO et la cage (`tau=2`, bande 20 %) libère-t-il un signal journalier ? | Val `1,205` (19/30 seeds figées à `epoch 0`, 11/30 à `1,295`), puis effondrement en test (`0,351`, $p = 0{,}001$) et en WF (`+0,131`, $p = 0{,}004$). | **Tranché :** le verrou est l'information journalière (signal/bruit), pas l'algorithme PPO. |
| **Exp. 10 (Meta-PPO & Yang)** | Un RL mensuel sur 5 stratégies bat-il `Yang et al.` et un mix statique ? | #1 en test (`0,572`, Ens. `0,591`, Calmar `0,776`) et bat largement `Yang et al.` partout ; mais Memmel $p = 0{,}41–0{,}72$ en test, et derrière `1/5` / `1/N` en val (`1,091`) et WF (`0,763`). | Vraie politique active bien supérieure à l'ensemble glissant de Yang, mais pas de surperformance statistiquement démontrée face au mix statique. |

### Reproduction

Tests unitaires (incluant la parité numérique BPTT vs `PortfolioTradingEnv`, la causalité des 5 stratégies et de la
turbulence, `truncated=True`, et les tests Memmel / Politis–Romano — **51 passed** sur VLab) :

```bash
pytest -q tests
```

Commandes exactes de reproduction des trois volets (serveur 18 CPU) :

```bash
# 1. Diagnostics post-hoc (zéro entraînement ; passer --ckpt-dir si les checkpoints final_30seeds sont présents)
python -m experiments.exp_diagnostics --ckpt-dir experiments/checkpoints/final_30seeds

# 2. Exp. 9 — BPTT différentiable (grille val 6x5 seeds + final 30 seeds + walk-forward 240 runs)
python -m experiments.exp9_bptt --seeds 30 --n-jobs 18 --device cpu
python -m experiments.exp9_bptt --report-only

# 3. Exp. 10 — Meta-PPO mensuel (5 stratégies) + Yang et al. (2020) (final 30 seeds + walk-forward 240 runs)
python -m experiments.exp10_meta --seeds 30 --n-jobs 18
python -m experiments.exp10_meta --report-only
```

### Figures et résultats bruts

- **Diagnostics :**
  - Rapport synthétique : [experiments/results/diagnostics/report.md](../experiments/results/diagnostics/report.md)
  - Décomposition complète (JSON) : [experiments/results/diagnostics/causal_decomposition.json](../experiments/results/diagnostics/causal_decomposition.json)
  - Tableaux CSV : [summary_test.csv](../experiments/results/diagnostics/summary_test.csv), [summary_walkforward.csv](../experiments/results/diagnostics/summary_walkforward.csv)
- **Exp. 9 (BPTT) :**
  - Courbes & drawdowns : [equity_drawdown_val.png](../experiments/results/exp9_bptt/equity_drawdown_val.png), [equity_drawdown_test.png](../experiments/results/exp9_bptt/equity_drawdown_test.png), [walkforward_equity.png](../experiments/results/exp9_bptt/walkforward/walkforward_equity.png)
  - Distribution Sharpe & poids : [sharpe_comparison_test.png](../experiments/results/exp9_bptt/sharpe_comparison_test.png), [weights_seed0_test.png](../experiments/results/exp9_bptt/weights_seed0_test.png)
  - Données brutes : [grid_val.csv](../experiments/results/exp9_bptt/grid_val.csv), [summary_val.csv](../experiments/results/exp9_bptt/summary_val.csv), [summary_test.csv](../experiments/results/exp9_bptt/summary_test.csv), [stats_comparison.csv](../experiments/results/exp9_bptt/stats_comparison.csv), [walkforward_vs_1n.csv](../experiments/results/exp9_bptt/walkforward/walkforward_vs_1n.csv)
- **Exp. 10 (Meta-PPO & Yang et al.) :**
  - Courbes & drawdowns : [equity_drawdown_val.png](../experiments/results/exp10_meta/equity_drawdown_val.png), [equity_drawdown_test.png](../experiments/results/exp10_meta/equity_drawdown_test.png), [walkforward_equity.png](../experiments/results/exp10_meta/walkforward/walkforward_equity.png)
  - Distribution Sharpe & méta-poids : [sharpe_comparison_test.png](../experiments/results/exp10_meta/sharpe_comparison_test.png), [meta_weights_seed0_test.png](../experiments/results/exp10_meta/meta_weights_seed0_test.png)
  - Données brutes : [summary_val.csv](../experiments/results/exp10_meta/summary_val.csv), [summary_test.csv](../experiments/results/exp10_meta/summary_test.csv), [stats_comparison.csv](../experiments/results/exp10_meta/stats_comparison.csv), [walkforward_vs_1n.csv](../experiments/results/exp10_meta/walkforward/walkforward_vs_1n.csv)
