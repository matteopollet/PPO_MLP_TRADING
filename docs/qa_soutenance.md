# Fiche soutenance — questions pièges et minutage

Réponses courtes et chiffrées. Les sources sont entre parenthèses ; le détail est dans
`docs/resultats_phase2.md` à `docs/resultats_phase6.md`.

## 1. Minutage (hypothèse : 20 min de présentation + 10 min de questions)

Le cadrage ne fixe pas de durée ; à ajuster si le format annoncé est différent (règle : ~1 min par slide principale).

| # | Slides | Bloc | Durée | Cumul |
|---|---|---|---|---|
| 1–2 | `cover`, `question` | Le problème | 1 min 30 | 1:30 |
| 3–5 | `donnees`, `pipeline`, `env` | Données et simulateur (Open[t+1], 10 bps, drift) | 3 min | 4:30 |
| 6–9 | `protocole`, `choc`, `turnover`, `ablations` | Protocole, choc des frais, τ et bande, ablations | 4 min | 8:30 |
| 10–15 | `test`, `courbe`, `appris`, `robustesse`, `hpo`, `dsr` | Test final, robustesse, HPO, DSR | 5 min | 13:30 |
| 16 | `news` | News FinBERT | 1 min 15 | 14:45 |
| 17–18 | `phase5`, `phase6` | Exploratoire : BPTT, Meta-PPO, contrôle positif | 3 min | 17:45 |
| 19–20 | `limites`, `conclusion` | Limites et message final | 2 min 15 | 20:00 |
| 21–22 | `backup_stats`, `backup_rl_diag` | Backup, seulement si on vous le demande | — | — |

Si le temps manque : condenser `courbe` et `appris` (30 s chacune) et `hpo` (30 s). Ne jamais couper `phase6` :
c'est la réponse à la question la plus probable.

## 2. Questions pièges et réponses

### « Votre agent fait juste du 1/N. Qu'a-t-il appris ? »
Un portefeuille constant : **~91 % en 1/N + 9,1 % de cash** (± 0,1 %), **0,8 %** d'écart actif, aucun ordre sur
**99,39 %** des jours de test. En régression contre le 1/N : R² = 0,9987, β = 0,907 ≈ 10/11. La poche cash ne dépend
ni du VIX, ni de la vol, ni du momentum (R² = 0,02). C'est la politique optimale *quand il n'y a pas de signal* :
elle évite les frais qui avaient détruit la version initiale (Sharpe 0,34, 166 rotations/an). (Phase 5 §1, Phase 6 §2)

### « La cage τ = 2 / bande 20 % empêche l'agent d'apprendre. Votre résultat nul est un artefact. »
**Exact pour BASE, et on l'a mesuré** (Exp. 11) : avec un signal synthétique d'IC 0,5, qu'une règle triviale
transforme en Sharpe **1,65** en test, BASE reste à **0,54**. Mais trois expériences *sans* cage montrent que
l'absence de résultat vient de l'information :
1. **BPTT** (gradient exact, sans cage, mêmes features) : 0,35 en test, Memmel p = 0,001 contre le 1/N (Exp. 9).
2. **PPO desserré** (τ = 1, bande 5–10 %) : news ou pas, il trade 30–40 % de plus et perd (Exp. 6c, Exp. 11).
3. **L'IC minimal exploitable net de 10 bps est ≈ 0,09** (règle oracle). Or nos meilleurs prédicteurs de
   rendement ont un IC ≈ 0 (LightGBM, FinBERT à l'ouverture suivante).

### « PPO est-il capable d'exploiter un signal quand il existe ? »
Desserré, **oui, mais avec une faible efficacité** : gain significatif dès IC = 0,20 (Memmel-Holm < 1 %), mais
seulement **12 %** du gain oracle à IC 0,5 (+0,16 contre +1,36 de Sharpe), et ses 39 rotations/an l'empêchent de
battre le 1/N. Avec 84 features dont 74 de bruit et 200k pas, PPO apprend lentement. (Phase 6 §1)

### « Votre agent bat le 1/N en test (0,542 contre 0,526). C'est significatif ? »
**Non.** C'est reproductible d'une seed à l'autre (70 % des seeds au-dessus, p = 0,004), mais pas face à l'aléa de
marché : Memmel p = 0,314, Politis–Romano p = 0,241 et DSR = 0,33 (0,42 corrigé des 76 essais). En walk-forward
2019–2026, un 1/11 Buy&Hold sans aucun ordre fait 0,840 contre 0,825. (Phase 4, Phase 5)

### « Pourquoi ne pas avoir pris le meilleur résultat de l'HPO ? »
Parce que BASE est déjà sur le plateau : 5e sur 61 configs. La gagnante, réévaluée sur 30 seeds, fait jeu égal
(p = 0,33 en val, 0,76 en test). Seul le taux d'apprentissage compte (ρ = −0,60), et toujours via le turnover.
(Phase 4)

### « Un simple timing sur le VIX ferait mieux. »
Non. « 1/N + 50 % de cash si VIX > 25 », calibrée sur 2011–2021 : **0,40** en test (BASE 0,54) et **0,72** en
walk-forward recalibré chaque année (BASE 0,82) ; Memmel p ≥ 0,11. Elle perd surtout en 2022. (Phase 6 §2)

### « Meta-PPO est #1 en test (0,57). Pourquoi ne pas le présenter comme le résultat ? »
Parce qu'il a été conçu **après** avoir vu le test (exploratoire), qu'il n'est pas significatif (Memmel p = 0,72
contre le 1/N) et qu'il est derrière le 1/5 statique et le 1/N en val (1,09) et en walk-forward (0,76). Il fait un
vrai timing (R² 0,24–0,41 en test), mais instable (0,06–0,17 en val). (Phase 5 §3, Phase 6 §2)

### « Y a-t-il une fuite de données ? »
Non, et c'est testé : décision à la clôture de *t*, exécution à `Open[t+1]` ; FRED décalé d'un jour ; z-scores
glissants sur 252 jours ; news sans heure utilisées le jour de bourse suivant ; baselines exécutées dans le même
simulateur. Les tests unitaires de causalité tournent en CI (`pytest`). Le test 2022–2026 n'a été touché qu'une fois
pour le protocole confirmatoire. Seule exception, voulue : la feature synthétique de l'Exp. 11 *est* une fuite
contrôlée (c'est un contrôle positif), isolée dans son propre script.

### « Et les news ? »
FinBERT capte bien la réaction du jour même (IC 0,08–0,11, t = 5 à 8), mais rien de tradable : IC ≈ 0 dès
l'ouverture suivante. Sur 30 seeds, news, placebo et fusion gated sont indiscernables (± 0,003, p > 0,6). (Phase 3)

### « Pourquoi 10 bps de frais ? Et sans frais ? »
10 bps est réaliste pour des ETFs liquides avec slippage. L'agent est insensible aux frais entre 0 et 25 bps
(Exp. 6a), puisqu'il ne trade presque pas. Ce sont les agents *actifs* (LOOSE, BPTT) que les frais tuent.

### « 30 seeds, c'est assez ? »
Oui pour l'aléa d'entraînement : l'IC 95 % de l'écart de Sharpe passe de ±0,04 (5 seeds) à ±0,01. Les
conclusions de la Phase 2 (5 seeds) ont été refaites à 30 seeds avec correction de Holm (Exp. 7). Mais 30 seeds ne
réduisent pas l'aléa de *marché* : il n'y a qu'un seul historique, d'où Memmel, Politis–Romano et le DSR.

### « Qu'est-ce que vous feriez avec plus de temps ? »
Chercher un signal d'IC ≳ 0,1 avant d'optimiser l'agent : news horodatées à la minute, données fondamentales ou
intraday. L'Exp. 11 donne le cahier des charges : sous IC ≈ 0,09, aucun agent ne peut battre le 1/N après frais.

## 3. Trois chiffres à retenir

- **99,39 %** des jours sans ordre : l'agent a appris à ne pas trader.
- **p = 0,314** (Memmel) : l'avance sur le 1/N n'est pas significative.
- **IC ≈ 0,09** : seuil minimal pour exploiter un signal net de frais ; nos prédicteurs sont à ≈ 0.
