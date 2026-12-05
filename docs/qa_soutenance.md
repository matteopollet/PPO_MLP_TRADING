# Fiche soutenance — questions pièges et minutage

Réponses courtes et chiffrées. Les sources sont entre parenthèses ; le détail est dans
`docs/resultats_phase2.md` à `docs/resultats_phase7b.md`.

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

### « `large50` a un biais du survivant. Vos chiffres sur 50 actions ne valent rien. »
Le biais est réel, assumé et documenté (`src/data/dataset.py`) : on garde les 50 plus grosses capitalisations de fin
2009 *encore cotées*, ce qui gonfle le 1/N actions (0,647 en test). Mais il touche de la même façon la stratégie et sa
référence, et dans l'Exp. 12 le signal est **synthétique** : le seuil d'IC mesuré dépend des coûts et de la largeur,
pas de la prime des titres. Pour les facteurs réels (Exp. 13), l'effet n'a pas de signe garanti ; on n'en tire qu'une
conclusion négative (tous ≤ 0,025 d'IC), que le biais ne peut pas renverser en résultat positif solide. Pour un
univers propre, il faudrait les compositions historiques de l'indice (payantes). (Phase 7A §5, Phase 7B §2)

### « Pourquoi le seuil vient-il d'une règle oracle et pas de PPO ? »
Parce qu'on veut séparer deux questions. « Le signal est-il exploitable net de frais ? » : la règle `w ∝ exp(κ·s)`
connaît l'IC, son κ est choisi sur la val, elle ne peut pas mal apprendre ; c'est une **borne haute** de ce que le
signal permet. « L'agent sait-il l'exploiter ? » : c'est PPO, mesuré ensuite contre cette borne. Définir le seuil
avec PPO mélangerait la rareté de l'information et l'inefficacité de l'apprentissage. (Phase 6 §1, Phase 7A §1)

### « La loi fondamentale dit qu'un horizon plus long réduit le nombre de paris. Pourquoi votre seuil baisse ? »
IR ≈ IC·√BR avec BR = N·252/H : passer de 5 à 21 jours divise BR par 4,2, donc la loi « nue » prédit un seuil
**multiplié par 2**. On mesure l'inverse : ×0,23 à ×0,46 (ETF, 10 bps : 0,069 → 0,030 en test). La loi nue ignore les
frais : à H = 21 le turnover est divisé par ~4 (26 → 6,4 par an à κ fixe), donc le coût aussi. Seuil ≈ coût / pente
∝ (1/H) / √(N/H) = 1/√(N·H) : bonne direction et bon ordre de grandeur. Le pouvoir prédictif suit bien √BR (pente
IR/IC 0,46 mesurée pour 0,49 prédite) ; c'est le coût qui l'emporte. La largeur, elle, suit la loi : seuil ×0,4–0,6
pour 1/√5 = 0,45 prédit. (Phase 7A §3)

### « Sur 50 actions, PPO a un signal d'IC 0,20, quatre à huit fois le seuil. Pourquoi ne l'exploite-t-il pas ? »
C'est le résultat, et on ne le maquille pas : Δ Sharpe vs IC = 0 ≤ 0,006 en test pour BASE comme pour LOOSE, aux deux
horizons, aucun significatif, alors que l'oracle gagne +2,0 de Sharpe vs 1/N au même IC. BASE est sourd (cage
τ = 2 / bande 20 %, déjà montré en Exp. 11). LOOSE tourne 32 fois par an quel que soit le signal. Hypothèses, **non
testées** : observation de 455 dimensions et action de 51 avec le même budget de 200k pas ; chaque colonne de signal
ne concerne qu'un poids sur 50 ; récompense de portefeuille bruitée par les 49 autres titres. Sur 10 ETFs, le même
LOOSE tirait encore +0,031 d'un IC 0,20. Conclusion : en plus de la rareté de l'information, il y a une inefficacité
d'apprentissage qui grandit avec l'univers. (Phase 7A §4)

### « Vous comparez des IC de Pearson et de Spearman. C'est la même chose ? »
Non. L'Exp. 11/12 contrôle un IC de **Pearson dans le temps**, actif par actif. Les facteurs (Exp. 13) se mesurent en
**Spearman en coupe** (entre actifs, chaque jour). On a mesuré la conversion sur le signal synthétique, 10 ETFs, test :
IC TS 0,10 → 0,055 en coupe, 0,20 → 0,12, 0,30 → 0,18 (`exp11_synthetic_ic/signal_ic_realized.csv`). Le seuil oracle
0,09 correspond donc à ≈ 0,05 en coupe. C'est un repère approximatif : un signal de coupe n'apporte pas de timing de
marché. (Phase 7B, encadré)

### « Le paper trading n'a fait qu'un seul ordre en un an. À quoi sert-il ? »
C'est le comportement attendu de la politique retenue : un quasi-1/N avec ~9 % de cash et une bande de non-trading de
20 %. Le seul ordre est l'investissement initial du cash ; ensuite la dérive des prix ne sort jamais de la bande.
Backfill 2026 (232 séances) : +8,9 % contre +10,3 % pour le 1/N mensuel. Le démonstrateur prouve que la politique
**figée** tourne de bout en bout sur des données fraîches (téléchargement, contrôles de données, même code
d'exécution que la recherche, registre idempotent, alertes), pas qu'elle gagne. (`docs/paper_trading.md`)

### « Comment je vérifie un de vos chiffres ? »
Trois niveaux. (1) Chaque dossier `experiments/results/<exp>/` a un `manifest.json` (commit git, configs, seeds, hash
SHA-256 des snapshots, versions) et chaque run un manifeste à côté de son checkpoint. (2) `make reports` reconstruit
tous les tableaux et figures des Exp. 6c à 13 depuis les CSV versionnés, sans réentraîner. (3) `make final` réentraîne
l'évaluation finale (5 seeds, ~35 s) : résultats identiques au bit près sur la même machine. L'environnement est figé
par `requirements.lock` (installé par la CI, `make install` et le `Dockerfile`), et `make smoke` vérifie qu'un mini
PPO redonne le même Sharpe à 0,1 % près. Les runs 30 seeds se relancent sur le serveur avec les scripts
`experiments/run_exp1{2,3}_server.sh`.

### « Pas de fichiers de config YAML, pas de typage statique. Pourquoi ? »
Les configs sont des dictionnaires Python (`experiments/best_config.py`, variantes par expérience) : versionnés avec le
code, et la config **résolue** de chaque run est écrite dans son manifeste JSON. Un YAML ajouterait une couche sans
rien tracer de plus. Pas de mypy : c'est un choix de temps sur du code numérique (NumPy / pandas, peu typé) ; la
correction est gardée par 79 tests en CI (causalité, absence de look-ahead, comptabilité, non-régression PPO) et par
ruff. C'est une limite assumée, pas un oubli.

### « Qu'est-ce que vous feriez avec plus de temps ? »
Deux chantiers. (1) Chercher un signal au-dessus du seuil : news horodatées à la minute, fondamentaux, intraday,
sur un univers large et à horizon mensuel, où le seuil oracle tombe à IC ≈ 0,02–0,04 (Exp. 12). Les facteurs de prix
classiques sont au niveau du seuil ou en dessous (Exp. 13). (2) Un agent plus efficace en échantillons : même à
IC 0,20 sur 50 actions, PPO n'en tire rien (architecture partagée entre actifs, plus de pas, récompense relative au
1/N : à tester).

## 3. Trois chiffres à retenir

- **99,39 %** des jours sans ordre : l'agent a appris à ne pas trader.
- **p = 0,314** (Memmel) : l'avance sur le 1/N n'est pas significative.
- **IC ≈ 0,09** : seuil minimal pour exploiter un signal net de frais ; nos prédicteurs sont à ≈ 0.
  Sur 50 actions à horizon mensuel, ce seuil tombe à ≈ 0,02–0,04, mais PPO n'exploite même pas un IC de 0,20.
