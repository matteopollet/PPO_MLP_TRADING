# Journal du projet

Chronologie des étapes, des décisions prises et de leurs raisons. Les chiffres détaillés sont dans
[resultats_phase2.md](resultats_phase2.md), [resultats_phase3.md](resultats_phase3.md),
[resultats_phase4.md](resultats_phase4.md), [resultats_phase5.md](resultats_phase5.md), [resultats_phase6.md](resultats_phase6.md),
[resultats_phase7a.md](resultats_phase7a.md) et [resultats_phase7b.md](resultats_phase7b.md) ; les commits cités se retrouvent avec `git show <hash>`.

---

## Étape 0 — Cadrage (2 déc. 2026, matin)

**Commits :** `5a8509a`, `b272d4a`, `a431e6d`

- Le sujet, l'univers d'actifs, les sources de données et le plan d'expériences sont posés dans
  [cadrage_projet_trading_rl.md](cadrage_projet_trading_rl.md), à partir d'un rapport de recherche
  ([rapport_deep_research_trading_rl.md](rapport_deep_research_trading_rl.md)).
- La notation porte surtout sur la présentation finale et sur un notebook qui s'exécute de bout en bout.

## Étape 1 — Socle : données, environnement, évaluation (PR #1)

**Commits :** `824cc8d` → `c01938f`, fusion `7dc4ff6`

Le code a été écrit en parallèle (données / environnement / évaluation) sur un contrat d'interface fixé à l'avance.

| Décision | Pourquoi |
|---|---|
| Yahoo Finance + FRED en CSV, sans clé API | Aucune clé disponible ; Stooq est devenu peu fiable. |
| Snapshot `data/snapshot/market.csv.gz` versionné | Le notebook doit tourner hors-ligne le jour du rendu, et les prix ajustés Yahoo peuvent changer d'un téléchargement à l'autre. |
| Features en z-score glissant sur 252 jours, FRED décalé d'un jour | Pas de fuite temporelle ; coût : les données utiles commencent le 29/03/2011 au lieu de 2010. |
| **Phase 1 (`Gym-Trading-Env`, mono-actif) sautée** | Elle servait à sécuriser le démarrage, mais l'environnement multi-actifs a été prêt et testé tout de suite. |
| Exécution à `Open[t+1]`, calcul de la valeur en float64 | Réalisme (on décide à la clôture, on exécute le lendemain) et valeur exacte sur des milliers de pas. |
| Baselines exécutées **dans le même environnement** que l'agent | Mêmes frais et même timing pour tout le monde, donc une comparaison honnête. |
| `step_weights(None)` = aucun ordre | Sans cela, les baselines « hold » payaient des frais tous les jours à cause de la dérive des poids pendant la nuit. |

**Premier résultat** (PPO, 5 seeds, validation 2019–2021) : **Sharpe 0,34**, contre 1,18 pour le 1/N.
L'agent change de portefeuille **~166 fois par an** et les frais effacent tout. C'est le blocage n°1.

## Étape 2 — Infrastructure de la phase 2

**Commit :** `a567117`

- Ajouts à l'environnement : récompenses (`log_dd`, `excess_1n`, `diffsr`), pénalité de turnover, bande de
  non-rebalancement, fenêtre d'observation (pour les CNN, EIIE et LSTM).
- `train_agent` générique (PPO, A2C, SAC, RecurrentPPO) et runner parallèle (1 process par seed, 12 cœurs).
- **Observation :** un PPO presque pas entraîné (4k pas) reste proche du 1/N avec un Sharpe de 0,95, et plus on
  l'entraîne, plus il se dégrade. C'est un premier indice que le problème vient du bruit et des frais.

## Étape 3 — Exp. 2 : récompenses et contrôle du turnover

**Commits :** `a03318a`, `f306e0b`

- **Tour 1 (9 configs).** Changer seulement la récompense ne change rien (Sharpe entre 0,04 et 0,38). Le vrai
  levier est **τ**, la température du softmax : avec τ=0,2, la moindre variation de l'action fait sauter les
  poids. La combinaison τ=1 + bande + pénalité + faible bruit d'exploration atteint 1,03.
- **Tour 2 (7 configs).** On explore autour de τ et de la bande, puis on compare à nouveau les récompenses, cette
  fois à turnover contrôlé : les quatre sont identiques (1,04).
- **Décision : τ=2, bande 20 %, pénalité 0,005, `log_std_init=-1`, récompense log.** Sharpe 1,17 et turnover
  de 0,5 par an. On n'a pas pris τ=5 (1,19, dans le bruit) parce que les poids ne pourraient presque plus
  s'écarter du 1/N. Cette décision est figée dans `experiments/best_config.py`, que toutes les expériences
  suivantes importent.
- **16 configs essayées sur la validation** : ce nombre est utilisé pour corriger le Sharpe (Deflated Sharpe
  Ratio) à l'évaluation finale.

## Étape 4 — Code des Exp. 3 à 6 en parallèle

**Commits :** `383ddf8`, `84363ee`, `5396a56`, `ffeede8`

Trois sous-agents ont travaillé en parallèle sur des fichiers séparés pendant que l'Exp. 2 tournait.

- **Réseaux** CNN causal dilaté et EIIE (poids partagés entre actifs), avec des tests de causalité et
  d'équivariance.
- **Baselines manquantes** : Markowitz min-variance (Ledoit-Wolf) et politique aléatoire (moyenne sur 20 seeds).
  **Bug corrigé :** les frais n'étaient jamais transmis aux baselines.
- **Exp. 6** : sensibilité aux frais et walk-forward annuel.
- **LightGBM hors échantillon** (fenêtre expansive, réentraînement tous les 63 jours). **Incident :** Python
  plantait parce que PyTorch et LightGBM embarquent chacun leur propre OpenMP (`libomp`), qui entrent en conflit
  sur macOS. **Correctif :** les prévisions sont calculées dans un process séparé qui n'importe jamais PyTorch,
  puis mises en cache.

## Étape 5 — Calculs, évaluation finale, synthèse (PR #2)

**Commits :** `9436038` → `224bc94`, fusion `b2f53ec`

Toutes les expériences ont été lancées à la chaîne (~30 min en tout) : Exp. 3, 4, 5, l'évaluation finale, puis
l'Exp. 6.

- **Exp. 3 à 5 :** ni l'algorithme, ni l'architecture, ni LightGBM ne sortent du bruit des seeds. LightGBM prédit
  la volatilité (IC 0,57) mais pas les rendements (IC ≈ 0).
- **Test 2022–2026, touché une seule fois :** Sharpe 0,56 pour PPO contre 0,53 pour le 1/N, drawdown −16 % contre
  −18 %. Le DSR vaut 0,34 : **pas significatif**.
- **Exp. 6 :** l'agent est insensible aux frais et bat le 1/N 5 années sur 8 en walk-forward, toujours de peu.
- Ménage : l'ancien script de l'Exp. 1 a été supprimé (`c2ec909`), car la config « log » de l'Exp. 2 reproduit
  exactement ses chiffres.

## Étape 6 — Phase 3 : news FNSPID + FinBERT sur le serveur GPU (4 déc. 2026)

**Commits :** `71edca0` → `ced6bce` (branche `feat/phase3-news`)

L'école nous a donné accès à un serveur de calcul (VLab, IMT Mines Alès). On s'en est servi pour la seule piste du
cadrage qui demandait vraiment un GPU : l'extension news (Exp. 6c).

| Décision / incident | Pourquoi |
|---|---|
| Univers changé : MRK, QCOM, KO, MU, MS, BIIB, PEP, ORCL, WFC, FDX au lieu d'AAPL, MSFT… | FNSPID n'a presque rien pour les actions du cadrage avant 2022, et les ETFs ont des trous. Règle de choix indépendante des rendements : le plus grand nombre minimal de news par an sur 2013–2023. |
| Les deux fichiers FNSPID (29 Go) au lieu d'un seul | `All_external.csv` seul s'arrête mi-2020 et ne contient aucune news MSFT/META. |
| News sans heure → utilisées le jour de bourse **suivant** | 99,8 % des horodatages sont à 00:00 UTC : impossible de savoir si la news est sortie avant la clôture. |
| Sentiment `S/(N+1)` plutôt que la moyenne décroissante `S/N` | Avec `S/N`, une news isolée garde son score indéfiniment ; le +1 le ramène vers 0. |
| Snapshot `news_daily.csv.gz` versionné (8 Ko) | Le GPU ne sert qu'une fois ; ensuite l'Exp. 6c tourne hors-ligne, comme le reste. |
| Placebo « news périmées d'un an » | Distingue « l'information aide » de « des colonnes en plus changent l'entraînement ». |
| t-stat de l'IC sur des jours non chevauchants | Lors d'un test à blanc, des news aléatoires donnaient t = 4 à 20 jours. |
| **Bug corrigé** : comptes journaliers tous à 0 | Séries indexées par numéro de jour, réalignées sur des dates (NaN). Détecté en vérifiant les totaux par an. |

**Pièges du serveur** (notés pour la suite) :
- Le conteneur affiche 96 cœurs mais a un **quota de 18 CPU** (`cpu.max`). Un premier lancement avec 90 workers
  passait 15 % du temps en changements de contexte ; on l'a relancé avec 18.
- torch ne voyait pas le GPU (erreur 803) : l'image place un `libcuda` CUDA 13.2 devant le driver hôte 550.
  Correctif : `LD_LIBRARY_PATH=/lib/x86_64-linux-gnu` et torch `cu126`.

**Résultats ([resultats_phase3.md](resultats_phase3.md)) :**
- FinBERT capte bien la réaction du marché le jour de la news (IC 0,08–0,11, t = 5 à 8), mais rien de tradable
  ensuite (IC ≈ 0 dès l'ouverture suivante).
- Sur 30 seeds, les news, le placebo et la fusion gated sont indiscernables du marché seul (±0,003 de Sharpe, p > 0,6).
- Contrôle « agent moins bridé » (τ = 1, bande 10 %) : les news le font trader 32 à 42 % de plus et coûtent
  0,02 à 0,03 de Sharpe. Le résultat nul ne vient donc pas des contraintes d'action.

## Étape 7 — Phase 4 : 30 seeds et recherche d'hyperparamètres (4-5 déc. 2026) (PR #7)

**Commits :** `f03778d` → `345f76e`, fusion `a693efc`

Les conclusions de la Phase 2 reposaient sur 5 seeds et des écarts « à environ un écart-type ». On les a refaites
sur le serveur de l'école, avec assez de seeds pour trancher et en optimisant les hyperparamètres.

| Décision / incident | Pourquoi |
|---|---|
| 30 seeds et correction de Holm pour les 8 ablations (Exp. 7) | Avec 5 seeds l'IC de l'écart faisait ±0,04 de Sharpe, plus que les écarts mesurés. Holm évite de déclarer un gagnant par hasard parmi 8 comparaisons. |
| Recherche aléatoire de 60 configs plutôt qu'une grille (Exp. 8) | 12 hyperparamètres ; à budget égal, l'aléatoire explore mieux les rares dimensions qui comptent (Bergstra & Bengio 2012). |
| Objectif = walk-forward 2019-2021, jamais le test | Le test reste vierge ; seule la config gagnante y est évaluée, puis le DSR est corrigé des 16 + 60 essais. |
| Gagnante réévaluée avec 30 seeds contre BASE | Avec 2 seeds par année, le haut du classement est dans le bruit (malédiction du gagnant). |
| Tunnel SSH lancé dans une nouvelle session (`os.setsid`) | Le portail VLab demande le mot de passe à chaque connexion ; un tunnel détaché tient toute la durée des calculs. `setsid` n'existe pas sur macOS. |

**Résultats ([resultats_phase4.md](resultats_phase4.md)) :**
- Exp. 7 : aucune alternative ne bat BASE ; LSTM, MLP 20 j et CNN causal font significativement moins bien. Le MLP
  20 j « meilleur » de la Phase 2 était du bruit.
- Test 30 seeds : 0,542 ± 0,027 contre 0,526 pour le 1/N. Reproductible (70 % des seeds au-dessus) mais pas
  significatif face à l'aléa des marchés (DSR 0,33). Walk-forward : 4 années sur 8, et non plus 5.
- Exp. 8 : BASE est 5e sur 61. La gagnante (t033) fait jeu égal avec BASE en val et en test (p = 0,33 et 0,76).
  Seul le taux d'apprentissage compte vraiment (ρ = −0,60), et toujours par le turnover.

## Étape 8 — Livrables, diagnostics marché et Phase 5 exploratoire (5 déc. 2026) (PR #9, #10, #11, #12)

**Commits & PRs :**
- **PR #9** (`a3f7da2` → `65e5bb3`, fusion `9db44f7`) : nettoyage de `requirements.txt` (retrait de `vectorbt` et paquets inutilisés, ajout `scipy`) et alignement `README.md` / `journal.md`.
- **PR #10** (`9496941` → `3e007de`, fusion `891c66d`) : ajout des tests d'incertitude marché (PSR, Memmel 2003, bootstrap par blocs stationnaires de Politis–Romano 1994), tests de causalité sur `dataset.py` (dont décalage FRED d'un jour) et diagnostic causal post-hoc (`experiments/exp_diagnostics.py` + contrôles `10/11·(1/N)+1/11·Cash` et `1/11 Buy&Hold`).
- **PR #11** (`38ccb56` → `a7b0858`, fusion `6bfa43f`) : fiabilisation de la présentation (courbe des poids, drawdown SVG, 2 slides Backup Q&A, générateur autonome hors-ligne `build_standalone.py`) et mise à jour Phase 4 du notebook `notebooks/demo_trading_rl.ipynb`.
- **PR #12** (`ef4adda` → `1e3fbeb`, fusion `09872f1`) : étude exploratoire **Phase 5** sur VLab (30 seeds & walk-forward 2019–2026) : statistiques exactes d'inactivité sur les 30 checkpoints VLab, **Exp. 9** (`src/models/bptt.py`, `experiments/exp9_bptt.py`), **Exp. 10** (`src/envs/meta_env.py`, `src/eval/yang_ensemble.py`, `experiments/exp10_meta.py`), suite portée à **51 tests** pytest et synthèse [resultats_phase5.md](resultats_phase5.md).

| Décision | Pourquoi |
|---|---|
| Séparation stricte *Phases 1–4 confirmatoire* vs *Phase 5 exploratoire* | La Phase 5 a été conçue après observation du jeu de test ; toute performance sur 2022–2026 doit donc être contrôlée par walk-forward complet 2019–2026 (240 runs/méthode) et tests de Memmel / Politis–Romano. |
| Contrôles passifs `10/11+Cash` et `1/11 Buy&Hold` + tests Memmel / Politis–Romano | Distinguer la reproductibilité inter-seeds (`p = 0,004` sur un seul historique) de la significativité face à l'incertitude de marché (`p = 0,314`), et isoler l'effet mécanique des ~9 % de cash. |
| Exp. 9 : BPTT différentiable exact (`MLP [64,64]`, sans cage) | Trancher définitivement si la quasi-inactivité de `PPO BASE` venait de PPO / `tau=2` / `trade_band=0,20` ou du faible rapport signal/bruit des features journalières. |
| Exp. 10 : Méta-allocation mensuelle (`Meta-PPO`, 5 stratégies causales) + `Yang et al. (2020)` | Combler l'écart du cadrage (ensemble glissant de Yang et al.) et tester un problème RL mieux posé (fréquence mensuelle, action libre $\Delta^4$, `truncated=True`, macro stationnaire). |

**Résultats ([resultats_phase5.md](resultats_phase5.md)) :**
- **Diagnostics BASE (30 checkpoints VLab) :** `99,39 %` des jours test à turnover nul (`99,51 %` en val), `8,79 %` de cash moyen, $R^2 = 0{,}9987$ et $\beta = 0{,}907$ vs `1/N` ; Memmel $p = 0{,}314$ (test) et $p = 0{,}452$ (WF) ; en WF 2019–2026, `1/11 Buy&Hold` sans ordre atteint `0,840` contre `0,825` pour PPO BASE.
- **Exp. 9 (BPTT) :** val `1,205` ≈ BASE `1,196` (19/30 seeds figées à `epoch 0`, 11/30 actives à `1,295`), mais chute nette en test (`0,351 ± 0,252`, Memmel $p = 0{,}001$) et en WF (`+0,131`, $p = 0{,}004$, turnover `20–35 /an`). Le verrou journalier est bien l'information, pas PPO.
- **Exp. 10 (Meta-PPO & Yang et al. 2020) :** vraie rotation active ($\sigma$ `13–38 %`, turnover `5,6 /an`), **#1 en test** (`0,572 ± 0,068`, Ensemble `0,591`, MDD `−15,3 %`) et bat nettement les trois variantes de *Yang et al.* partout (`−0,03` à `0,38` en test) ; mais non significatif face au bruit de marché (Memmel $p = 0{,}724$ vs `1/N`, $p = 0{,}406$ vs `1/5`) et derrière `1/5` / `1/N` en val (`1,091`) et en WF (`0,763`).

## Étape 9 — Phase 6 : contrôle positif, dissection de la politique et CI (5 déc. 2026) (PR #14, #15)

**Commits & PRs :**
- **PR #15** (`c99b206` → `31f861c`, fusion `fb85ba5`) : flag `truncate` optionnel dans `PortfolioTradingEnv`
  (défaut inchangé), **Exp. 11** (`experiments/exp11_synthetic_ic.py`) et ses résultats VLab (30 seeds × 7 IC).
- **PR #14** (`96ff134` → `3383b73`, fusion `794be99`) : GitHub Action `pytest`, dissection post-hoc
  (`experiments/exp_dissection.py`) et ses résultats VLab.

| Décision / incident | Pourquoi |
|---|---|
| Signal synthétique = rendement Open[t+1]→Open[t+6] + bruit **orthogonalisé** par actif et par split | L'IC empirique vaut exactement la cible sur chaque split (test unitaire), et le même bruit sert pour tous les IC : seule l'intensité change. |
| Grille étendue à IC 0,2 / 0,3 / 0,5 (`--ext`) | À IC ≤ 0,10, aucun agent ne décollait. Un contrôle positif qui ne devient jamais positif ne répond pas à la question. |
| Règle oracle non apprise `w ∝ exp(0,5·s)` en référence | Sépare « le signal est exploitable net de frais » de « l'agent sait l'exploiter », et donne l'IC minimal exploitable. |
| Gain mesuré aussi contre la même méthode à IC = 0 | Retire les effets mécaniques (cash de BASE, frais de LOOSE) pour isoler l'exploitation du signal. |
| Dissection sur les poids **voulus** (avant la bande) | Les poids exécutés de BASE sont de la dérive (99,4 % de jours sans ordre) ; seuls les poids voulus montrent la politique. |
| Règle VIX calibrée sur 2011–2021 seulement, puis WF recalibré chaque année | Aucune information du test dans le choix de (x, y). |
| **Incident :** PPO lancé sur le GPU | `LD_LIBRARY_PATH` rendait CUDA visible ; relancé avec `CUDA_VISIBLE_DEVICES=` (PPO-MLP est plus lent sur le T4). |
| **Incident :** token GitHub sans accès aux checks | Le statut de la CI n'est pas lisible par l'API ; la recette exacte de la CI a été rejouée dans un venv neuf sur VLab (58 tests verts). |

**Résultats ([resultats_phase6.md](resultats_phase6.md)) :**
- **Exp. 11 :** PPO BASE ignore le signal même à IC 0,5 (0,54 en test, contre 1,65 pour la règle oracle) : la cage
  le rend sourd. PPO LOOSE exploite le signal de façon significative dès IC 0,20, mais n'en capte que 12 % et ne bat
  jamais le 1/N (39 rotations/an). IC minimal exploitable net de 10 bps ≈ 0,09 (0,20 pour battre le 1/N
  significativement), alors que nos meilleurs prédicteurs sont à IC ≈ 0.
- **Dissection :** BASE veut 9,1 % ± 0,1 % de cash et 0,8 % d'écart actif, sans aucune dépendance au régime
  (R² = 0,02). Meta-PPO fait un vrai timing de volatilité, mais instable. La règle « 1/N + 50 % de cash si VIX > 25 »
  fait moins bien que BASE en test (0,40 contre 0,54) et en WF (0,72 contre 0,82).

## Étape 10 — Phase 7 et ingénierie (5 déc. 2026) (PR #18 à #26)

**Commits & PRs :**
- **PR #18** (`ddf54c9` → `6f320a4`, fusion `1e02fba`) : `src/manifest.py` et manifeste JSON par run et par
  expérience dans `experiments/runner.py` (commit git, config, seed, SHA-256 des snapshots, versions, métriques).
- **PR #19** (`3d10197` → `0151be6`, fusion `b133d2c`) : `requirements.lock`, `Makefile`
  (`install` / `test` / `smoke` / `reports` / `final`), `Dockerfile`, test de non-régression PPO, CI installée
  depuis le lock.
- **PR #20** (`93a0d9d` → `349d465`, fusion `6b9d03b`) : `ruff.toml`, nettoyage du code mort, job `lint` en CI.
- **PR #21** (`f21edcd`, fusion `1ab0c13`) : univers `large50` (50 plus grosses capitalisations US fin 2009 encore
  cotées) et son snapshot hors-ligne.
- **PR #22** (`dddb30d` → `e46360d`, fusion `9d39ec3`) : manifestes étendus aux expériences qui entraînent hors du
  runner (Exp. 6 walk-forward, 9, 10, 11 BPTT).
- **PR #23** (`e6fdaa5` → `51eda24`, fusion `3b02ca8`) : **Exp. 13** (`experiments/exp13_factors.py`), facteurs de
  prix causaux, IC de coupe, règle tilt, stage PPO serveur.
- **PR #24** (`9c9e8b9` → `ab7c052`, fusion `170789c`) : démonstrateur de **paper trading** quotidien (politique BASE
  seed 0 figée, registre, tableau de bord, GitHub Action vers la branche `paper-trading-data`).
- **PR #25** (`2456875` → `84dd992`, fusion `2966191`) : **Exp. 12** (`experiments/exp12_ic_breadth.py`), seuil
  d'IC oracle selon largeur, horizon et frais, loi fondamentale, stage PPO serveur.
- **PR #26** (`4d6c6fe`, fusion `dcea75d`) : résultats bruts des stages PPO des Exp. 12 et 13 (VLab, 30 seeds).
- Suite portée à **79 tests** pytest (+ ruff) en CI.

| Décision / incident | Pourquoi |
|---|---|
| Manifeste JSON par run et par expérience | Rattacher chaque chiffre à son commit, sa config, sa seed et le hash exact des données. |
| Lock + Makefile + Docker + test de non-régression PPO | Un tiers doit pouvoir réinstaller les versions exactes, régénérer tous les tableaux sans réentraîner (`make reports`) et détecter une dérive numérique (`make smoke`). |
| Univers `large50` avec biais du survivant assumé | Seule façon hors-ligne et gratuite d'avoir 50 actifs liquides sur 2011–2026 ; le biais touche autant la règle que sa référence 1/N et est documenté. |
| Seuils d'IC définis par la **règle oracle**, pas par PPO | L'oracle donne la borne de ce qu'un signal permet net de frais ; PPO mesure ensuite ce qu'un agent en tire. |
| κ choisi sur la val, 20 tirages du bruit | Aucun choix sur le test ; un seul tirage (Phase 6) s'est révélé plutôt favorable. |
| Facteur donné à PPO choisi sur train + val | Le momentum 12-1 est le seul à IC non trivial ; le test n'a pas servi à le choisir. |
| **Incident :** statut de la CI illisible avec le token | Une branche `ci-debug` exportait les logs de la CI sous une forme lisible : ils ont prouvé que la CI x86_64 était verte (le lock et le test de non-régression passent aussi sous Linux x86). |
| **Incident :** fusion refusée (token sans scope `workflow`) | Les branches en retard sur main ne pouvaient pas être mises à jour ni fusionnées côté GitHub avec ce token, main touchant `.github/workflows/` : main a été fusionné dans la branche en local (`349d465`, `84dd992`), puis la PR fusionnée. |
| **Incident :** fausse alarme sur la durée de l'Exp. 12 sur VLab | La première estimation d'ETA reposait sur un mauvais décompte des runs terminés ; l'étage PPO (480 runs) a pris **84 min** sur 18 CPU, conforme à l'estimation initiale (~1 h 30). |

**Résultats ([resultats_phase7a.md](resultats_phase7a.md), [resultats_phase7b.md](resultats_phase7b.md),
[paper_trading.md](paper_trading.md)) :**
- **Exp. 12 (oracle) :** à 10 bps, l'IC qui égale le 1/N passe de 0,069 (10 ETFs, H = 5) à 0,040 (50 actions,
  H = 5) et 0,024 (50 actions, H = 21) en test. La largeur suit la loi fondamentale (facteur 0,4–0,6 pour 0,45
  prédit) ; un horizon plus long *abaisse* le seuil (le coût baisse en 1/H) ; le seuil est presque proportionnel aux
  frais. Battre le 1/N de façon démontrable demande encore IC ≥ 0,15 dans le meilleur cas.
- **Exp. 12 (PPO, large50, 30 seeds) :** aucun gain attribuable au signal jusqu'à IC 0,20 (Δ vs IC = 0 ≤ 0,006 en
  test, non significatif). BASE reste à 0,66 (1/N 0,647), LOOSE à 0,42–0,43 avec ~32 rotations/an. Sur 10 ETFs
  (Exp. 11), LOOSE exploitait encore un IC de 0,20.
- **Exp. 13 :** seul le momentum 12-1 sur ETFs a un IC de coupe non trivial (0,051 / 0,021 / 0,066), au niveau du
  seuil, pas au-dessus ; sur large50 tous les facteurs sont ≤ 0,025. La règle tilt ne bat jamais le 1/N (0/16 après
  Holm). Donné à PPO LOOSE : +0,011 de Sharpe en test (0,310 contre 0,299, p 0,25), non significatif.
- **Paper trading :** backfill 2026 (232 séances) : agent +8,9 % contre +10,3 % pour le 1/N mensuel, un seul ordre
  (l'investissement initial). Cohérent avec une politique quasi 1/N qui ne sort jamais de sa bande.

## Bilan

- **Ce qui a vraiment compté :** maîtriser les frais de transaction, via la paramétrisation des actions.
- **Ce qui n'a rien apporté :** la récompense, l'algorithme, l'architecture, les prévisions supervisées.
- **Conclusion confirmatoire (Phases 1–4) :** l'agent journalier apprend un `10/11·(1/N) + 1/11·Cash` quasi figé (`99,39 %` de jours sans trade, `8,79 %` de cash), pas une source d'alpha. C'est un résultat négatif, mais solide et démontré proprement.
- **Phase 3 (news) :** le sentiment est réel mais déjà dans les prix quand on peut agir. Elle confirme que le
  facteur limitant est l'information, pas le modèle.
- **Phase 4 (30 seeds, hyperparamètres) :** les conclusions tiennent, en plus net. BASE est sur un plateau : ni
  les ablations ni 60 configs optimisées ne la battent.
- **Phase 5 (exploratoire post-diagnostic) :** l'Exp. 9 (BPTT) tranche définitivement que le verrou journalier est
  l'information, pas PPO ni la cage d'action ; l'Exp. 10 (Meta-PPO mensuel) démontre une vraie rotation active qui
  domine nettement l'ensemble glissant de Yang et al. (2020) et finit #1 en test (`0,57`, Ensemble `0,59`), mais sans
  surperformance statistiquement significative face aux mix statiques (`1/5`, `1/N`) en test ni sur le walk-forward
  2019–2026.
- **Phase 6 (contrôle positif) :** la cage de BASE le rend sourd à tout signal, mais même desserré ou par
  gradient exact, aucun agent ne bat le 1/N sous un IC d'environ 0,2 à 0,5. L'oracle fixe le seuil
  d'exploitabilité à IC ≈ 0,09 net de frais : le verrou reste l'information.
- **Phase 7 (seuil d'exploitabilité quantifié) :** le seuil d'IC oracle baisse avec la largeur (~1/√N), monte avec
  les frais et *baisse* avec un horizon plus long (0,02–0,04 sur 50 actions à 10 bps) ; les facteurs de prix
  documentés sont au niveau de ce seuil ou en dessous ; et PPO n'exploite pas des signaux synthétiques 5 à 8 fois
  au-dessus (IC 0,20 sur 50 actions).
- **Ingénierie :** manifestes de traçabilité sur toutes les expériences qui entraînent, lock des versions, Makefile,
  Docker, test de non-régression PPO, ruff et 79 tests en CI, paper trading quotidien de la politique figée.
- **Conclusion d'ensemble :** le verrou est d'abord l'information, et il est maintenant chiffré : l'IC minimal
  exploitable décroît en ~1/√N, croît avec les frais et diminue quand l'horizon s'allonge ; les facteurs de prix
  disponibles sont au niveau de ce seuil ou en dessous. S'y ajoute une inefficacité d'apprentissage : dans nos
  réglages (200k pas, MLP), PPO ne tire rien de signaux bien au-dessus du seuil oracle. Un meilleur signal ne
  suffirait donc pas sans un agent plus efficace en échantillons.
- **Pas fait :** phase 1 (mono-actif), news horodatées à la minute, signaux fondamentaux ou intraday.
