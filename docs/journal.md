# Journal du projet

Chronologie des étapes, des décisions prises et de leurs raisons. Les chiffres détaillés sont dans
[resultats_phase2.md](resultats_phase2.md), [resultats_phase3.md](resultats_phase3.md) et [resultats_phase4.md](resultats_phase4.md) ; les commits cités se retrouvent avec `git show <hash>`.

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

## Bilan

- **Ce qui a vraiment compté :** maîtriser les frais de transaction, via la paramétrisation des actions.
- **Ce qui n'a rien apporté :** la récompense, l'algorithme, l'architecture, les prévisions supervisées.
- **Conclusion :** l'agent apprend un 1/N robuste légèrement incliné, pas une source d'alpha. C'est un résultat
  négatif, mais solide et démontré proprement.
- **Phase 3 (news) :** le sentiment est réel mais déjà dans les prix quand on peut agir. Elle confirme que le
  facteur limitant est l'information, pas le modèle.
- **Phase 4 (30 seeds, hyperparamètres) :** les conclusions tiennent, en plus net. BASE est sur un plateau : ni
  les ablations ni 60 configs optimisées ne la battent.
- **Pas fait :** phase 1 (mono-actif), ensemble à la Yang et al.
