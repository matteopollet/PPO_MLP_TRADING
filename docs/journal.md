# Journal du projet

Chronologie des étapes, des décisions prises et de leurs raisons. Les chiffres détaillés sont dans
[resultats_phase2.md](resultats_phase2.md) ; les commits cités se retrouvent avec `git show <hash>`.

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

## Bilan

- **Ce qui a vraiment compté :** maîtriser les frais de transaction, via la paramétrisation des actions.
- **Ce qui n'a rien apporté :** la récompense, l'algorithme, l'architecture, les prévisions supervisées.
- **Conclusion :** l'agent apprend un 1/N robuste légèrement incliné, pas une source d'alpha. C'est un résultat
  négatif, mais solide et démontré proprement.
- **Pas fait :** phase 1 (mono-actif), ensemble à la Yang et al., optimisation des hyperparamètres de PPO,
  phase 3 (news / FinBERT).
