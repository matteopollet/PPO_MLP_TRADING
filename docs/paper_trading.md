# Paper trading quotidien (démonstrateur d'ingénierie)

Objectif : montrer la politique retenue (PPO-MLP, config `BASE`, seed 0 de l'évaluation finale) tourner « en production »,
un pas par jour de bourse, avec un registre persistant et un tableau de bord de suivi. **Simulation uniquement** :
aucun broker, aucun ordre réel, capital fictif de 100 000 $.

## Architecture

```text
GitHub Actions (lun-ven 22:30 UTC)            experiments/paper_trading.py
  └─ checkout main + branche paper-trading-data ──► 1. télécharge Yahoo + FRED -> state/data/market.csv.gz
                                                    2. features = build_dataset() de la recherche, contrôles
                                                    3. exécute la décision de la veille (PortfolioTradingEnv.step_weights)
                                                    4. décide la cible du lendemain (politique figée)
                                                    5. ledger.csv + status.json + dashboard.html
  └─ commit + push sur paper-trading-data (jamais main)
```

| Élément | Emplacement |
| :--- | :--- |
| Politique figée + manifeste | `paper/model/ppo_base_s0.zip` / `.json` (versionnés, 277 Ko) |
| Pas quotidien, backfill, contrôles | `experiments/paper_trading.py` |
| Tableau de bord | `experiments/paper_dashboard.py` -> `<state>/dashboard.html` |
| Planification | `.github/workflows/paper-trading.yml`, `make paper` |
| Tests (synthétiques, sans réseau) | `tests/test_paper_trading.py` |

**Politique figée.** `python -m experiments.paper_trading --freeze` réentraîne `BASE` seed 0 sur le snapshot de recherche
(torch mono-thread, comme le runner) : les poids obtenus sont **identiques bit à bit** au checkpoint
`checkpoints/final/PPO-MLP (config retenue)_s0.zip` de `experiments.final_test` (Sharpe test 0,571). Le manifeste JSON
donne le commit, la config, la seed, les hash des snapshots et les métriques val/test.

**Données.** Chaque run retélécharge tout l'historique (2010 -> veille) dans `<state>/data/market.csv.gz` via
`build_dataset(snapshot=...)` : le snapshot de recherche `data/snapshot/market.csv.gz` n'est jamais modifié, et les
features sont calculées par exactement le même code qu'en recherche (z-scores glissants causaux, macro FRED décalée d'un jour).

**Exécution.** Aucune logique de marché n'est réécrite : le registre fournit l'état (poids à la clôture, valeur),
`PortfolioTradingEnv.step_weights` applique gap overnight + rémunération du cash, bande de non-trading (0,20),
frais 10 bps à l'ouverture et drift intraday. Un rollout `run_agent` sur 2026 donne les mêmes valeurs que le registre
construit pas à pas (écart < 1e-9 $).

**Registre** (`ledger.csv`, une ligne par jour de bourse) : `date`, `value`, `bench_value` (1/N rééquilibré tous les
21 jours, comme la baseline « 1/N mensuel »), `turnover`, `fees` ($), `traded`, puis pour cash + chaque ETF :
`w_` (poids détenus à la clôture), `exec_` (cible exécutée à l'ouverture, après bande), `order_` (ordre = exécuté - drifté),
`intent_` (cible décidée à la clôture pour le lendemain), `bw_` (poids du 1/N).

**Robustesse.**
- *Idempotence* : seules les barres postérieures à la dernière ligne sont traitées ; relancer le même jour n'ajoute rien.
- *Jour férié / pas de nouvelle barre* : statut `no_new_bar`, code 0.
- *Barre partielle* : avant 16:30 heure de New York, la séance du jour est exclue (`--asof`).
- *Refus* (code 2, statut `refused`, alerte sur le tableau de bord) : dernière barre incomplète (NaN), valeurs non finies,
  donnée en retard de plus de 3 jours ouvrés, date du registre absente des données téléchargées.

## Lancer

```bash
make paper                                                     # = backfill depuis le 2026-01-01 puis pas quotidiens, dans paper/
python -m experiments.paper_trading --state-dir /tmp/p --backfill 2026-01-01
python -m experiments.paper_trading --offline                  # rejoue sans télécharger (débogage)
python -m experiments.paper_dashboard --state-dir paper        # régénère seulement le HTML
```

`--backfill DATE` n'a d'effet que si le registre est vide (sinon il est ignoré) : la même commande sert au premier
lancement et aux suivants. Dans GitHub Actions, l'état est lu et réécrit sur la branche `paper-trading-data`
(créée orpheline au premier run) ; le tableau de bord se consulte en téléchargeant `dashboard.html` de cette branche.

## Tableau de bord

Fichier HTML autonome (PNG matplotlib embarqués) : indicateurs (valeur, performance agent vs 1/N, jours avec ordre,
jours depuis le dernier ordre, frais et turnover cumulés, date de la dernière barre, heure du dernier run, statut),
performance cumulée et drawdown agent vs 1/N, poids cible vs détenus, écart L1 cible/détenu dans le temps, turnover
journalier, 15 dernières lignes du registre.

Alertes : refus de trader (critique), registre en retard de plus de 3 jours ouvrés (critique), drawdown > 20 % (critique),
écart L1 cible/détenu > 0,30 (attention : la bande de 0,20 en explique normalement jusqu'à ~0,2).

## Backfill 2026 (run local du 2026-12-05)

232 jours de bourse du 2026-01-02 au 2026-12-04 : agent **108 911 $ (+8,9 %)** contre **110 270 $ (+10,3 %)** pour le
1/N mensuel ; **un seul ordre** (l'investissement initial du cash, turnover 0,90, 90 $ de frais), puis aucune décision
ne sort de la bande de non-trading. C'est cohérent avec la recherche : la politique retenue est un quasi-1/N
avec un peu de cash (turnover ~0,7/an sur le test).

## Limites

- Paper trading seulement : pas de broker, pas de slippage ni de prix d'exécution réels (ouverture Yahoo ajustée),
  pas de fractions d'actions ni de taille minimale d'ordre.
- Données gratuites (Yahoo, FRED) : retards ou révisions possibles ; les prix ajustés sont recalculés à chaque
  téléchargement (les rendements, donc le registre, n'en dépendent pas).
- Calendrier approximatif : jours ouvrés NumPy (pas le calendrier NYSE) ; d'où la tolérance de 3 jours ouvrés.
- La politique est figée (entraînée sur 2010-2018) ; aucun réentraînement ni surveillance de dérive des features.
- Univers de 10 ETFs choisis a posteriori pour leur liquidité ; la performance live d'un an n'a aucune valeur statistique.
- L'Action ne s'exécute qu'une fois le workflow présent sur la branche par défaut ; son déclenchement planifié
  peut être retardé par GitHub.
