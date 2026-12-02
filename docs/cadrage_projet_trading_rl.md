# Cadrage du Projet IA — Stock Trading par Reinforcement Learning

## 1. Sujet choisi
**Allocation dynamique de portefeuille boursier par Reinforcement Learning profond (DRL) hybride et multimodal.**

Le projet répond aux deux dimensions du sujet :
1. **Exploiter l'historique pour anticiper le futur** via un modèle supervisé prédisant la volatilité et le rendement espéré à court terme (en strict *out-of-fold*).
2. **Prendre des décisions séquentielles de trading sous contrainte de risque et de coûts** via un agent RL évoluant dans un simulateur de marché réaliste.

---

## 2. Objectifs
* **Objectif principal :** Concevoir un simulateur de trading réaliste compatible `gymnasium` et entraîner un agent RL capable d'allouer dynamiquement un portefeuille multi-actifs en générant un meilleur rendement ajusté du risque (**Sharpe / Calmar**) et un **Maximum Drawdown** plus faible que les stratégies passives de référence, **net de frais de transaction**.
* **Objectifs scientifiques & techniques :**
  1. Garantir une chaîne de données **sans fuite temporelle** (*look-ahead bias*) et **sans biais de survie**.
  2. Comparer rigoureusement plusieurs formulations de récompense, algorithmes RL et architectures neuronales (MLP, 1D-CNN causal, LSTM, approche hybride Supervisé + RL).
  3. *(Extension multimodale)* Mesurer l'apport réel du sentiment des actualités financières (**FinBERT**) fusionné aux séries temporelles.
  4. Évaluer la robustesse hors-échantillon sur plusieurs régimes de marché (krach COVID 2020, bear market 2022, reprise 2023–2026) et sur plusieurs *seeds*.

---

## 3. Environnement de trading choisi
Approche en deux temps pour sécuriser le projet :
* **Phase 1 (MVP mono-actif, semaines 1–2) : [`Gym-Trading-Env`](https://github.com/ClementPerroud/Gym-Trading-Env)** (`pip install gym-trading-env`)
  * Permet de valider rapidement la boucle RL sur 1 actif (`SPY`) avec frais (`trading_fees`), intérêts de découvert (`borrow_interest_rate`) et actions discrètes de position cible `{-1, -0.5, 0, +0.5, +1}`.
* **Phase 2 (Cœur du projet multi-actifs) : Environnement custom `PortfolioTradingEnv(gymnasium.Env)` (~200 lignes en NumPy `np.float32`)**
  * **Zéro Pandas dans `step()`** (rapide et parallélisable via `SubprocVecEnv` de Stable-Baselines3, validé par `check_env`).
  * **Exécution réaliste à `Open[t+1]` :** décision prise à la clôture $t$, le **gap overnight** ($\text{Open}_{t+1}/\text{Close}_t - 1$) est encaissé par l'ancienne position $\mathbf{w}_{t-1}$, puis le rééquilibrage s'exécute à `Open[t+1]`.
  * **Comptabilité exacte du *drift* des poids :** $\mathbf{w}'_t = (\mathbf{y}_t \odot \mathbf{w}_{t-1}) / (\mathbf{y}_t^\top \mathbf{w}_{t-1})$ (Jiang et al., 2017).
  * **Frictions réalistes :** frais + slippage de **10 bps (0,10 %)** par côté appliqués sur le turnover réel $\|\mathbf{w}_t - \mathbf{w}'_t\|_1$.
  * **Cash rémunéré :** la poche cash $w_{0,t}$ rapporte le taux sans risque journalier $r_{f,t}$ (`DGS3MO` / 252).
  * **Espace d'actions :** continu `Box(-1.0, 1.0)` de dimension $N+1$, projeté sur le simplexe $\Delta^N$ dans l'environnement via **`softmax(action / tau)`** ($\tau = 0{,}2$) pour éviter le plafonnement des poids sous SB3.
* **Outil d'évaluation des baselines :** **`VectorBT`** (ou NumPy) uniquement en post-traitement.

---

## 4. Données choisies et où les récupérer

### A. Univers d'actifs
* **Portefeuille principal (10 ETFs liquides US + Cash — zéro biais de survie, 2010–2026) :**
  * Actions larges & secteurs : `SPY` (S&P 500), `QQQ` (Nasdaq-100), `XLK` (Tech), `XLF` (Finance), `XLE` (Énergie), `XLV` (Santé), `XLI` (Industrie), `XLP` (Consommation défensive).
  * Actifs refuges / décorrélés : `TLT` (Obligations US 20 ans), `GLD` (Or) + **Cash** rémunéré à $r_f$.
* **Sous-univers pour l'extension News (10 actions majeures US) :** `AAPL`, `MSFT`, `AMZN`, `GOOGL`, `NVDA`, `META`, `JPM`, `JNJ`, `XOM`, `WMT`.

### B. Sources gratuites et exactes
| Type de données | Source choisie | Où la récupérer | Détails techniques |
| :--- | :--- | :--- | :--- |
| **Prix OHLCV journaliers (2016–2026)** | **Alpaca Markets API** (plan gratuit *Basic*) | https://alpaca.markets (`pip install alpaca-py`) | 200 req/min, `adjustment='all'` (splits + dividendes). |
| **Complément OHLCV (2010–2016)** | **Tiingo** (*Starter* gratuit) ou **Stooq** | https://api.tiingo.com / https://stooq.com/db/h/ | Historique EOD long, stocké en **Parquet** localement. |
| **Macroéconomie & Taux sans risque (2010–2026)** | **FRED API** (Fed de St. Louis, gratuit) | https://fred.stlouisfed.org | Séries : `VIXCLS` (VIX), `DGS3MO` (taux sans risque 3M), `FEDFUNDS`, `T10Y2Y` (pente taux), `CPIAUCSL` (aligné à sa date de publication). |
| **News financières (extension Phase 3)** | **FNSPID** (1999–2023) + **Alpaca News (Benzinga)** (2015–2026) | https://huggingface.co/datasets/Zihan1004/FNSPID & https://docs.alpaca.markets/docs/historical-news-data | Encodées **hors-ligne** via [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert) ; timestamps convertis en `America/New_York` (toute news après 16h00 ET décalée à $t+1$). |

### C. Features en entrée de l'agent (strictement stationnaires, jamais de prix bruts)
* **Marché (8–10 features par actif, z-score glissant causal sur 60j, clippé dans $[-4, 4]$) :** log-rendements (1j, 5j, 20j), gap overnight $\ln(O_t/C_{t-1})$, range $\ln(H_t/L_t)$, volume relatif $\ln((\text{Vol}_t+1)/(\text{SMA}_{20}+1))$, volatilité réalisée 20j, `ATR_14 / Close`, `(RSI_14 - 50) / 50`, `MACD / Close`, Bollinger `%B`, `ADX_14 / 100`.
* **Macro & Régime :** $\ln(\text{VIX}_t/20)$, $\Delta\text{VIX}_{5j}$, `T10Y2Y`, `DGS3MO`, Indice de Turbulence causal sur 252j.
* **Portefeuille (ratios sans dimension) :** part de cash $w_{0,t}$, poids dérivés $\mathbf{w}'_t$, PnL latent %, drawdown courant $\text{DD}_t \in (-1, 0]$.
* **Sentiment (extension Phase 3) :** score FinBERT à décroissance exponentielle (demi-vie 3j), $\ln(1 + \text{nb\_news}_t)$, indicateur binaire `has_news_today`.

---

## 5. Travaux existants (Références bibliographiques)
1. **Jiang, Z., Xu, D., & Liang, J. (2017).** *A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem* (EIIE, simplexe, drift des poids $\mathbf{w}'_t$). — [arXiv:1706.10059](https://arxiv.org/abs/1706.10059)
2. **Liu, X.-Y. et al. (2020, 2022).** *FinRL* ([arXiv:2011.09607](https://arxiv.org/abs/2011.09607)) & *FinRL-Meta: Market Environments and Benchmarks for Data-Driven Financial RL*, NeurIPS 2022 ([arXiv:2211.03107](https://arxiv.org/abs/2211.03107)).
3. **Yang, H., Liu, X.-Y., Zhong, S., & Walid, A. (2020).** *Deep Reinforcement Learning for Automated Stock Trading: An Ensemble Strategy* (Ensemble PPO / A2C / DDPG), ACM ICAIF '20. — [PDF](https://openfin.engineering.columbia.edu/sites/default/files/content/publications/ensemble.pdf)
4. **Moody, J. et al. (1998) & Moody, J., & Saffell, M. (2001).** *Learning to Trade via Direct Reinforcement* (Differential Sharpe Ratio `DiffSR` & Downside Deviation Ratio `DDR`), IEEE TNN. — [IEEE](https://ieeexplore.ieee.org/document/935097)
5. **Théate, T., & Ernst, D. (2021).** *An Application of Deep Reinforcement Learning to Algorithmic Trading* (TDQN), Expert Systems with Applications. — [arXiv:2004.06627](https://arxiv.org/abs/2004.06627)
6. **Sun, S., Wang, R., & An, B. (2023).** *Reinforcement Learning for Quantitative Trading* (Survey), ACM TIST ([arXiv:2109.13851](https://arxiv.org/abs/2109.13851)) & **Hambly, B., Xu, R., & Yang, H. (2023).** *Recent Advances in RL in Finance*, Mathematical Finance ([arXiv:2112.04553](https://arxiv.org/abs/2112.04553)).
7. **Dong, Z. et al. (2024).** *FNSPID: A Comprehensive Financial News Dataset in Time Series*, KDD 2024 ([arXiv:2402.06698](https://arxiv.org/abs/2402.06698)) & **Benhenda, M. (2025).** *FinRL-DeepSeek* (piste exploratoire LLM + RL, [arXiv:2502.07393](https://arxiv.org/abs/2502.07393)).
8. **Bailey, D. H., & López de Prado, M. (2014).** *The Deflated Sharpe Ratio* ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551)) & **López de Prado, M. (2018).** *Advances in Financial Machine Learning*, Wiley.
9. **Henderson, P. et al. (2018)** ([arXiv:1709.06560](https://arxiv.org/abs/1709.06560)) & **Agarwal, R. et al. (2021)** ([arXiv:2108.13264](https://arxiv.org/abs/2108.13264)) — Reproductibilité et protocole multi-seeds en DRL.

---

## 6. Métriques d'évaluation, Baselines & Protocole anti-overfitting

### Protocole temporel (strictement chronologique, jamais de K-Fold aléatoire)
* **Train :** `2010–2018` (marché haussier + corrections 2015–2016 et fin 2018)
* **Validation (sélection d'hyperparamètres & early stopping) :** `2019–2021` (inclut le **krach COVID 2020** + rebond)
* **Test final (touché une seule fois) :** `2022–2026` (inclut le **bear market 2022** + hausse des taux + reprise 2023–2026)
* **Validation complémentaire :** **Walk-Forward** annuel en fenêtre expansive (`2019` $\to$ `2026`).
* **Reproductibilité :** **5 seeds indépendantes minimum** par configuration (médiane / IQM ± écart-type).

### Métriques (toutes nettes de frais 10 bps, intégrant $r_f$)
1. **Performance :** Rendement cumulé, **CAGR** (taux de croissance annuel composé).
2. **Risque :** Volatilité annualisée, **Maximum Drawdown (MDD)**.
3. **Rendement ajusté du risque (métriques principales) :** **Sharpe Ratio** (en excès de $r_f$), **Sortino Ratio**, **Calmar Ratio** ($\text{CAGR}/|\text{MDD}|$).
4. **Réalisme & robustesse statistique :** **Turnover annualisé**, **Deflated Sharpe Ratio (`DSR`)** (correction du biais de sélection sur le nombre d'essais).

### 6 Baselines obligatoires (même univers, mêmes dates, mêmes frais)
1. **Buy-and-Hold** sur `SPY` (indice marché).
2. **Equal-Weight rebalancé ($1/N$)** mensuellement sur les 10 ETFs.
3. **Markowitz Minimum-Variance** (covariance roulante avec shrinkage Ledoit-Wolf).
4. **Stratégie technique simple** (Momentum cross-sectionnel 12-1 mois ou croisement SMA 20/60).
5. **Politique aléatoire** (moyenne sur 20 seeds — *sanity check* du simulateur).
6. **Cash sans risque** (`DGS3MO` pur — plancher sans risque).

---

## 7. Plan d'expérimentations

| # | Expérience | Ce que l'on compare | Question scientifique testée |
| :--- | :--- | :--- | :--- |
| **Exp. 1** | **MVP Mono-actif** (`Gym-Trading-Env`, `SPY`) | `PPO` MLP (actions discrètes `{-1, -0.5, 0, 0.5, 1}`) vs Buy-and-Hold & Aléatoire | La chaîne données $\to$ env $\to$ agent apprend-elle un comportement non trivial net de frais ? |
| **Exp. 2** | **Ablation des récompenses** (Multi-actifs, `PPO`) | (a) Log-return net $\ln(V_t/V_{t-1})$ <br> (b) Log-return − Drawdown incrémental $\lambda\max(0, \text{DD}_{t-1}-\text{DD}_t)$ <br> (c) Excès vs $1/N$ <br> (d) `DiffSR` / `DDR` | Quelle fonction de récompense maximise le Sharpe/Calmar hors-échantillon sans *collapse 100% cash* ni sur-trading ? |
| **Exp. 3** | **Comparaison d'algorithmes RL** | `PPO` vs `A2C` vs `SAC` vs `RecurrentPPO` (+ Ensemble glissant type Yang et al.) | Quel algorithme résiste le mieux au faible rapport signal/bruit et aux changements de régime ? |
| **Exp. 4** | **Comparaison d'architectures réseau** (`BaseFeaturesExtractor`) | `MLP` vs `1D-CNN causal dilaté` (`[:, :, -1]`) vs `EIIE` (poids partagés par actif) vs `LSTM` (`RecurrentPPO`) | Un encodeur temporel/structuré bat-il réellement un MLP compact hors-échantillon ? |
| **Exp. 5** | **Hybride Supervisé + RL** (« Prédire l'avenir ») | `PPO` end-to-end vs **`LightGBM` OOF** (prédisant volatilité $\hat{\sigma}_{t+5}$ & rendement $\hat{\mu}_{t+5}$ en fenêtre expansive) $\to$ **`PPO`** | Séparer prévision supervisée et décision d'allocation RL améliore-t-il la généralisation ? |
| **Exp. 6** | **Robustesse, Stress-Tests & Extension News** | (a) Sensibilité aux frais : **0, 5, 10, 25 bps** <br> (b) **Walk-Forward** annuel 2019–2026 <br> (c) *(Extension)* Marché seul vs **Marché + FinBERT (*Gated Multimodal Fusion*)** sur 10 actions (FNSPID + Alpaca News) | La stratégie survit-elle à des frais plus élevés ? L'ajout des news crée-t-il un gain statistiquement significatif ? |

---

## 8. Modalités de notation & Livrables attendus

> **Point prioritaire pour l'équipe :** C'est la **présentation finale** qui compte le plus dans la notation, accompagnée du **rendu d'un notebook Jupyter fonctionnel** démontrant que le système tourne et produit les résultats annoncés.

### 1. Présentation finale (poids principal de la note)
* Mettre l'accent sur la **clarté pédagogique et la rigueur scientifique** plutôt que sur la complexité gratuite :
  * Problématique financière (pourquoi le RL, pièges classiques : biais de survie, look-ahead, frais/slippage, non-stationnarité).
  * Architecture claire (schéma du pipeline données $\to$ env $\to$ agent $\to$ évaluation).
  * **Visuels propres et lisibles** : courbes de valeur de portefeuille (log-scale), courbes de drawdown (en particulier sur le krach 2020 et le bear market 2022), répartition des poids dans le temps, tableaux comparatifs **multi-seeds** face aux 6 baselines et test de sensibilité aux frais.
  * Analyse critique honnête (limites, cas d'échec observés, ce qui fonctionne vraiment vs ce qui n'apporte pas de gain).

### 2. Notebook de démonstration à rendre (`notebooks/demo_trading_rl.ipynb`)
* Doit être **autonome, propre, commenté et exécutable de haut en bas** (« Run All » sans erreur) pour prouver que le projet fonctionne concrètement :
  1. Chargement des données préparées (avec cache local / jeu d'exemple pour éviter les blocages API le jour du rendu).
  2. Instanciation et vérification (`check_env`) de l'environnement de trading.
  3. Entraînement rapide (ou chargement d'un checkpoint pré-entraîné + quelques steps de démonstration) d'un agent `PPO`.
  4. Évaluation hors-échantillon et affichage automatique des **métriques clés** (Sharpe, Sortino, Calmar, MDD, CAGR, Turnover) + **graphiques comparatifs** contre les baselines.
* **Bonne pratique :** garder toute la logique métier dans `src/` et l'importer dans `notebooks/demo_trading_rl.ipynb` afin que le notebook reste court, clair et présentable.

