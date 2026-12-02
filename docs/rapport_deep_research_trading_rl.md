# Deep Research — IA de Stock Trading par Reinforcement Learning (Projet de Groupe)

> **Synthèse en 2 phrases :** Pour un projet étudiant en IA de trading sur actions, la réussite repose moins sur un modèle exotique que sur un simulateur `gymnasium` propre sans biais temporels, des features strictement stationnaires (log-rendements, indicateurs invariants d'échelle, sentiment FinBERT pré-calculé hors-ligne) et une évaluation multi-régimes face à des baselines rigoureuses. L'approche recommandée consiste à sécuriser un premier MVP mono-actif avec `Gym-Trading-Env`, puis à passer à un environnement multi-actifs custom NumPy (~200 lignes) couplé à **PPO** (ou hybride **LightGBM OOF + PPO**) optimisant le log-rendement ajusté du risque net de frais, validé sur au moins 5 seeds et plusieurs régimes de marché (dont le krach 2020 et le bear market 2022).

*(Rapport vérifié et consolidé après contre-expertise indépendante sur PyPI, GitHub, articles primaires et exécution réelle du code SB3 au 02/12/2026.)*

---

## 1. Environnement de simulation & backtesting pour le RL

Le sujet le souligne à juste titre : **l'environnement de simulation est la pièce la plus critique et la plus piégeuse**. Un mauvais simulateur laisse l'agent exploiter des bugs comptables ou des fuites d'information future (*look-ahead bias*), ce qui produit des courbes spectaculaires en backtest mais nulles en conditions réelles.

### 1.1 Comparatif des frameworks open-source (vérifié sur sources primaires)

| Framework | Maintenance & version PyPI (vérifié déc. 2026) | Natif `gymnasium` | Multi-actions (portefeuille) | Réalisme marché (frais, slippage, short) | Vitesse & Vectorisation | Effort pour une équipe étudiante |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **[Gym-Trading-Env](https://github.com/ClementPerroud/Gym-Trading-Env)** ([docs](https://gym-trading-env.readthedocs.io/)) | Active jusqu'en 2025 (`0.3.5`, fév. 2025) | Oui | Non (mono-actif ; `MultiDatasetTradingEnv` alterne les actifs entre épisodes) | `trading_fees` + `borrow_interest_rate` (short/levier) natifs ; pas de slippage de carnet | **Rapide** (tableaux `np.float32` pré-préparés dans `__init__`) | **Faible** (installation et prise en main rapides) |
| **[FinRL / FinRL-Meta](https://github.com/AI4Finance-Foundation/FinRL)** ([NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/0bf54b80686d2c4dc0808c2e98d430f7-Abstract-Datasets_and_Benchmarks.html)) | Dépôt Git actif (nov. 2026) + branche **FinRL-X (`FinRL-Trading`)** ; **PyPI figé en `0.3.7` (avril 2024)** $\to$ installer depuis Git | Oui (`StockTradingEnv`) | **Oui** (`StockTradingEnv`, ex. Dow 30) | Frais % (`buy_cost_pct`, `sell_cost_pct`), `hmax`, turbulence ; long-only par défaut, **pas de slippage natif** | Lent (`self.df.loc[self.day]` Pandas dans `step()`) | Moyen à élevé (dépendances lourdes, décalage PyPI/Git) |
| **[gym-anytrading](https://github.com/AminHP/gym-anytrading)** ([PyPI](https://pypi.org/project/gym-anytrading/)) | Stable / peu actif (`2.0.0`, août 2023 ; dernier push mars 2024) | Oui | Non (mono-actif uniquement) | Frais bid/ask % ; binaire Short/Long sans sizing ni cash réel | Rapide (logique minimale) | **Très faible** (prototype Jour 1 uniquement) |
| **[TensorTrade](https://github.com/tensortrade-org/tensortrade)** (`tensortrade-ng` `2.0.0a2`) | `1.0.4` (fév. 2026, exige Python $\ge 3.12$) | Oui (branches récentes) | **Oui** (OMS multi-wallets/exchanges) | OMS complet (ordres, commissions, `SlippageModel`), mais bugs de désynchronisation de soldes | **Lent** (couches Python lourdes) | **Élevé** (beaucoup de boilerplate) |
| **[Microsoft Qlib](https://github.com/microsoft/qlib)** | Active (`pyqlib 0.9.7`, août 2025 ; push nov. 2026 ; intégré à `RD-Agent`) | Module `qlib/rl/` dédié | Orienté exécution d'ordres mono-actif (SAOE) & pipeline quant | Simulateurs d'exécution réalistes + gestion point-in-time | Bonne | Élevé (courbe d'apprentissage plateforme) |
| **[NautilusTrader](https://github.com/nautechsystems/nautilus_trader)** | Très active (stable `1.231.0`, pré-release Rust `2.0.0rc10`, nov. 2026) | Non (plomberie custom requise) | **Oui** (moteur événementiel institutionnel) | Carnet d'ordres, latence, slippage, marge, frais exacts | **Très rapide** (cœur Rust) | **Élevé** (surtout utile pour la validation finale) |
| **[VectorBT](https://github.com/polakowo/vectorbt)** (OSS) | **Très active** (`1.2.2`, nov. 2026 ; OSS + PRO) | **Inadapté** | Oui (vectoriel) | Frais & slippage sur signaux statiques | Ultra-rapide en batch | **À utiliser uniquement pour évaluer les baselines**, pas dans `step()` |
| **[Backtrader](https://github.com/mementum/backtrader)** | **Quasi abandonné** (dernière release avril 2023, dernier push août 2024) | Non (`btgym` obsolète) | Oui | Bon réalisme événementiel | Lent (Python mono-thread) | **À éviter** |
| **Custom `gymnasium.Env` NumPy (~150–250 lignes)** | Contrôlé par l'équipe | **100% Natif** | **Oui** (sur mesure) | **Contrôle exact** (exécution `Open[t+1]`, frais, slippage, cash rémunéré, short) | **Très rapide** (`np.float32` contigus + `SubprocVecEnv`) | **Faible à moyen** (zéro dépendance cassée) |

### 1.2 Décision recommandée : Utiliser ou construire ?
* **Phase 1 recommandée (démarrage sécurisé en mono-actif) :** Utilisez **`Gym-Trading-Env`** (`MultiDatasetTradingEnv`) sur 1 action ou 1 ETF pour valider rapidement toute la chaîne (données $\to$ agent RL $\to$ baselines $\to$ évaluation multi-seeds) sans vous noyer dans la complexité du simplexe multi-actifs.
* **Phase 2 (portefeuille multi-actions, ex. 10 à 30 titres) :** **Écrivez votre propre `gymnasium.Env` en ~200 lignes de NumPy** (zéro appel Pandas dans `step()`, tableaux `np.float32` pré-extraits dans `__init__`, vérifié via `stable_baselines3.common.env_checker.check_env`). Utilisez **FinRL** uniquement comme référence bibliographique / baseline, et **VectorBT** pour calculer rapidement vos baselines classiques en post-traitement.

### 1.3 Les 6 pièges critiques d'un simulateur RL de trading
1. **Illusion d'exécution au prix de clôture (`Close[t]`) et gestion du gap overnight :** Observer des indicateurs calculés sur `Close[t]` et exécuter au même `Close[t]` crée un biais irréaliste. **Correction :** décider à la clôture $t$ et **exécuter à l'ouverture `Open[t+1]`** (ou appliquer un buffer de spread/slippage). **Point crucial souvent oublié :** entre `Close[t]` et `Open[t+1]`, le **gap de nuit** ($\text{Open}_{t+1} / \text{Close}_t - 1$) est encaissé par l'**ancienne position** $\mathbf{w}_{t-1}$, puis la nouvelle position $\mathbf{w}_t$ s'exécute à `Open[t+1]` et capte la variation jusqu'à `Open[t+2]` (ou `Close[t+1]`). Cette séquence doit être codée explicitement.
2. **Absence de coûts de transaction et de slippage :** Sans friction, l'agent apprend du *churning* (achat/vente quotidien sur du bruit) qui s'effondre dès qu'on ajoute 5 à 10 bps (0,05%–0,10%) de frais. Modélisez explicitement : $\text{Coût} = \text{Montant échangé} \times (c_{\text{commission}} + c_{\text{slippage}})$.
3. **Normalisation globale avant split :** Fit un `StandardScaler` sur toute la série historique fait fuiter la volatilité et les prix futurs dans l'entraînement.
4. **Boucles Pandas et `float64` dans `step()` :** Appeler `df.loc[t]` / `df.iloc[t]` à chaque step ralentit PPO/SAC d'un facteur 10× à 50×. Pré-extrayez des tenseurs `np.float32` contigus.
5. **Point de départ fixe d'épisode :** Toujours commencer à `t = window_size` pousse l'agent à mémoriser le régime macro initial. Randomisez l'indice de départ dans la fenêtre d'entraînement lors de `reset()`, tout en gardant un parcours déterministe complet en validation/test.
6. **Garde-fous comptables :** Vérifiez $V_t = \text{cash}_t + \sum_i h_{i,t} p_{i,t} \ge 0$ à chaque step et terminez l'épisode en cas de faillite ($V_t \le 0$).

---

## 2. Quelles données utiliser ? (Marché, News, Macro & Pièges Data)

Un agent de trading performant combine généralement **3 familles de signaux** : les **séries de prix/volume (OHLCV)**, les **signaux textuels (news/sentiment)** et le **contexte macroéconomique / régime de marché**.

### 2.1 Données historiques Prix & Volume (OHLCV) gratuites / étudiantes

| Source | Tarif / Accès | Quotas & Limites vérifiées | Profondeur historique | Fréquence | Verdict pour un projet étudiant |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[Alpaca Markets API](https://docs.alpaca.markets/docs/about-market-data-api)** (`alpaca-py`) | Gratuit (*Basic*) | **200 req/min** (REST) | **Depuis 2016** (10 ans en 2026) | Journalier & Intraday (1m, 5m, 1h…) | **Meilleure API gratuite.** Officielle, ajustement splits/dividendes natif (`adjustment='all'`). *(Temps réel IEX uniquement ; SIP complet différé de 15 min, sans impact sur du training journalier).* |
| **[Tiingo](https://api.tiingo.com/documentation)** (*Starter*) | Gratuit (clé API) | ~**50 req/h**, **1 000 req/jour** *(plafond 500 symboles/mois à confirmer sur la page pricing officielle)* | **30+ ans** (actions US majeures) | Journalier (EOD) + IEX intraday | **Excellente alternative à `yfinance`** pour des données journalières longues et propres. |
| **[Stooq](https://stooq.com/)** | Gratuit (sans clé) | Limite de hits journalière si scraping intensif | Décennies (US, EU, Asie, indices) | Journalier CSV & archives **ZIP en masse** | Idéal pour télécharger un historique complet hors-ligne sans gérer des quotas API. |
| **`yfinance`** ([wiki](https://github.com/ranaroussi/yfinance)) | Gratuit (non officiel) | Anti-scraping dynamique (**HTTP 429 / `YFRateLimitError`**) | Décennies (actions survivantes) | Journalier complet ; Intraday : `1m` (7j/req sur 30j), `2m–90m` (60j), **`1h` (730j)** | **Fragile** (bloqué souvent sur Colab/cloud, exclut les entreprises radiées). Acceptable uniquement avec cache local Parquet + temporisation. |
| **[Massive (ex-Polygon.io)](https://massive.com/blog/polygon-is-now-massive)** (*Basic*) | Gratuit | **5 req/min** | **2 ans** seulement | Journalier (EOD) | Trop court (2 ans) et trop lent pour couvrir plusieurs régimes de marché. |
| **[Alpha Vantage](https://www.alphavantage.co/documentation)** | Gratuit | **25 req/jour** | **100 derniers points seulement** en gratuit (`outputsize=full` réservé au premium) | Journalier / Intraday | **Impraticable** pour l'entraînement historique en plan gratuit. |
| **[WRDS](https://wrds-www.wharton.upenn.edu/)** (CRSP/Compustat) | Gratuit **si licence universitaire** | Requêtes SQL / Python `wrds` | Depuis **1926** (CRSP) | Journalier / Mensuel / Tick | **Standard académique sans biais de survie.** Vérifiez immédiatement si votre école/université y a accès ! |

### 2.2 Données News, Sentiment, Macroéconomie & Fondamentaux

#### A. Datasets académiques ouverts (prix + texte déjà alignés)
* **[FNSPID](https://arxiv.org/abs/2402.06698) (*Financial News and Stock Price Integration Dataset*, KDD 2024)** — [GitHub](https://github.com/Zdong104/FNSPID_Financial_News_Dataset) | [Hugging Face](https://huggingface.co/datasets/Zihan1004/FNSPID) : **29,7 millions** d'enregistrements de prix et **15,7 millions** d'articles financiers alignés dans le temps sur **4 775 entreprises** de **1999 à 2023**. C'est de loin la meilleure ressource gratuite pour entraîner un agent multimodal prix + news sur longue période.
* **[Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank)** (Malo et al., 2014) : ~4 840 phrases financières annotées (`positive`/`neutral`/`negative`). Sert à fine-tuner/évaluer un classifieur de sentiment (pas de timestamps ni de tickers).
* **[FiQA 2018](https://sites.google.com/view/fiqa/home)** : ~1 111 à 1 173 titres/microblogs financiers notés en continu sur `[-1, 1]` (utile pour la régression de sentiment).
* **[StockNet](https://github.com/yumoxu/stocknet-dataset)** (Xu & Cohen, ACL 2018) : 88 actions × 2 ans (2014–2016) combinant prix Yahoo et tweets (`$TICKER`). Classique mais daté et court.

#### B. APIs gratuites de News, Macro et Fondamentaux
* **[Alpaca News API (Benzinga)](https://docs.alpaca.markets/docs/historical-news-data)** : **200 req/min** sur le plan gratuit, historique **depuis 2015** (couverture plus mince en 2015–2016), couplage natif avec Alpaca OHLCV.
* **[FRED API](https://fred.stlouisfed.org/)** (Réserve fédérale de St. Louis) : gratuit, ~**120 req/min**. Indispensable pour ajouter 3–4 variables macro de régime : taux directeur / sans risque (`FEDFUNDS` ou T-Bill `DGS3MO`), inflation (`CPIAUCSL`), volatilité (`VIXCLS`), pente de la courbe des taux (`T10Y2Y`).
* **[SEC EDGAR API](https://www.sec.gov/edgar/sec-api-documentation)** (`https://data.sec.gov`) : gratuit, politique *fair access* **10 req/sec** (en-tête `User-Agent` avec nom + email obligatoire sous peine d'erreur HTTP 403). Donne accès aux rapports officiels 10-K, 10-Q et événements 8-K.
* **Limites à connaître :** **Finnhub** gratuit (60 req/min) est limité à **1 an** d'historique de news ; **Marketaux** gratuit est limité à **100 req/jour × 3 articles** (trop faible pour l'entraînement historique).

#### C. Transformer les news en features RL (NLP)
1. **Baseline recommandée : [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert)** (ou [`deberta-v3-ft-financial-news-sentiment-analysis`](https://huggingface.co/mrm8488/deberta-v3-ft-financial-news-sentiment-analysis)). Rapide sur un GPU Colab T4 ; calcule un score de polarité $s_k = P(\text{pos}) - P(\text{neg}) \in [-1, 1]$ par article.
2. **Piste exploratoire récente (LLM + RL) :** **[FinRL-DeepSeek](https://arxiv.org/abs/2502.07393)** (Benhenda, fév. 2025) combine **FNSPID** + LLM (DeepSeek/Qwen/Llama) pour extraire des scores de recommandation et de risque injectés dans un PPO sensible au risque (`CPPO`). *À citer comme piste exploratoire et non comme SOTA établi :* prépublication à auteur unique aux gains modestes/instables (PPO seul obtient parfois un meilleur Information Ratio, et l'approche ne bat pas systématiquement le Nasdaq-100). **Attention :** n'appelez **jamais** un LLM ou FinBERT dans `env.step()` ; pré-calculez les scores hors-ligne en Parquet et méfiez-vous de la **fuite de pré-entraînement** si un LLM récent évalue des news antérieures à sa date de coupure.

### 2.3 Pièges de Data Engineering à éviter absolument
* **Biais de survie (*Survivorship Bias*) :** Prendre la composition actuelle du S&P 500 sur 2015–2026 exclut les entreprises en faillite ou sorties de l'indice, ce qui gonfle artificiellement les rendements. *Mitigations gratuites :* consulter les historiques de composition [`fja05680/sp500`](https://github.com/fja05680/sp500) (sachant que `yfinance` ne fournit pas les titres radiés), utiliser **WRDS** si disponible, ou travailler sur un **panier d'ETFs liquides sectoriels/multi-actifs** (`SPY`, `QQQ`, `XLK`, `XLF`, `XLE`, `XLV`, `TLT`, `GLD`) qui neutralisent structurellement le biais de survie individuel.
* **Fuite de timestamp sur les news (*After-Hours Leakage*) :** Une annonce de résultats publiée à **16h30 ET** (après la clôture US de 16h00 ET) ne doit **jamais** être jointe à la bougie du jour $t$. Convertissez tous les timestamps en `America/New_York` et décalez toute news publiée après 15h45–16h00 ET (ou le week-end) au **jour de bourse suivant ($t+1$)**.
* **Corporate Actions (Splits & Dividendes) :** Ne mélangez jamais `Open/High/Low` bruts avec `Adj Close`. Appliquez le ratio $r_t = \text{AdjClose}_t / \text{Close}_t$ à `O, H, L, C` (et $1/r_t$ au volume), ou demandez des séries intégralement ajustées (`adjustment='all'` sur Alpaca, `auto_adjust=True` sur `yfinance`).
* **Librairies d'indicateurs techniques (2025–2026) :** Préférez **[TA-Lib](https://ta-lib.org/)**, **[`ta`](https://github.com/bukosabino/ta)**, ou ~30 lignes de `pandas`/`numpy` vectorisés pour 6 à 10 indicateurs orthogonaux. **Évitez `pandas-ta`** : la version `0.3.14b0` plante sous NumPy 2 (`from numpy import NaN`), les versions `0.4.x` (`0.4.71b0`) imposent Python $\ge 3.12$, et le dépôt amont `twopirllc/pandas-ta` n'est plus accessible via l'API GitHub.

---

## 3. Formulation MDP : Actions, États et Fonction de Récompense

Les marchés financiers forment formellement un **POMDP** (*Partially Observable MDP*) : le carnet d'ordres global, les flux institutionnels et les régimes latents sont cachés. On le ramène à un MDP traitable en combinant une **fenêtre d'observation glissante de $T$ jours** (ou un état récurrent LSTM) **et l'état interne exact du portefeuille $\mathbf{p}_t$** (indispensable pour satisfaire la propriété de Markov dès qu'il y a des frais de transaction — [Jiang et al., 2017](https://arxiv.org/abs/1706.10059) ; [Liu et al., 2020](https://arxiv.org/abs/2011.09607)).

### 3.1 Quelles actions pour l'agent ?

| Espace d'actions | Définition mathématique | Algorithmes compatibles | Avantages | Limites / Pièges | Usage conseillé |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Discret signal** | $\{ \text{Vendre}, \text{Conserver}, \text{Acheter} \}$ | DQN, DDQN, PPO, A2C | Très simple, convergence rapide | Actions redondantes/invalides ; pas de gestion de taille de position | Prototype Jour 1 (1 action) |
| **Discret position cible** | $\{-1, -0.5, 0, +0.5, +1\}$ ou $\{0, 0.25, 0.5, 0.75, 1\}$ | DQN, PPO, `MaskablePPO` | L'env calcule le delta ; gère le sizing progressif sans actions impossibles | Ne passe pas à l'échelle sur $N$ actions ($K^N$ explose) | **Meilleur choix mono-action (Phase 1)** |
| **Multi-Discret factorisé** | `MultiDiscrete([K]*N)` | PPO, A2C | Linéaire $O(KN)$ | Les têtes indépendantes ne respectent pas le budget cash commun | Peu recommandé |
| **Continu delta d'actions (`hmax`)** ([FinRL](https://arxiv.org/abs/2011.09607)) | $\Delta \mathbf{h}_t = \lfloor \mathbf{a}_t \cdot h_{\max} \rfloor$, $\mathbf{a}_t \in [-1, 1]^N$ | PPO, A2C, TD3, SAC | Standard dans les tutoriels FinRL | **Biais d'échelle de prix** (100 actions à 500$ $\neq$ 100 actions à 20$) ; ordre de priorité d'achat biaisé si cash insuffisant | Reproduction de benchmarks FinRL (préférer un `hmax` en % du portefeuille) |
| **Continu poids cibles sur le simplexe $\Delta^N$** ([EIIE](https://arxiv.org/abs/1706.10059)) | $\mathbf{w}_t = (w_{0,t}, \dots, w_{N,t})^\top \ge 0,\; \sum_{i=0}^N w_{i,t} = 1$ ($w_0$ = cash) | PPO (Softmax avec bornes larges / Dirichlet custom), SAC, TD3 | **Contrainte budgétaire exacte par construction** ; naturel pour la gestion de portefeuille | Nécessite de suivre le **drift** des poids $\mathbf{w}'_t$ et attention aux bornes `Box` dans SB3 (voir ci-dessous) | **Meilleur choix multi-actions (Phase 2, $N = 5$ à $30$)** |

**Formule essentielle du *drift* en gestion de portefeuille ([Jiang et al., 2017](https://arxiv.org/abs/1706.10059)) :**
Entre $t-1$ et $t$, les rendements relatifs $\mathbf{y}_t = (1 + r_{f,t},\; p_{1,t}/p_{1,t-1}, \dots, p_{N,t}/p_{N,t-1})^\top$ (où $r_{f,t}$ est le taux sans risque journalier du cash) font dériver les poids du portefeuille vers :
$$\mathbf{w}'_t = \frac{\mathbf{y}_t \odot \mathbf{w}_{t-1}}{\mathbf{y}_t^\top \mathbf{w}_{t-1}}$$
Les frais de transaction s'appliquent sur $\|\mathbf{w}_t - \mathbf{w}'_t\|_1$ (et non $\|\mathbf{w}_t - \mathbf{w}_{t-1}\|_1$) :
$$V_t = V_{t-1} \cdot \mu_t \cdot (\mathbf{y}_t^\top \mathbf{w}_{t-1}), \qquad \mu_t \approx 1 - c \sum_{i=1}^N |w_{i,t} - w'_{i,t}|$$
*(Note : cette expression de $\mu_t$ est l'approximation au 1er ordre du facteur restant ; la valeur exacte se calcule par l'itération de point fixe des éq. 14–15 de Jiang et al.)*

> **Piège technique du simplexe dans Stable-Baselines3 :** SB3 n'implémente pas de distribution Dirichlet native. Avec un espace `Box`, `PPO` utilise une `DiagGaussianDistribution` tronquée aux bornes avant transmission à l'environnement. Si l'action est dans `Box(-1, 1)` puis passée directement dans un `softmax(action)`, le poids maximal d'un actif est artificiellement plafonné (**~0,71** pour 4 composantes cash+3 actifs, **~0,20** pour 31 composantes !). **Correction recommandée :** gardez l'espace normalisé `Box(-1.0, 1.0)` (recommandé par `check_env` de SB3) et appliquez une **température dans l'environnement** (`softmax(action / tau)` avec $\tau \approx 0{,}2$, soit `5 * action`), ou utilisez `SAC` / une politique Dirichlet custom.

*Gestion des actions invalides :* pour un espace discret, utilisez l'**Action Masking** (`MaskablePPO` dans `sb3-contrib`) plutôt que des pénalités arbitraires qui paralysent l'agent en cash.

### 3.2 Quelles données dans l'état (Observation Space) ?

**Règle d'or : ne donnez jamais les prix bruts $P_t$ au réseau.** Les prix d'actions sont non-stationnaires ($I(1)$) : un modèle entraîné sur AAPL entre 40$ et 120$ reçoit des entrées hors-distribution à 220$.

Construisez un vecteur d'état composé de **4 blocs normalisés et invariants d'échelle** :
1. **État du portefeuille (en ratios sans dimension) :** part de cash $w_{0,t}$, poids dérivés actuels $\mathbf{w}'_t$, PnL latent en %, drawdown courant $\text{DD}_t = (V_t - V_{\max, t}) / V_{\max, t} \in (-1, 0]$.
2. **Features de marché stationnaires (6–10 par actif, pas 50 !) :**
   * Log-rendements multi-horizons : $\ln(C_t / C_{t-k})$ pour $k \in \{1, 5, 20\}$.
   * Géométrie de bougie : gap overnight $\ln(O_t/C_{t-1})$, range $\ln(H_t/L_t)$.
   * Volume relatif : $\ln\big((\text{Vol}_t + 1) / (\text{SMA}_{20}(\text{Vol})_t + 1)\big)$.
   * Volatilité : écart-type glissant 20j et $\text{ATR}_{14} / C_t$.
   * Momentum / retour à la moyenne **normalisés** : $(\text{RSI}_{14} - 50)/50$, $\text{MACD}_t / C_t$, Bollinger `%B`, $\text{ADX}_{14}/100$.
3. **Régime de marché / Macro :** $\ln(\text{VIX}_t / 20)$, variation du VIX sur 5j, pente des taux (`T10Y2Y`), taux sans risque (`DGS3MO` / `FEDFUNDS`), et éventuellement une **adaptation causale** de l'**Indice de Turbulence de [Kritzman & Li (2010)](https://www.tandfonline.com/doi/abs/10.2469/faj.v66.n5.3)** : $d_t = (\mathbf{y}_t - \boldsymbol{\mu}_t)^\top \boldsymbol{\Sigma}_t^{-1} (\mathbf{y}_t - \boldsymbol{\mu}_t)$, où $\boldsymbol{\mu}_t$ et $\boldsymbol{\Sigma}_t$ sont estimés strictement sur une fenêtre glissante passée (252 jours) — *l'article d'origine les estime sur tout l'historique, ce qui provoquerait une fuite temporelle en RL*.
4. **Sentiment / News (pré-calculé hors-ligne via FinBERT) :**
   * Score de sentiment à décroissance exponentielle : $\tilde{s}_t = \alpha s_t + (1-\alpha)\tilde{s}_{t-1}$ si $n_t > 0$, sinon $\lambda \tilde{s}_{t-1}$ (demi-vie 1 à 5 jours).
   * Indicateur de volume de news $\ln(1 + n_t)$ et indicateur binaire `has_news_today` (indispensable pour distinguer « aucune news » de « 15 news neutres »).
   * *Note sur les embeddings 768-d :* évitez de passer les 768 dimensions brutes de FinBERT ; des features scalaires compactes (`decayed_sentiment`, `sentiment_std`, `log_news_count`, momentum du sentiment) généralisent mieux hors-échantillon (sinon, limitez à une PCA 8–16 composantes fittée **uniquement sur le train**).

**Normalisation sans fuite & piège `VecNormalize` :**
* Appliquez un **z-score glissant causal** sur $W \in [20, 60]$ jours, clippé dans $[-4, 4]$, ou la **différenciation fractionnaire** ([López de Prado, 2018](https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086)) pour préserver la mémoire de tendance.
* Si vous utilisez [`VecNormalize`](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html#vecnormalize) de Stable-Baselines3 sur une observation `Dict`, passez explicitement `norm_obs_keys=[...]` et figez les statistiques en évaluation (`eval_env.training = False`, `eval_env.norm_reward = False`). Le plus propre reste de normaliser de façon causale dans l'environnement et d'utiliser `VecNormalize(env, norm_obs=False, norm_reward=True)` uniquement pour stabiliser les gradients.

### 3.3 Que cherche-t-il à optimiser ? (Fonctions de récompense)

> **Prise en compte du taux sans risque $r_{f,t}$ :** Entre 2022 et 2026, le cash (bons du Trésor US) rapportait **4 à 5 %/an**. Rémunérer la poche cash au taux sans risque $r_{f,t}$ (ou raisonner en excès de rendement $R_t - r_{f,t}$) rend le backtest réaliste, évite de fausser le Sharpe Ratio et modifie directement la dynamique du « collapse en cash ».

| Fonction de récompense | Formule (avec $V_t$ **net de frais et slippage**) | Additive ? | Sensible au risque ? | Intérêt & Précautions |
| :--- | :--- | :---: | :---: | :--- |
| **PnL brut** | $\beta(V_t - V_{t-1})$ | Oui | Non | **Déconseillé** : dépend de l'échelle du capital et ignore totalement le risque. |
| **Rendement simple** ([TDQN](https://arxiv.org/abs/2004.06627)) | $R_t = \frac{V_t - V_{t-1}}{V_{t-1}}$ | Non | Non | Asymétrique (+100% puis −50% donne somme +0,5 pour 0% de gain). |
| **Log-rendement** ([EIIE](https://arxiv.org/abs/1706.10059)) | $r_t = \ln(V_t / V_{t-1})$ | **Oui** | Modérée (utilité log) | **Meilleur point de départ :** $\sum r_t = \ln(V_T/V_0)$, pénalise naturellement les grosses pertes. |
| **Excès de log-rendement vs Benchmark** | $r_t = \ln(V_t/V_{t-1}) - \ln(B_t/B_{t-1})$ | **Oui** | Relative | Empêche le collapse 100% cash en marché haussier. *Nuance :* ne neutralise le beta que si $\beta \approx 1$ et peut pousser l'agent à coller à l'indice (*closet indexing*). |
| **Log-rendement − Drawdown incrémental** | $r_t = \ln(V_t/V_{t-1}) - \lambda_{\text{dd}} \max(0,\; \text{DD}_{t-1} - \text{DD}_t)$ *(avec $\text{DD}_t \in (-1, 0]$)* | Approx. | **Oui (risque de perte)** | Pénalise **uniquement le creusement** du drawdown (ex. $-5\% \to -10\% \implies \text{DD}_{t-1}-\text{DD}_t = +0{,}05 > 0$), pas la phase de remontée. |
| **Differential Sharpe Ratio (`DiffSR`)** ([Moody et al., 1998](https://www.cs.utexas.edu/~shivaram/readings/b2hd-MoodySaffell2001.html) ; [Moody & Saffell, 2001](https://ieeexplore.ieee.org/document/935097)) | $D_t = \frac{B_{t-1}\Delta A_t - \frac{1}{2}A_{t-1}\Delta B_t}{(B_{t-1} - A_{t-1}^2)^{3/2}}$ | Approx. | **Oui (volatilité totale)** | Exige un warm-up (~20 steps), un plancher $\epsilon$ au dénominateur et un clipping $[-5, 5]$. Pénalise aussi la volatilité haussière. |
| **Differential Downside Deviation Ratio (`DDR`, proche du Sortino)** ([Moody & Saffell, 2001](https://ieeexplore.ieee.org/document/935097)) | Même principe sur la semi-variance négative $\min(R_t, 0)^2$ | Approx. | **Oui (baisse seule)** | Supérieur au `DiffSR` sur marchés asymétriques ; mêmes garde-fous numériques requis. |

#### Les 4 principaux cas de *Reward Hacking* et leurs correctifs
1. **Collapse « 100% Cash / Ne rien faire » :** Avec frais + pénalité de risque, ne rien faire semble sûr. *Correctif :* rémunérer le cash à $r_{f,t}$ et évaluer en excès de rendement par rapport au benchmark ou à $r_{f,t}$, garder une entropie active dans PPO/SAC, et monter progressivement les frais (*curriculum*).
2. **Sur-trading (*Churning*) :** Oublier d'inclure $\mathbf{w}'_t$ dans l'état ou sous-estimer les frais. *Correctif :* déduire 5–15 bps réels dans $V_t$, inclure les poids actuels dans l'état, et ajouter éventuellement une zone morte (*deadband* : ignorer les variations de poids $< 2\%$).
3. **Dégénérescence « Toujours 100% Long » :** Sur une période haussière, acheter une fois et ne plus bouger est quasi-optimal. *Correctif :* entraîner/valider sur des régimes variés (incluant 2020 et 2022) et comparer systématiquement à *Buy-and-Hold*.
4. **Risque de queue ignoré (« ramasser des centimes devant un rouleau compresseur ») :** Un agent pur rendement prend un levier/une concentration extrême. *Correctif :* log-rendement + pénalité de drawdown incrémental ou `DDR` + VIX/Turbulence dans l'état.

---

## 4. Algorithmes RL, Architecture Réseau & Approche Hybride

### 4.1 Quel algorithme RL choisir ?

| Algorithme | Espace d'actions | Type | Stabilité sur données financières bruitées | Implémentation | Recommandation |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **PPO** | Discret & Continu | On-policy | **Très élevée** (clipping trust-region) | `stable_baselines3.PPO` | **Baseline principale n°1** (mono et multi-actions). |
| **RecurrentPPO** | Discret & Continu | On-policy + LSTM | **Élevée** (mémoire de régime POMDP) | `sb3_contrib.RecurrentPPO` | **Upgrade directe** si l'agent doit suivre des régimes sur longue durée *(attention : gérer `lstm_states` et `episode_starts` en eval)*. |
| **A2C** | Discret & Continu | On-policy | **Élevée** (rapide en vectorisé) | `stable_baselines3.A2C` | Très compétitif en Sharpe/Sortino multi-actifs ; idéal dans un ensemble avec PPO. |
| **SAC / TD3** | Continu | Off-policy (replay buffer) | **Moyenne** (le replay buffer peut sur-apprendre d'anciens régimes) | `stable_baselines3.SAC` / `TD3` | Intéressant pour l'allocation continue (TD3 remplace avantageusement DDPG ; SAC gère bien les actions bornées), demande un réglage soigneux du buffer et du scaling de récompense. |
| **DQN / Double DQN** | Discret seul | Off-policy | **Faible à moyenne** (forts drawdowns en marchés latéraux/baissiers) | `stable_baselines3.DQN` | Acceptable uniquement en baseline mono-action discrète ; **inutilisable en multi-actions**. |

* **Stratégie d'Ensemble ([Yang et al., ACM ICAIF '20](https://openfin.engineering.columbia.edu/sites/default/files/content/publications/ensemble.pdf)) :** Aucun algorithme ne domine tous les régimes. Dans l'article d'origine, sélectionner chaque trimestre le meilleur agent parmi **PPO, A2C et DDPG** selon le Sharpe sur validation glissante surpasse chaque agent pris isolément, le Dow 30 et le portefeuille à variance minimale *(dans une implémentation moderne, on peut remplacer DDPG par TD3 ou SAC)*.
* **Offline RL (CQL/IQL), Decision Transformers ([Yun, 2024](https://arxiv.org/abs/2411.17900)) & Agents LLM purs ([FinMem](https://arxiv.org/abs/2311.13743)) :** Intéressants en veille bibliographique, mais **non recommandés comme cœur d'un projet étudiant** (étalonnage délicat du *Return-to-Go*, coût API, et risque majeur de fuite de données pré-entraînées sur les dates historiques pour les LLMs).

### 4.2 Quelle architecture de réseau de neurones ?

Le rapport signal/bruit en finance est très faible (~2 500 jours de bourse en 10 ans). **Un réseau sur-paramétré mémorise le bruit historique au lieu de généraliser.**

1. **MLP compact (Baseline obligatoire — souvent redoutable) :** `Input -> 128 -> LayerNorm -> Tanh -> 128 -> LayerNorm -> Tanh` avec réseaux Actor (`pi`) et Critic (`vf`) séparés (`share_features_extractor=False` stabilise souvent l'entraînement en finance). Suffisant si les features journalières résument déjà plusieurs horizons (1j, 5j, 20j).
2. **1D-CNN causal dilaté / TCN (Meilleur encodeur temporel par défaut) :** Convolutions 1D **causales** (padding à gauche uniquement) et dilatées (noyaux de taille 3, dilations `1, 2, 4`) sur une fenêtre `(L=20..60, F)`, suivies de l'**extraction du dernier pas de temps `[:, :, -1]`** *(évitez `AdaptiveAvgPool1d(1)` qui écrase l'ordre temporel et donne le même poids au jour $t-L$ qu'au jour $t$)*.
3. **GRU / LSTM :** Le GRU égale souvent le LSTM sur données journalières avec ~25% de paramètres en moins. Préférez `RecurrentPPO` si vous voulez une mémoire continue sur tout l'épisode.
4. **Multi-actions : EIIE CNN ([Jiang et al., 2017](https://arxiv.org/abs/1706.10059)) & Cross-Asset Attention / GAT ([AlphaStock](https://arxiv.org/abs/1908.02646), DeepTrader) :**
   * **EIIE** applique le **même** petit encodeur 1D-CNN à chaque action indépendamment (poids partagés $\implies$ nombre de paramètres indépendant du nombre d'actions $M$), puis concatène les poids précédents $\mathbf{w}'_t$ avant la couche Softmax finale.
   * **Extension avancée :** insérer une couche légère de *Multi-Head Self-Attention* (ou GAT) entre les embeddings des $M$ actions pour capter les corrélations sectorielles.
5. **Fusion multimodale (Séries temporelles + News FinBERT) :**
   * *MVP :* **Late Fusion** (concaténation + `LayerNorm`).
   * *Meilleure architecture réelle (Phase 3) :* **Gated Multimodal Fusion (GMU)** — une porte sigmoïde apprise pondère dynamiquement l'apport des news selon qu'il y ait ou non une actualité pertinente ce jour-là.

```mermaid
flowchart LR
    M["Séries Marché (L × F_mkt)"] --> CNN["Encodeur 1D-CNN Causal Dilaté (dernier pas t)"]
    N["News FinBERT pré-calculées + has_news"] --> NNet["Projection Linéaire + LayerNorm"]
    CNN --> H1["h_mkt (64d)"]
    NNet --> H2["h_news (64d)"]
    H1 --> Gate["Gated Fusion: g = σ(W[h_mkt; h_news])"]
    H2 --> Gate
    Gate --> Fused["h_fused = g·h_news + (1−g)·h_mkt"]
    P["portfolio_macro (cash, w'_t, PnL, DD, VIX, taux)"] --> Concat["Concat + LayerNorm + Tanh"]
    Fused --> Concat
    Concat --> Actor["Actor Head (π) → Actions / Logits Δ^N"]
    Concat --> Critic["Critic Head (V) → Valeur d'état"]
```

#### Implémentation directe dans PyTorch + Stable-Baselines3 ([docs officielles](https://stable-baselines3.readthedocs.io/en/master/guide/custom_policy.html))

```python
import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class CausalConv1d(nn.Module):
    """Convolution 1D strictement causale (padding à gauche uniquement)."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))

class MultimodalTradingExtractor(BaseFeaturesExtractor):
    """Observation Dict: 'market' (L, F_mkt), 'news' (F_txt,), 'portfolio_macro' (F_pm,)."""
    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        _, f_mkt = observation_space["market"].shape
        f_txt = observation_space["news"].shape[0]
        f_pm = observation_space["portfolio_macro"].shape[0]

        self.market_conv = nn.Sequential(
            CausalConv1d(f_mkt, 32, kernel_size=3, dilation=1),
            nn.GELU(),
            CausalConv1d(32, 64, kernel_size=3, dilation=2),
            nn.GELU(),
        )
        self.market_proj = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.Tanh())
        self.news_net = nn.Sequential(nn.Linear(f_txt, 64), nn.LayerNorm(64), nn.Tanh())
        self.gate = nn.Sequential(nn.Linear(128, 64), nn.Sigmoid())
        self.fusion = nn.Sequential(
            nn.Linear(64 + f_pm, features_dim),
            nn.LayerNorm(features_dim),
            nn.Tanh(),
        )

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        # Extrait le dernier pas de temps ([:, :, -1]) pour préserver l'ordre temporel
        mkt_seq = self.market_conv(obs["market"].transpose(1, 2))
        h_mkt = self.market_proj(mkt_seq[:, :, -1])
        h_txt = self.news_net(obs["news"])
        g = self.gate(torch.cat([h_mkt, h_txt], dim=-1))
        h_fused = g * h_txt + (1.0 - g) * h_mkt
        return self.fusion(torch.cat([h_fused, obs["portfolio_macro"]], dim=-1))

model = PPO(
    "MultiInputPolicy",
    env,
    policy_kwargs=dict(
        features_extractor_class=MultimodalTradingExtractor,
        features_extractor_kwargs=dict(features_dim=128),
        net_arch=dict(pi=[64, 64], vf=[64, 64]),
        share_features_extractor=False,
    ),
    learning_rate=3e-4,
    n_steps=2048,
)
```

### 4.3 « Prédire l'avenir » + RL : Pourquoi l'approche Hybride (Supervisé + RL) est redoutable
Le sujet mentionne explicitement : *« prix de l'action des années précédentes pour prédire l'avenir »*.
* **Pourquoi la prédiction pure supervisée échoue en trading :** Minimiser la RMSE traite une erreur de +0,05% comme un krach de −4%, ignore les frais de transaction et s'effondre vers $\hat{r} \approx 0$ sur des marchés bruités.
* **Pourquoi le RL pur *end-to-end* peine :** Une récompense scalaire bruitée fournit un signal de gradient trop faible pour apprendre à la fois la prévision temporelle et la gestion du risque depuis zéro.
* **La solution Hybride en 2 étapes :**
  1. **Étape 1 (Modèle supervisé — LightGBM, LSTM ou PatchTST) :** Prédit des signaux multi-horizons bien mieux calibrés que le prix brut : **volatilité future $\hat{\sigma}_{t+5}$** (très prévisible !), rendement espéré $\hat{\mu}_{t+5}$ et probabilité de régime baissier.
  2. **Étape 2 (Agent RL — PPO/SAC) :** Reçoit ces prévisions + l'état du portefeuille + les coûts de transaction pour décider **quand trader, combien allouer et comment limiter le drawdown**.
  * **Règle anti-fuite obligatoire :** Les prévisions de l'Étape 1 injectées dans l'environnement d'entraînement du RL doivent être **strictement hors-échantillon (prédictions OOF en fenêtre expansive)** — jamais des prédictions *in-sample* du modèle supervisé, sinon l'agent RL sur-fait confiance à un oracle artificiel et échoue en test.

---

## 5. Évaluation rigoureuse & lutte contre l'overfitting

### 5.1 Protocoles de validation temporelle
Un *Random K-Fold* est **strictement interdit** en finance (fuite temporelle et autocorrélation). Un unique split sur une année haussière (ex. 2023–2024) est tout aussi trompeur.
1. **Minimum obligatoire — Split chronologique multi-régimes :**
   * **Train :** 2010–2018 (expansion + corrections 2015–16 et T4 2018)
   * **Validation (sélection d'hyperparamètres & early stopping via `EvalCallback`) :** 2019–2021 (inclut le **krach COVID 2020** + rebond)
   * **Test final (touché UNE SEULE FOIS) :** **2022–2026** (inclut le **bear market 2022 / hausse des taux** + reprise 2023–2026)
2. **Standard avancé — Walk-Forward (fenêtre expansive ou glissante) :** Ré-entraîner et tester séquentiellement année par année (ex. Train 2012–2018 $\to$ Test 2019, …, Train 2012–2024 $\to$ Test 2025).
3. **Standard quantitatif (bonus forte valeur ajoutée) — Purged K-Fold / CPCV & Deflated Sharpe Ratio (`DSR`) :** *Purging* et *embargo* ([López de Prado, 2018](https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086)) + **Deflated Sharpe Ratio (`DSR`)** ([Bailey & López de Prado, 2014](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551)), qui corrige le Sharpe du nombre d'essais/hyperparamètres testés et de la non-normalité des rendements *(à ne pas confondre avec le `DiffSR` de Moody)*.

### 5.2 Métriques, Baselines obligatoires & Protocole multi-seeds
Toutes les métriques doivent être calculées **nettes de frais de transaction réalistes (5 à 10 bps par ordre)** et en intégrant le **taux sans risque $r_f$** :
* **Métriques clés :** Rendement cumulé, **CAGR**, Volatilité annualisée, **Sharpe Ratio** (en excès de $r_f$), **Sortino Ratio**, **Maximum Drawdown (MDD)**, **Calmar Ratio** ($\text{CAGR}/|\text{MDD}|$), **Turnover annualisé**, Win Rate / Profit Factor.
* **Les 6 baselines indispensables :** (1) **Buy-and-Hold**, (2) **Equal-Weight rebalancé ($1/N$)**, (3) **Indice marché (SPY / QQQ)**, (4) **Markowitz / Minimum-Variance** (covariance avec shrinkage Ledoit-Wolf), (5) **Heuristique technique** (croisement SMA 20/60 ou Momentum 12-1), (6) **Politique aléatoire** (sanity check du simulateur).
* **Reproductibilité & variance des seeds :** Comme démontré par [Henderson et al. (AAAI 2018)](https://arxiv.org/abs/1709.06560) et [Agarwal et al. (NeurIPS 2021, `rliable`)](https://arxiv.org/abs/2108.13264), une seule seed en RL n'a aucune valeur statistique. Lancez **au minimum 5 seeds indépendantes** par modèle, rapportez la **médiane / IQM et l'écart-type**, et ajoutez un **test de sensibilité aux frais** (0, 5, 10, 25 bps).

---

## 6. Feuille de route & organisation pour un projet de groupe (4 rôles)

| Rôle dans le groupe | Responsabilités concrètes | Livrables |
| :--- | :--- | :--- |
| **1. Data & NLP Engineer** | Pipeline Alpaca/Tiingo + FRED (dont $r_f$) + FNSPID ; alignement temporel (timezone ET) ; features stationnaires ; pré-calcul FinBERT hors-ligne en Parquet. | Dataset propre versionné + audit anti-fuite. |
| **2. Env & Backtest Engineer** | Phase 1 : `Gym-Trading-Env` (mono-actif) ; Phase 2 : `gymnasium.Env` custom NumPy (exécution `Open[t+1]` avec gap overnight, frais/slippage, cash rémunéré à $r_f$, drift des poids) + `check_env`. | Simulateur rapide validé + 6 baselines VectorBT/NumPy. |
| **3. RL & Deep Learning Engineer** | Entraînement SB3 (`PPO`, `A2C`, `RecurrentPPO`, `SAC`), ablations MLP vs 1D-CNN causal/EIIE vs Gated Multimodal Fusion, et option hybride LightGBM OOF + PPO. | Modèles entraînés (5 seeds) + suivi W&B/MLflow. |
| **4. Quant Evaluation & Risk Lead** | Split multi-régimes 2010–2026 / Walk-Forward, calcul Sharpe (avec $r_f$)/Sortino/Calmar/MDD/Turnover, sensibilité aux frais (0–25 bps), visualisations & rapport final. | Tableaux comparatifs, courbes d'équité/drawdown, analyse d'erreurs. |

**Progression recommandée en 3 phases (optimisée pour minimiser le risque projet) :**
* **Phase 1 (MVP mono-actif ultra-propre) :** 1 action ou 1 ETF liquide (2010–2026) $\to$ `Gym-Trading-Env` + actions discrètes position-cible `{-1, -0.5, 0, 0.5, 1}` + `PPO` MLP + log-return net de 10 bps + baselines + 5 seeds.
* **Phase 2 (Portefeuille multi-actifs & cœur scientifique) :** 10–15 ETFs liquides ou Dow 30 $\to$ Env custom NumPy (simplexe $\Delta^N$ avec `Box(-1, 1)` + `softmax(action / tau)` ou `SAC`) + ablation des récompenses (Log-return vs Excess-return vs Drawdown incrémental vs `DiffSR`/`DDR`) + **MLP vs 1D-CNN causal vs `RecurrentPPO`** + **Hybride LightGBM OOF $\to$ PPO**.
* **Phase 3 (Différenciation — en choisir UNE) :** (A) Intégration **News FNSPID + FinBERT** avec *Gated Multimodal Fusion*, ou (B) **Ensemble glissant PPO + A2C + DDPG/TD3**, ou (C) **Walk-Forward + CPCV / Deflated Sharpe Ratio (`DSR`)**.

---

## 7. Points ouverts, conflits de sources et limites

* **Benchmarks de vitesse contrôlés (steps/sec) :** Aucune comparaison empirique sur matériel identique entre FinRL, Gym-Trading-Env, TensorTrade et un `gymnasium.Env` NumPy pur n'a été exécutée ; le classement repose sur leur architecture interne vérifiée (`df.loc` Pandas / OMS Python vs tableaux `np.float32` contigus / Rust).
* **Quotas gratuits à confirmer avant téléchargement massif :**
  * **Tiingo :** 50 req/h et 1 000 req/j proviennent de sources secondaires ; le plafond de 500 symboles/mois reste à vérifier sur la page pricing officielle de Tiingo.
  * **Alpaca WebSocket gratuit (IEX) :** le plafond simultané de symboles varie selon l'endpoint/plan (le quota REST historique reste confirmé à 200 req/min).
  * **FRED (`120 req/min`), SEC EDGAR (`10 req/s`), Finnhub, Marketaux, Stooq :** limites rapportées d'après documentation/sources secondaires ; vérifiez les conditions exactes au moment de créer vos clés API.
  * **FiQA-SA :** taille citée entre 1 111 et 1 173 items selon le nettoyage de split utilisé.
* **Accès institutionnel WRDS :** Non vérifiable à distance — l'équipe doit vérifier auprès de son école/université si une licence WRDS (CRSP/Compustat) est disponible gratuitement.

---

## Références principales
1. Liu, X.-Y. et al. (2020/2022). *FinRL* ([arXiv:2011.09607](https://arxiv.org/abs/2011.09607)) & *FinRL-Meta* ([NeurIPS 2022](https://arxiv.org/abs/2211.03107)).
2. Yang, H. et al. (2020). *Deep Reinforcement Learning for Automated Stock Trading: An Ensemble Strategy*, ACM ICAIF '20 ([PDF Columbia](https://openfin.engineering.columbia.edu/sites/default/files/content/publications/ensemble.pdf)).
3. Jiang, Z., Xu, D., & Liang, J. (2017). *A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem* (EIIE) ([arXiv:1706.10059](https://arxiv.org/abs/1706.10059)).
4. Moody, J. et al. (1998) & Moody, J., & Saffell, M. (2001). *Learning to Trade via Direct Reinforcement* (`DiffSR` / `DDR`), IEEE TNN, 12(4) ([IEEE](https://ieeexplore.ieee.org/document/935097)).
5. Théate, T., & Ernst, D. (2021). *An Application of Deep Reinforcement Learning to Algorithmic Trading* (TDQN) ([arXiv:2004.06627](https://arxiv.org/abs/2004.06627)).
6. Dong, Z. et al. (2024). *FNSPID: A Comprehensive Financial News Dataset in Time Series*, KDD 2024 ([arXiv:2402.06698](https://arxiv.org/abs/2402.06698)).
7. Benhenda, M. (2025). *FinRL-DeepSeek: LLM-Infused Risk-Sensitive Reinforcement Learning for Trading Agents* ([arXiv:2502.07393](https://arxiv.org/abs/2502.07393)).
8. Sun, S., Wang, R., & An, B. (2023). *Reinforcement Learning for Quantitative Trading*, ACM TIST ([arXiv:2109.13851](https://arxiv.org/abs/2109.13851)).
9. Hambly, B., Xu, R., & Yang, H. (2023). *Recent Advances in Reinforcement Learning in Finance*, Mathematical Finance ([arXiv:2112.04553](https://arxiv.org/abs/2112.04553)).
10. Henderson, P. et al. (2018). *Deep Reinforcement Learning that Matters*, AAAI ([arXiv:1709.06560](https://arxiv.org/abs/1709.06560)) & Agarwal, R. et al. (2021). *Deep RL at the Edge of the Statistical Precipice*, NeurIPS ([arXiv:2108.13264](https://arxiv.org/abs/2108.13264)).
11. Bailey, D. H., & López de Prado, M. (2014). *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality*, JPM ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551)) & López de Prado, M. (2018). *Advances in Financial Machine Learning*, Wiley.
12. Kritzman, M., & Li, Y. (2010). *Skulls, Financial Turbulence, and Risk Management*, FAJ ([DOI](https://www.tandfonline.com/doi/abs/10.2469/faj.v66.n5.3)).
