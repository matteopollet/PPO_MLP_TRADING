# Diagnostics statistiques et décomposition causale de BASE (post-hoc)

Analyse 100 % post-hoc des résultats `final_30seeds` (val 2019–2021, test 2022–2026) et `exp7_seeds/walkforward` (chaîné 2019–2026), avec évaluation dans le même `PortfolioTradingEnv` de deux baselines contrôles : **`10/11·(1/N) + 1/11·Cash` (mensuel)** et **`1/11 Buy&Hold` (drift libre)**.

## 1. Synthèse exécutive

- **Bornes structurelles (`Box(-1, 1)` + `softmax(a / 2.0)` sur 11 slots)** : chaque poids (cash inclus) est mathématiquement confiné dans **`[3.55 %, 21.37 %]`** (ratio max $e^{2/\tau} = 2.72$, exposition risquée contrainte à `[78.63 %, 96.45 %]`).
- **Décomposition causale sur le test (ensemble 30 seeds vs `1/N mensuel`)** : $\rho = 0.9994$, $R^2 = 0.9987$, $\beta_{1/N} = 0.907$ (très proche de $10/11 = 0.909$), $\alpha_{\text{ann}} = +0.20\,\%$/an ($t = 1.03$, $p = 0.304$).
- **Comparaison au contrôle `10/11·(1/N) + 1/11·Cash` (test)** : Tracking Error $= 0.42\,\%$/an, Information Ratio $= 0.48$, Memmel $z = 1.09$ ($p = 0.274$), Politis-Romano $p = 0.215$ (IC 95 % $\Delta\text{SR} = [-0.010, +0.046]$).
- **Différence de Sharpe vs `1/N mensuel` (test, ensemble 30 seeds)** : $\Delta\text{SR} = +0.016$, Memmel $z = 1.01$ ($p = 0.314$), Politis-Romano $p = 0.241$ (IC 95 % $[-0.012, +0.043]$), PSR($>0$) $= 0.885$. Sur les 30 seeds individuelles : seulement **1/30** (Memmel) et **2/30** (Politis-Romano) atteignent $p < 0,05$ vs `1/N`.
- **Walk-forward chaîné 2019–2026** (hors 7 pas inter-annuels) : $\rho = 0.9984$, $R^2 = 0.9967$, $\beta_{1/N} = 0.912$, Memmel vs `1/N` $z = 0.75$ ($p = 0.452$), Politis-Romano $p = 0.410$. Surtout, **`1/11 Buy&Hold`** atteint un Sharpe de **0.840** (MDD -24.6 %) contre **0.825** (MDD -25.7 %) pour l'agent.
- **Inactivité liée à `trade_band = 0.20`** (1 checkpoint(s) dans `final_30seeds`) : **98.70 %** des jours test ont `turnover == 0` (16.0 jours de trade sur 1232, cash moyen 8.89 %) ; **99.60 %** sur la validation (3.0 jours de trade sur 756).

## 2. Comparaison sur le test (2022–2026)

| strategy | Sharpe | CAGR | Max Drawdown | Turnover (ann.) | PSR (>0) | Memmel z vs 1/N | Memmel p vs 1/N | PR p vs 1/N | R2 vs 1/N | Beta vs 1/N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Momentum 12-1 top-3 | 0.567 | 0.131 | -0.175 | 6.461 | 0.893 | 0.152 | 0.879 | 0.892 | 0.689 | 1.090 |
| PPO-MLP (config retenue) (ensemble 30 seeds) | 0.543 | 0.103 | -0.160 | 0.460 | 0.885 | 1.008 | 0.314 | 0.241 | 0.999 | 0.907 |
| PPO-MLP (config retenue) (médiane 30 seeds) | 0.542 | 0.103 | -0.161 | 0.460 | 0.884 | 0.637 | 0.524 | 0.427 | 0.997 | 0.908 |
| 1/N mensuel | 0.526 | 0.106 | -0.178 | 0.543 | 0.878 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 10/11·(1/N) + 1/11·Cash (mensuel) | 0.525 | 0.101 | -0.162 | 0.495 | 0.877 | -0.903 | 0.367 | 0.172 | 1.000 | 0.908 |
| 1/11 Buy&Hold (drift libre) | 0.522 | 0.102 | -0.157 | 0.186 | 0.875 | -0.076 | 0.939 | 0.938 | 0.982 | 0.930 |
| Risk parity inverse-vol 60j | 0.445 | 0.091 | -0.173 | 1.075 | 0.837 | -1.385 | 0.166 | 0.156 | 0.983 | 0.910 |
| Buy&Hold SPY | 0.430 | 0.107 | -0.248 | 0.204 | 0.830 | -0.677 | 0.498 | 0.494 | 0.903 | 1.288 |
| Markowitz min-variance (Ledoit-Wolf) | 0.180 | 0.056 | -0.194 | 1.853 | 0.655 | -1.378 | 0.168 | 0.153 | 0.715 | 0.647 |
| 60/40 SPY/TLT | -0.022 | 0.031 | -0.269 | 0.424 | 0.481 | -2.623 | 0.009 | 0.003 | 0.798 | 0.876 |
| Aléatoire (moy. 20 seeds) | -1.292 | -0.119 | -0.473 | 217.695 | 0.003 | -17.653 | 0.000 | 0.000 | 0.955 | 0.933 |
| Cash | — | 0.042 | 0.000 | 0.000 | — | — | — | — | — | — |

## 3. Comparaison en walk-forward chaîné (2019–2026)

| strategy | Sharpe | CAGR | Max Drawdown | Turnover (ann.) | PSR (>0) | Memmel z vs 1/N | Memmel p vs 1/N | PR p vs 1/N | R2 vs 1/N | Beta vs 1/N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Momentum 12-1 top-3 | 0.856 | 0.176 | -0.234 | 7.163 | 0.991 | 0.203 | 0.839 | 0.841 | 0.631 | 0.924 |
| 1/11 Buy&Hold (drift libre) | 0.840 | 0.140 | -0.246 | 0.921 | 0.990 | 0.891 | 0.373 | 0.307 | 0.991 | 0.880 |
| Agent (médiane seeds) | 0.825 | 0.141 | -0.257 | 1.115 | 0.989 | 0.752 | 0.452 | 0.410 | 0.997 | 0.912 |
| 10/11·(1/N) + 1/11·Cash (mensuel) | 0.811 | 0.138 | -0.260 | 1.244 | 0.987 | 0.531 | 0.595 | 0.403 | 1.000 | 0.906 |
| 1/N mensuel | 0.810 | 0.148 | -0.285 | 1.367 | 0.987 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Risk parity inverse-vol 60j | 0.771 | 0.129 | -0.250 | 1.891 | 0.983 | -0.742 | 0.458 | 0.436 | 0.978 | 0.874 |
| Buy&Hold SPY | 0.741 | 0.166 | -0.337 | 1.014 | 0.980 | -0.725 | 0.468 | 0.461 | 0.932 | 1.252 |
| 60/40 SPY/TLT | 0.538 | 0.092 | -0.272 | 1.282 | 0.933 | -1.479 | 0.139 | 0.156 | 0.753 | 0.720 |
| Markowitz min-variance (Ledoit-Wolf) | 0.512 | 0.078 | -0.198 | 2.454 | 0.922 | -1.294 | 0.196 | 0.174 | 0.628 | 0.534 |
| Aléatoire (moy. 20 seeds) | -0.824 | -0.092 | -0.579 | 215.611 | 0.010 | -22.380 | 0.000 | 0.000 | 0.964 | 0.925 |
| Cash | — | 0.029 | 0.000 | 0.000 | — | — | — | — | — | — |

## 4. Décomposition sur la validation (2019–2021)

- Ensemble 30 seeds vs `1/N` : $\rho = 0.9993$, $R^2 = 0.9985$, $\beta = 0.924$, $\alpha_{\text{ann}} = +0.25\,\%$ ($p = 0.492$), Memmel $z = 0.65$ ($p = 0.516$), PR $p = 0.618$.
- Contrôles val : `10/11·(1/N) + 1/11·Cash (mensuel)` Sharpe **1.188** (MDD -26.0 %) ; `1/11 Buy&Hold (drift libre)` Sharpe **1.212** (MDD -25.5 %).
