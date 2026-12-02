"""Configuration de référence retenue à l'issue de l'Exp. 2 (sur la validation uniquement).
Les Exp. 3 à 6 partent de BASE et ne changent qu'un facteur à la fois."""

# Exp. 2 (val) : tau élevé + bande de non-trading + pénalité de turnover + faible std d'exploration
# suppriment le sur-trading (Sharpe 0.34 -> 1.17, turnover 166 -> 0.5 /an) ; la récompense ne change
# plus rien une fois le turnover contrôlé, on garde la plus simple (log). tau=5 fait à peine mieux
# (1.19, dans le bruit) mais ne laisse presque plus l'agent s'écarter de 1/N.
BASE = dict(algo="PPO", timesteps=200_000,
            env_kwargs=dict(reward="log", tau=2.0, trade_band=0.20, turnover_penalty=0.005),
            policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.0))


def variant(**changes):
    """BASE avec env_kwargs / policy_kwargs fusionnés (et non remplacés)."""
    cfg = {**BASE, **changes}
    for k in ("env_kwargs", "policy_kwargs"):
        cfg[k] = {**BASE.get(k, {}), **changes.get(k, {})}
    return cfg
