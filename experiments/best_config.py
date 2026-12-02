"""Configuration de référence retenue à l'issue de l'Exp. 2 (sur la validation uniquement).
Les Exp. 3 à 6 partent de BASE et ne changent qu'un facteur à la fois."""

BASE = dict(algo="PPO", timesteps=200_000, env_kwargs=dict(reward="log"), policy_kwargs=dict(net_arch=[64, 64]))


def variant(**changes):
    """BASE avec env_kwargs / policy_kwargs fusionnés (et non remplacés)."""
    cfg = {**BASE, **changes}
    for k in ("env_kwargs", "policy_kwargs"):
        cfg[k] = {**BASE.get(k, {}), **changes.get(k, {})}
    return cfg
