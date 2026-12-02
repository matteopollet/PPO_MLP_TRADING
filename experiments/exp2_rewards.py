"""Exp. 2 : ablation des récompenses et du contrôle du turnover (PPO-MLP, val 2019-2021, 5 seeds).

Usage : python -m experiments.exp2_rewards
"""
from experiments.runner import run_configs

MLP = dict(net_arch=[64, 64])
CONFIGS = {
    # (a)-(d) formulations de récompense
    "log": dict(env_kwargs=dict(reward="log")),
    "log_dd": dict(env_kwargs=dict(reward="log_dd", dd_lambda=1.0)),
    "excess_1n": dict(env_kwargs=dict(reward="excess_1n")),
    "diffsr": dict(env_kwargs=dict(reward="diffsr")),
    # contrôle du sur-trading (récompense log)
    "log+penalty": dict(env_kwargs=dict(reward="log", turnover_penalty=0.005)),
    "log+band10": dict(env_kwargs=dict(reward="log", trade_band=0.10)),
    "log+tau1": dict(env_kwargs=dict(reward="log", tau=1.0)),
    "log+lowstd": dict(policy_kwargs=dict(**MLP, log_std_init=-1.0)),
    "log+all": dict(env_kwargs=dict(reward="log", tau=1.0, trade_band=0.10, turnover_penalty=0.005),
                    policy_kwargs=dict(**MLP, log_std_init=-1.0)),
}


# Tour 2 : le tour 1 montre que tau (+ bande, pénalité, faible std) est le levier principal.
def ctrl(tau=1.0, band=0.10, pen=0.005, reward="log", **env):
    return dict(env_kwargs=dict(reward=reward, tau=tau, trade_band=band, turnover_penalty=pen, **env),
                policy_kwargs=dict(**MLP, log_std_init=-1.0))


CONFIGS_2 = {
    "ctrl tau2 band10": ctrl(tau=2.0),
    "ctrl tau5 band10": ctrl(tau=5.0),
    "ctrl tau1 band20": ctrl(band=0.20),
    "ctrl tau2 band20": ctrl(tau=2.0, band=0.20),
    # ablation des récompenses à turnover contrôlé (comparaison plus juste qu'au tour 1)
    "ctrl log_dd": ctrl(reward="log_dd", dd_lambda=1.0),
    "ctrl excess_1n": ctrl(reward="excess_1n"),
    "ctrl diffsr": ctrl(reward="diffsr"),
}

if __name__ == "__main__":
    import sys
    if "--round2" in sys.argv:
        run_configs("exp2_rewards_round2", CONFIGS_2, seeds=5, splits=("val",))
    else:
        run_configs("exp2_rewards", CONFIGS, seeds=5, splits=("val",))
