"""Paper trading quotidien de la politique figée (config BASE, seed 0 de l'évaluation finale).

Un pas quotidien (après la clôture US) :
  1. télécharge l'historique complet (Yahoo + FRED) dans <state>/data/market.csv.gz (jamais dans le snapshot de recherche) ;
  2. construit les features exactement comme en recherche (src.data.dataset.build_dataset) et refuse de trader
     si la dernière barre est incomplète (NaN) ou trop ancienne ;
  3. pour chaque nouvelle barre : exécute à l'ouverture la décision de la veille via PortfolioTradingEnv.step_weights
     (bande de non-trading, frais 10 bps, drift), puis décide les poids cibles à la clôture avec la politique ;
  4. ajoute les lignes au registre <state>/ledger.csv, écrit <state>/status.json et le tableau de bord HTML.
Idempotent : seules les dates postérieures à la dernière ligne du registre sont traitées.

Usage : python -m experiments.paper_trading [--state-dir paper] [--backfill 2026-01-01] [--asof AAAA-MM-JJ] [--offline]
        python -m experiments.paper_trading --freeze   # réentraîne et fige la politique dans paper/model/
Code de sortie : 0 = ok ou pas de nouvelle barre, 2 = données refusées (périmées / NaN) ou registre incohérent.
"""
import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from experiments.best_config import BASE
from experiments.runner import ROOT, eval_kwargs
from src.envs.portfolio_env import PortfolioTradingEnv, softmax

STATE = ROOT / "paper"
MODEL = ROOT / "paper" / "model" / "ppo_base_s0.zip"
V0 = 100_000.0  # capital fictif initial ($)
MAX_STALE_BDAYS = 3  # au-delà, la donnée est jugée périmée (couvre les jours fériés isolés)
BENCH_REBAL = 21  # 1/N mensuel, comme la baseline de recherche « 1/N mensuel »


class DataError(RuntimeError):
    pass


def last_closed_session(now=None):
    """Dernière date dont la barre journalière est close (16:00 New York + marge)."""
    now = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo("America/New_York"))
    d = now.date() if now.hour * 60 + now.minute >= 16 * 60 + 30 else now.date() - timedelta(days=1)
    return pd.Timestamp(d)


def load_live_ds(state_dir, asof, refresh=True):
    from src.data.dataset import build_dataset
    snap = Path(state_dir) / "data" / "market.csv.gz"
    # end exclusif côté yfinance : asof + 1 jour exclut une éventuelle barre partielle du jour suivant
    ds = build_dataset(end=str((asof + pd.Timedelta(days=1)).date()), refresh=refresh, snapshot=snap)
    ds["raw_last"] = pd.read_csv(snap, usecols=[0], index_col=0, parse_dates=True).loc[:asof].index[-1]
    return ds


def check_data(ds, asof):
    """Refuse (DataError) une barre finale incomplète, des valeurs non finies ou une donnée périmée."""
    last = ds["dates"][-1]
    if ds.get("raw_last", last) != last:
        raise DataError(f"barre du {ds['raw_last'].date()} incomplète (NaN dans prix/macro/features)")
    for k in ("open", "close", "rf", "features"):
        if not np.isfinite(ds[k]).all():
            raise DataError(f"valeurs non finies dans {k}")
    lag = int(np.busday_count(last.date(), asof.date()))
    if lag > MAX_STALE_BDAYS:
        raise DataError(f"donnée périmée : dernière barre {last.date()}, {lag} jours ouvrés avant {asof.date()}")


def _vec(row, prefix, assets):
    return np.array([row[f"{prefix}_{a}"] for a in assets], dtype=np.float64)


def _decide(env, model):
    """Poids cibles décidés à la clôture de env.t (features <= t et poids courants uniquement)."""
    action, _ = model.predict(env._obs(), deterministic=True)
    return softmax(np.asarray(action, dtype=np.float64) / env.tau)


def advance(ledger, ds, model, start=None, v0=V0):
    """Traite toutes les barres de ds postérieures à la dernière ligne du registre ; renvoie le registre complet."""
    dates, assets = ds["dates"], ["cash"] + list(ds["tickers"])
    n = len(assets) - 1
    env = PortfolioTradingEnv(ds["open"], ds["close"], ds["rf"], ds["features"], **eval_kwargs(BASE))
    bench = PortfolioTradingEnv(ds["open"], ds["close"], ds["rf"], ds["features"])  # mêmes frais, sans bande
    env.reset(), bench.reset()
    rows = [] if ledger is None else ledger.to_dict("records")
    put = lambda row, prefix, w: row.update({f"{prefix}_{a}": float(x) for a, x in zip(assets, w)})

    if not rows:
        if start is None:
            raise DataError("registre vide : lancer d'abord avec --backfill AAAA-MM-JJ")
        i0 = int(dates.searchsorted(pd.Timestamp(start)))
        if i0 >= len(dates):
            raise DataError(f"aucune barre après {start}")
        cash = np.eye(n + 1)[0]
        env.t, env.w, env.value = i0, cash, v0
        row = dict(date=dates[i0].date().isoformat(), value=v0, bench_value=v0, turnover=0.0, fees=0.0, traded=False)
        for prefix in ("w", "exec", "bw"):
            put(row, prefix, cash)
        put(row, "order", np.zeros(n + 1))
        put(row, "intent", _decide(env, model))
        rows.append(row)

    last = pd.Timestamp(rows[-1]["date"])
    if last not in dates:
        raise DataError(f"la dernière date du registre ({last.date()}) est absente des données téléchargées")
    for i in range(dates.get_loc(last) + 1, len(dates)):
        prev, t = rows[-1], i - 1
        # politique : exécution à l'ouverture de i de la décision prise à la clôture de t
        env.t, env.w, env.value = t, _vec(prev, "w", assets), prev["value"]
        y = np.concatenate([[1 + env.rf[t]], env.open[i] / env.close[t]])
        drift, v_open = y * env.w / (y @ env.w), env.value * (y @ env.w)  # poids et valeur à l'ouverture, avant ordre
        env.step_weights(_vec(prev, "intent", assets))
        h = env.history
        # 1/N rééquilibré toutes les BENCH_REBAL décisions (la 1re décision achète le 1/N)
        bench.t, bench.w, bench.value = t, _vec(prev, "bw", assets), prev["bench_value"]
        bench.step_weights(np.r_[0.0, np.full(n, 1 / n)] if (len(rows) - 1) % BENCH_REBAL == 0 else None)

        row = dict(date=dates[i].date().isoformat(), value=env.value, bench_value=bench.value,
                   turnover=h["turnover"][-1], fees=h["cost"][-1] * v_open, traded=h["turnover"][-1] > 0)
        put(row, "w", env.w)
        put(row, "exec", h["weights"][-1])
        put(row, "order", h["weights"][-1] - drift)
        put(row, "bw", bench.w)
        put(row, "intent", _decide(env, model))
        rows.append(row)
    return pd.DataFrame(rows)


def freeze():
    """Réentraîne BASE seed 0 sur le snapshot de recherche (identique au checkpoint de experiments.final_test)."""
    import torch

    from experiments.runner import load_ds
    from src.eval.metrics import compute_metrics
    from src.manifest import write_manifest
    from src.train import make_env, run_agent, train_agent
    torch.set_num_threads(1)  # comme les workers du runner : même réduction flottante, même politique
    ds = load_ds()
    model = train_agent(ds, BASE["algo"], 0, BASE["timesteps"], BASE["env_kwargs"], BASE["policy_kwargs"])
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL)
    metrics = {}
    for split in ("val", "test"):
        o = run_agent(model, make_env(ds, split, **eval_kwargs(BASE)))
        metrics[split] = compute_metrics(o["values"], ds["rf"][o["t"]], o["turnover"])
    write_manifest(MODEL.with_suffix(".json"), exp="paper_trading", config_name="PPO-MLP (config retenue)", seed=0,
                   config=BASE, timesteps=BASE["timesteps"], metrics=metrics)
    print(f"politique figée : {MODEL} ; Sharpe test {metrics['test']['Sharpe']:.3f}")


def run(state_dir, asof, backfill=None, refresh=True):
    """Un pas de paper trading ; renvoie (code de sortie, status)."""
    from stable_baselines3 import PPO

    from experiments.paper_dashboard import render
    state_dir = Path(state_dir)
    ledger_path = state_dir / "ledger.csv"
    status = {"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "asof": str(asof.date())}
    code = 0
    try:
        old = pd.read_csv(ledger_path) if ledger_path.exists() else None
        if old is not None and backfill:
            print(f"registre existant ({len(old)} lignes) : --backfill {backfill} ignoré")
        ds = load_live_ds(state_dir, asof, refresh)
        status["data_last_date"] = str(ds["dates"][-1].date())
        check_data(ds, asof)
        new = advance(old, ds, PPO.load(MODEL, device="cpu"), start=backfill)
        added = len(new) - (0 if old is None else len(old))
        new.to_csv(ledger_path, index=False)
        status.update(status="ok" if added else "no_new_bar", rows_added=added,
                      message=f"{added} barre(s) traitée(s), dernière : {new.date.iloc[-1]}")
    except DataError as e:
        status.update(status="refused", message=str(e))
        code = 2
    print(f"[{status['status']}] {status['message']}")
    (state_dir / "status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False))
    render(state_dir)
    return code, status


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--state-dir", default=str(STATE))
    p.add_argument("--backfill", metavar="AAAA-MM-JJ", help="date de départ si le registre est vide")
    p.add_argument("--asof", help="date de la dernière clôture à considérer (défaut : dernière séance close)")
    p.add_argument("--offline", action="store_true", help="relit <state>/data/market.csv.gz sans télécharger")
    p.add_argument("--freeze", action="store_true")
    a = p.parse_args()
    if a.freeze:
        freeze()
        sys.exit(0)
    Path(a.state_dir).mkdir(parents=True, exist_ok=True)
    sys.exit(run(a.state_dir, pd.Timestamp(a.asof) if a.asof else last_closed_session(), a.backfill, not a.offline)[0])
