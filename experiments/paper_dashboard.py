"""Tableau de bord statique du paper trading : <state>/dashboard.html (HTML autonome, PNG matplotlib embarqués).

Lit <state>/ledger.csv et <state>/status.json (écrits par experiments.paper_trading).
Usage : python -m experiments.paper_dashboard [--state-dir paper]
"""
import argparse
import base64
import html
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DRIFT_ALERT = 0.30  # écart L1 cible/détenu ; la bande de non-trading (0.20) en explique jusqu'à ~0.2
DD_ALERT = 0.20  # drawdown du portefeuille (max drawdown sur le test de recherche : ~15 %)
STALE_BDAYS = 3
C_AGENT, C_BENCH, INK, GRID = "#257de0", "#f47230", "#191919", "#e5e5e5"


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f'<img alt="" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def _ax(title, figsize=(7.5, 2.8)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig, ax


def _lines(dates, series, title, fmt):
    fig, ax = _ax(title)
    for name, (y, c) in series.items():
        ax.plot(dates, y, color=c, lw=2, label=name)
        ax.annotate(fmt(y[-1]), (dates[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=9, color=INK, va="center")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.autofmt_xdate()
    return _png(fig)


def alerts(led, status):
    """Liste de (niveau, message)."""
    out = []
    if status.get("status") == "refused":
        out.append(("critique", f"pas de trading aujourd'hui : {status.get('message')}"))
    if led is None or led.empty:
        return out + [("attention", "registre vide (lancer --backfill)")]
    asof = pd.Timestamp(status.get("asof", led.date.iloc[-1]))
    lag = int(np.busday_count(pd.Timestamp(led.date.iloc[-1]).date(), asof.date()))
    if lag > STALE_BDAYS:
        out.append(("critique", f"registre en retard de {lag} jours ouvrés (dernière ligne {led.date.iloc[-1]})"))
    assets = [c[7:] for c in led.columns if c.startswith("intent_")]
    gap = sum((led[f"intent_{a}"] - led[f"w_{a}"]).abs() for a in assets if a != "cash").iloc[-1]
    if gap > DRIFT_ALERT:
        out.append(("attention", f"écart cible/détenu {gap:.2f} > {DRIFT_ALERT} (L1 sur les actifs)"))
    dd = 1 - led.value.iloc[-1] / led.value.cummax().iloc[-1]
    if dd > DD_ALERT:
        out.append(("critique", f"drawdown {dd:.1%} > {DD_ALERT:.0%}"))
    return out


def render(state_dir):
    state_dir = Path(state_dir)
    lp, sp = state_dir / "ledger.csv", state_dir / "status.json"
    led = pd.read_csv(lp) if lp.exists() else None
    status = json.loads(sp.read_text()) if sp.exists() else {}
    al = alerts(led, status)
    body = []
    if led is not None and not led.empty:
        d = pd.to_datetime(led.date).to_numpy()
        assets = [c[7:] for c in led.columns if c.startswith("intent_")]
        risky = [a for a in assets if a != "cash"]
        v, b = led.value.to_numpy(), led.bench_value.to_numpy()
        trades = led.index[led.traded.astype(bool)]
        since = len(led) - 1 - trades[-1] if len(trades) else len(led) - 1
        kpi = {"Valeur": f"{v[-1]:,.0f} $", "Perf. agent": f"{v[-1] / v[0] - 1:+.2%}",
               "Perf. 1/N mensuel": f"{b[-1] / b[0] - 1:+.2%}", "Jours de bourse": len(led) - 1,
               "Jours avec ordre": len(trades), "Jours depuis le dernier ordre": since,
               "Frais cumulés": f"{led.fees.sum():,.0f} $", "Turnover cumulé": f"{led.turnover.sum():.2f}",
               "Dernière barre": led.date.iloc[-1], "Donnée téléchargée jusqu'au": status.get("data_last_date", "?"),
               "Dernier run (UTC)": status.get("run_utc", "?"), "Statut": status.get("status", "?")}
        body.append("<table class=kpi>" + "".join(f"<tr><th>{k}</th><td>{html.escape(str(x))}</td></tr>"
                                                    for k, x in kpi.items()) + "</table>")
        pct = lambda x: f"{x:+.1%}"
        body.append(_lines(d, {"Agent PPO": (v / v[0] - 1, C_AGENT), "1/N mensuel": (b / b[0] - 1, C_BENCH)},
                           "Performance cumulée (nette de frais)", pct))
        dd = lambda x: x / np.maximum.accumulate(x) - 1
        body.append(_lines(d, {"Agent PPO": (dd(v), C_AGENT), "1/N mensuel": (dd(b), C_BENCH)}, "Drawdown", pct))

        fig, ax = _ax("Poids à la dernière clôture : cible décidée vs détenu", (7.5, 3))
        x = np.arange(len(assets))
        last = led.iloc[-1]
        ax.bar(x - 0.2, [last[f"intent_{a}"] for a in assets], 0.38, color=C_AGENT, label="cible (pour demain)")
        ax.bar(x + 0.2, [last[f"w_{a}"] for a in assets], 0.38, color=C_BENCH, label="détenu")
        ax.set_xticks(x, assets, fontsize=9)
        ax.legend(frameon=False, fontsize=9)
        body.append(_png(fig))

        gap = sum((led[f"intent_{a}"] - led[f"w_{a}"]).abs() for a in risky).to_numpy()
        fig, ax = _ax("Écart L1 cible / détenu (actifs risqués)")
        ax.plot(d, gap, color=C_AGENT, lw=2)
        ax.axhline(DRIFT_ALERT, color="#666666", lw=1, ls="--")
        ax.annotate(f"seuil d'alerte {DRIFT_ALERT}", (d[0], DRIFT_ALERT), xytext=(0, 3), textcoords="offset points",
                    fontsize=8, color="#666666")
        fig.autofmt_xdate()
        body.append(_png(fig))

        fig, ax = _ax("Turnover journalier exécuté (après bande de non-trading)")
        ax.bar(d, led.turnover, width=1.5, color=C_AGENT)
        fig.autofmt_xdate()
        body.append(_png(fig))

        tail = led[["date", "value", "bench_value", "turnover", "fees", "traded"]].tail(15).iloc[::-1]
        body.append("<h2>15 dernières lignes du registre</h2>" + tail.to_html(index=False, float_format="%.4f"))
    items = "".join(f"<li class={lvl[:4]}><b>{lvl}</b> — {html.escape(m)}</li>" for lvl, m in al) \
        or "<li class=ok>aucune alerte</li>"
    page = f"""<!doctype html><html lang=fr><head><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1"><title>Paper trading PPO</title>
<style>body{{font:14px system-ui,sans-serif;color:{INK};background:#fff;max-width:860px;margin:auto;padding:16px}}
img{{max-width:100%;display:block;margin:12px 0}} table{{border-collapse:collapse;font-size:13px}}
th,td{{padding:3px 10px;border-bottom:1px solid {GRID};text-align:left}} .kpi th{{color:#666;font-weight:500}}
li.crit{{color:#b3261e}} li.atte{{color:#8a5a00}} li.ok{{color:#0a7a1f}}</style></head><body>
<h1>Paper trading — PPO-MLP (config BASE, seed 0)</h1>
<p>Simulation sans broker : décision à la clôture, exécution à l'ouverture suivante, frais 10 bps,
bande de non-trading 0,20. Capital fictif. Aucune valeur de conseil.</p>
<h2>Alertes</h2><ul>{items}</ul>{''.join(body)}</body></html>"""
    (state_dir / "dashboard.html").write_text(page)
    return al


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--state-dir", default="paper")
    render(p.parse_args().state_dir)
