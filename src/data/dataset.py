"""Construction du dataset (prix ajustés + macro FRED + features causales) avec snapshot hors-ligne."""
from pathlib import Path

import numpy as np
import pandas as pd

TICKERS = ["SPY", "QQQ", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "TLT", "GLD"]
# Phase 3 (news). Les actions du cadrage (AAPL, MSFT...) n'ont presque aucune news FNSPID avant 2022, et les
# ETFs ont des trous (SPY : rien avant 2017). Règle objective, indépendante des rendements : les 10 actions
# ordinaires US (hors ETFs et ADRs) dont le nombre annuel minimal de news FNSPID sur 2013-2023 est le plus élevé.
STOCKS = ["MRK", "QCOM", "KO", "MU", "MS", "BIIB", "PEP", "ORCL", "WFC", "FDX"]
NEWS_END = "2023-12-15"  # dernière news FNSPID : 2023-12-16 ; au-delà les features news seraient vides
# Phase 7 (largeur de l'univers) : ~50 plus grosses capitalisations US fin 2009 encore cotées aujourd'hui.
# Règle fixée avant de regarder les rendements, mais « encore cotées » introduit un biais du survivant (assumé, documenté).
LARGE50 = ["XOM", "MSFT", "WMT", "GOOG", "AAPL", "JNJ", "PG", "IBM", "JPM", "GE", "CVX", "T", "BAC", "WFC", "KO",
           "CSCO", "PFE", "ORCL", "HPQ", "INTC", "PM", "MRK", "PEP", "VZ", "ABT", "QCOM", "GS", "SLB", "BRK-B", "C",
           "AMZN", "COP", "MCD", "DIS", "UNH", "HD", "AMGN", "OXY", "MO", "UPS", "MMM", "CMCSA", "BMY", "LLY", "USB",
           "CVS", "BA", "MDT", "AXP", "GILD"]
UNIVERSES = {"etf": (TICKERS, None), "stocks": (STOCKS, NEWS_END), "large50": (LARGE50, None)}
FRED_SERIES = ["VIXCLS", "DGS3MO", "T10Y2Y"]
SNAPSHOT_DIR = Path(__file__).resolve().parents[2] / "data" / "snapshot"
SNAPSHOT = SNAPSHOT_DIR / "market.csv.gz"
Z_WIN = 252


def _snapshot(universe):
    return SNAPSHOT if universe == "etf" else SNAPSHOT_DIR / f"market_{universe}.csv.gz"


def _download(start, end, tickers):
    import yfinance as yf

    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    raw = pd.concat({"open": px["Open"][tickers], "close": px["Close"][tickers]}, axis=1).dropna()
    raw.columns = [f"{f}_{t}" for f, t in raw.columns]
    for sid in FRED_SERIES:
        s = pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}",
                        index_col=0, parse_dates=True, na_values=".").iloc[:, 0]
        # ffill sur l'union des dates puis réalignement sur les jours de bourse
        raw[sid] = s.reindex(s.index.union(raw.index)).ffill().reindex(raw.index)
    raw.index.name = "date"
    return raw


def _zscore(x):
    m, s = x.rolling(Z_WIN).mean(), x.rolling(Z_WIN).std()
    return (x - m) / s.replace(0, np.nan)


def _rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def build_dataset(start="2010-01-01", end=None, refresh=False, universe="etf", snapshot=None) -> dict:
    """snapshot : chemin du .csv.gz à utiliser à la place du snapshot versionné (paper trading)."""
    (TICKERS, u_end), snap = UNIVERSES[universe], Path(snapshot) if snapshot else _snapshot(universe)
    end = end or u_end
    if refresh or not snap.exists():
        snap.parent.mkdir(parents=True, exist_ok=True)
        _download(start, end, TICKERS).to_csv(snap, float_format="%.6g", compression="gzip")
    # on relit toujours le snapshot pour que online/offline donnent exactement les mêmes chiffres
    raw = pd.read_csv(snap, index_col=0, parse_dates=True).loc[start:end]

    opn = raw[[f"open_{t}" for t in TICKERS]].set_axis(TICKERS, axis=1)
    close = raw[[f"close_{t}" for t in TICKERS]].set_axis(TICKERS, axis=1)
    # décalage d'1 jour : on n'utilise que des valeurs FRED publiées au plus tard à t-1 (conservateur)
    macro = raw[FRED_SERIES].shift(1)

    feats = {}
    lc = np.log(close)
    r1 = lc.diff()
    for t in TICKERS:
        cols = {
            "ret1": r1[t], "ret5": lc[t].diff(5), "ret20": lc[t].diff(20), "ret60": lc[t].diff(60),
            "vol20": r1[t].rolling(20).std(), "sma50": close[t] / close[t].rolling(50).mean() - 1,
        }
        for k, v in cols.items():
            feats[f"{t}_{k}"] = _zscore(v)
        feats[f"{t}_rsi14"] = (_rsi(close[t]) - 50) / 50 * 3  # ~[-3,3], déjà borné, pas de z-score
    vix = np.log(macro["VIXCLS"])
    feats["vix_z"] = _zscore(vix)
    feats["vix_chg5"] = _zscore(vix.diff(5))
    feats["t10y2y"] = macro["T10Y2Y"]  # niveau en %, déjà d'ordre 1
    feats["dgs3mo"] = macro["DGS3MO"] / 2  # constante fixe, pas de stat plein-échantillon

    f = pd.DataFrame(feats).clip(-5, 5)
    rf = macro["DGS3MO"] / 100 / 252
    ok = f.notna().all(axis=1) & rf.notna() & opn.notna().all(axis=1) & close.notna().all(axis=1)

    return {
        "dates": raw.index[ok],
        "tickers": list(TICKERS),
        "open": opn[ok].to_numpy(np.float32),
        "close": close[ok].to_numpy(np.float32),
        "rf": rf[ok].to_numpy(np.float32),
        "features": f[ok].to_numpy(np.float32),
        "feature_names": list(f.columns),
    }


if __name__ == "__main__":
    import sys

    u = next((a[2:] for a in sys.argv[1:] if a[2:] in UNIVERSES), "etf")  # --stocks, --large50
    d = build_dataset(refresh="--refresh" in sys.argv, universe=u)
    T, N, F = len(d["dates"]), len(d["tickers"]), len(d["feature_names"])
    assert d["open"].shape == d["close"].shape == (T, N)
    assert d["rf"].shape == (T,) and d["features"].shape == (T, F)
    for k in ("open", "close", "rf", "features"):
        assert np.isfinite(d[k]).all(), k
    assert (d["close"] > 0).all() and d["dates"].is_monotonic_increasing
    print(f"T={T} N={N} F={F}  {d['dates'][0].date()} -> {d['dates'][-1].date()}")
    print(f"snapshot: {_snapshot(u)} ({_snapshot(u).stat().st_size / 1e6:.2f} MB)")
