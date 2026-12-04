"""Phase 3 : news FNSPID -> sentiment FinBERT -> features journalières causales par actif.

Pipeline (les deux premières étapes tournent une seule fois, sur le serveur GPU) :
  1. extract : filtre les CSV FNSPID (All_external 5,7 Go + nasdaq_exteral_data 23 Go) sur les 10 actions
               -> data/raw/news_titles.parquet
  2. score   : ProsusAI/finbert sur les titres (GPU) -> data/raw/news_scored.parquet
  3. daily   : agrégation par jour de bourse -> data/snapshot/news_daily.csv.gz (versionné, petit)
Ensuite tout est hors-ligne : `augment(ds)` ajoute les features news au dataset "stocks".

Alignement temporel (pas de look-ahead) : la décision est prise à la clôture de t (16h00 ET). Une news
publiée à l'instant u (converti en America/New_York) est rattachée au premier jour de bourse t tel que
u < 16h00 ET le jour t. Une news datée sans heure (00:00:00 UTC exactement) est supposée publiée en fin de
journée : on la rattache au jour de bourse strictement après sa date (conservateur).

Usage : python -m src.data.news extract A.csv [B.csv ...] | score [--batch 256] | daily
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dataset import STOCKS

ROOT = Path(__file__).resolve().parents[2]
TITLES = ROOT / "data" / "raw" / "news_titles.parquet"
SCORED = ROOT / "data" / "raw" / "news_scored.parquet"
DAILY = ROOT / "data" / "snapshot" / "news_daily.csv.gz"
HALF_LIFE = 3  # jours de bourse (cadrage)
FINBERT = "ProsusAI/finbert"
ALIASES = {"GOOG": "GOOGL", "FB": "META"}  # anciens symboles / autre classe d'actions -> ticker de l'univers


def extract(csv_paths, tickers=STOCKS, out=TITLES, chunksize=500_000):
    parts = []
    for path in csv_paths:
        for c in pd.read_csv(path, usecols=["Date", "Article_title", "Stock_symbol"], chunksize=chunksize, dtype=str):
            c["Stock_symbol"] = c["Stock_symbol"].replace(ALIASES)
            parts.append(c[c["Stock_symbol"].isin(tickers)])
    df = pd.concat(parts).rename(columns={"Date": "time", "Article_title": "title", "Stock_symbol": "ticker"})
    df = df.dropna()
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")  # quelques dates corrompues
    df = df.dropna()
    # même article présent dans les deux fichiers (horodatages parfois différents) : un par jour, titre et ticker
    df = df.assign(day=df["time"].dt.date).sort_values("time").drop_duplicates(["ticker", "title", "day"])
    df = df.drop(columns="day")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values("time").to_parquet(out, index=False)
    return df


def score(src=TITLES, out=SCORED, batch=256, device=None):
    """Ajoute p_pos, p_neg, p_neu et score = p_pos - p_neg (titres uniques, une seule passe)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(FINBERT)
    model = AutoModelForSequenceClassification.from_pretrained(FINBERT).to(device).eval()
    if device == "cuda":
        model = model.half()
    labels = [model.config.id2label[i].lower() for i in range(3)]  # positive / negative / neutral

    df = pd.read_parquet(src)
    titles = df["title"].unique()
    order = np.argsort([len(t) for t in titles])  # lots de longueurs proches : moins de padding
    probs = np.zeros((len(titles), 3), np.float32)
    with torch.inference_mode():
        for i in range(0, len(titles), batch):
            idx = order[i:i + batch]
            enc = tok([titles[j] for j in idx], padding=True, truncation=True, max_length=64,
                      return_tensors="pt").to(device)
            probs[idx] = model(**enc).logits.float().softmax(-1).cpu().numpy()
            if i // batch % 200 == 0:
                print(f"{i}/{len(titles)}", flush=True)
    p = pd.DataFrame(probs, columns=[f"p_{l[:3]}" for l in labels], index=titles)
    df = df.join(p, on="title")
    df["score"] = df["p_pos"] - df["p_neg"]
    df.to_parquet(out, index=False)
    return df


def align(times, dates):
    """Horodatages UTC -> index du jour de bourse où la news est connue à la clôture (len(dates) si après)."""
    times = pd.DatetimeIndex(times)
    et = times.tz_convert("America/New_York")
    no_time = (times.hour == 0) & (times.minute == 0) & (times.second == 0)
    # jour calendaire ET à partir duquel la news est utilisable ; après 16h00 ou sans heure -> lendemain
    day = et.tz_localize(None).normalize()
    late = (et.hour >= 16) | no_time
    day = day + pd.to_timedelta(late.astype(int), unit="D")
    if no_time.any():  # date UTC sans heure : jour suivant la date UTC, pas la veille au soir en ET
        utc_day = times.tz_localize(None).normalize() + pd.Timedelta(days=1)
        day = day.where(~no_time, utc_day)
    return np.searchsorted(pd.DatetimeIndex(dates).normalize(), day, side="left")


def daily(src=SCORED, out=DAILY):
    """Sommes journalières (score, nombre) par actif sur le calendrier du dataset "stocks"."""
    from src.data.dataset import build_dataset
    ds = build_dataset(universe="stocks", start="2010-01-01")
    df = pd.read_parquet(src)
    df = df[df["time"] >= ds["dates"][0].tz_localize("UTC")]  # sinon tout l'historique antérieur tomberait en t=0
    df["t"] = align(df["time"], ds["dates"])
    df = df[df["t"] < len(ds["dates"])]
    g = df.groupby(["t", "ticker"])["score"].agg(["sum", "count"]).unstack("ticker").fillna(0)
    g = g.reindex(range(len(ds["dates"])), fill_value=0)
    # .to_numpy() : g est indexé par t (entiers), pas par date
    cols = {f"{k}_{tk}": g[k][tk].to_numpy() if tk in g[k] else 0.0 for k in ("sum", "count") for tk in ds["tickers"]}
    res = pd.DataFrame(cols, index=ds["dates"])
    res.index.name = "date"
    res.to_csv(out, float_format="%.5g", compression="gzip")
    return res


def news_features(dates, tickers, half_life=HALF_LIFE, path=DAILY):
    """-> (T, 3N) : par actif [sentiment décroissant, log(1+n) z-scoré, has_news], ordre des tickers.

    sentiment_t = S_t / (N_t + 1) avec S_t = l*S_{t-1} + somme des scores du jour, N_t idem pour le nombre de
    news (l = 0.5^(1/half_life)). Le +1 (une news neutre fictive) fait revenir le sentiment vers 0 quand les
    news vieillissent, et atténue un score isolé. Tout est causal (fenêtres passées).
    """
    from src.data.dataset import _zscore
    raw = pd.read_csv(path, index_col=0, parse_dates=True).reindex(dates, fill_value=0)
    lam = 0.5 ** (1 / half_life)
    out = {}
    for tk in tickers:
        s, n = raw[f"sum_{tk}"], raw[f"count_{tk}"]
        dsum = lambda x: x.ewm(alpha=1 - lam, adjust=False).mean() / (1 - lam)  # somme décroissante
        sent = dsum(s) / (dsum(n) + 1)
        out[f"{tk}_news_sent"] = sent
        out[f"{tk}_news_cnt"] = _zscore(np.log1p(n)).fillna(0).clip(-5, 5)
        out[f"{tk}_news_has"] = (n > 0).astype(float)
    return pd.DataFrame(out, index=dates).to_numpy(np.float32), list(out)


def augment(ds):
    """Hook runner (cfg["features"]) : features marché + features news."""
    f, names = news_features(ds["dates"], ds["tickers"])
    return {**ds, "features": np.concatenate([ds["features"], f], 1), "feature_names": ds["feature_names"] + names}


def augment_stale(ds, lag=252):
    """Placebo : mêmes features news, mais celles d'il y a `lag` jours (même distribution, info périmée)."""
    f, names = news_features(ds["dates"], ds["tickers"])
    f = np.concatenate([np.zeros((lag, f.shape[1]), np.float32), f[:-lag]])
    return {**ds, "features": np.concatenate([ds["features"], f], 1), "feature_names": ds["feature_names"] + names}


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "extract":
        d = extract(sys.argv[2:])
        print(d.groupby([d.time.dt.year, "ticker"]).size().unstack().fillna(0).astype(int).to_string())
    elif cmd == "score":
        b = int(sys.argv[sys.argv.index("--batch") + 1]) if "--batch" in sys.argv else 256
        d = score(batch=b)
        print(d.groupby("ticker").score.describe().to_string())
    elif cmd == "daily":
        r = daily()
        print(r.resample("YE").sum().filter(like="count_").astype(int).to_string())
