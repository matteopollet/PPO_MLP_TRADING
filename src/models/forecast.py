"""Exp. 5 : prévisions LightGBM hors-échantillon (OOF) de mu_{t->t+5} et sigma_{t->t+5}, ajoutées aux features.

Un régresseur par cible, poolé sur les actifs (features propres de l'actif + 4 globales + id d'actif),
réentraîné en fenêtre expansive tous les `refit` jours ; à la date t on n'utilise que les échantillons s
avec s + H <= t (label entièrement réalisé). Sorties standardisées avec les stats des prédictions sur
l'échantillon d'entraînement du modèle (donc uniquement du passé), puis bornées à [-5, 5].
"""
from pathlib import Path

import numpy as np

H, MIN_TRAIN, REFIT, N_FEAT = 5, 504, 63, 7
LGB = dict(n_estimators=200, num_leaves=15, learning_rate=0.05, n_jobs=2, deterministic=True, verbose=-1)
CACHE = Path(__file__).resolve().parents[2] / "data" / "processed" / "lgbm_oof.npz"


def _labels(close):
    """mu[s] = log(C[s+H]/C[s]) ; sig[s] = log de l'écart-type des H rendements log suivants (NaN si non réalisé)."""
    r = np.diff(np.log(close.astype(np.float64)), axis=0)
    T = len(close)
    mu, sig = np.full(close.shape, np.nan), np.full(close.shape, np.nan)
    for s in range(T - H):
        mu[s] = r[s:s + H].sum(0)
        sig[s] = np.log(r[s:s + H].std(0) + 1e-4)
    return mu, sig


def _panel(features, N):
    """(T, F) -> (T, N, 7 + 4 + 1) : features propres de l'actif, globales, id d'actif."""
    T = len(features)
    own = features[:, :N * N_FEAT].reshape(T, N, N_FEAT)
    glob = np.repeat(features[:, None, N * N_FEAT:], N, axis=1)
    aid = np.broadcast_to(np.arange(N, dtype=np.float32)[None, :, None], (T, N, 1))
    return np.concatenate([own, glob, aid], axis=2)


def oof_predictions(close, features, min_train=MIN_TRAIN, refit=REFIT, lgb_params=LGB):
    """Retourne (mu_hat, sig_hat), (T, N) chacun, 0 avant la première date prédictible."""
    # processus neuf : sous macOS, libomp de torch + celui de lightgbm dans un même process -> segfault
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        return pool.submit(_oof, close, features, min_train, refit, lgb_params).result()


def _oof(close, features, min_train, refit, lgb_params):
    from lightgbm import LGBMRegressor

    T, N = close.shape
    X = _panel(features, N)
    out = np.zeros((2, T, N), np.float32)
    for k, y in enumerate(_labels(close)):
        for t0 in range(min_train + H - 1, T, refit):
            n = t0 - H + 1  # échantillons s = 0..t0-H, labels réalisés au plus tard en t0
            Xtr, ytr = X[:n].reshape(-1, X.shape[2]), y[:n].ravel()
            m = LGBMRegressor(**lgb_params).fit(Xtr, ytr, categorical_feature=[X.shape[2] - 1])
            p_tr = m.predict(Xtr)
            blk = slice(t0, min(t0 + refit, T))
            p = m.predict(X[blk].reshape(-1, X.shape[2])).reshape(-1, N)
            out[k, blk] = np.clip((p - p_tr.mean()) / (p_tr.std() + 1e-12), -5, 5)
    return out[0], out[1]


def _cached(ds):
    key = f"{ds['dates'][-1]}|{ds['close'].shape}|{ds['features'].shape}|{H},{MIN_TRAIN},{REFIT}"
    if CACHE.exists():
        z = np.load(CACHE)
        if str(z["key"]) == key:
            return z["mu"], z["sig"]
    mu, sig = oof_predictions(ds["close"], ds["features"])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, key=key, mu=mu, sig=sig)
    return mu, sig


def _pred_block(ds):
    mu, sig = _cached(ds)
    T, N = mu.shape
    names = [f"{t}_{k}" for t in ds["tickers"] for k in ("mu5_hat", "sig5_hat")]
    return np.stack([mu, sig], axis=2).reshape(T, 2 * N), names


def augment(ds):
    """Features d'origine + (mu_hat, sigma_hat) par actif."""
    P, names = _pred_block(ds)
    return {**ds, "features": np.concatenate([ds["features"], P], 1).astype(np.float32),
            "feature_names": ds["feature_names"] + names}


def augment_only(ds):
    """Ablation : uniquement les prévisions + les 4 features globales."""
    P, names = _pred_block(ds)
    g = len(ds["tickers"]) * N_FEAT
    return {**ds, "features": np.concatenate([P, ds["features"][:, g:]], 1).astype(np.float32),
            "feature_names": names + ds["feature_names"][g:]}


if __name__ == "__main__":
    import time

    import pandas as pd
    from scipy.stats import spearmanr

    from src.data.dataset import build_dataset
    from src.train import SPLITS

    ds = build_dataset()
    t = time.time()
    mu, sig = _cached(ds)
    print(f"OOF prêtes en {time.time() - t:.1f}s -> {CACHE}")
    first = int(np.argmax(np.abs(mu).sum(1) > 0))
    print(f"première prévision : {ds['dates'][first].date()}")
    y_mu, y_sig = _labels(ds["close"])
    for split in ("train", "val"):  # test non regardé (pas de sélection sur le test)
        a, b = SPLITS[split]
        m = (ds["dates"] >= pd.Timestamp(a)) & (ds["dates"] <= pd.Timestamp(b))
        m &= ~np.isnan(y_mu).any(1) & (np.arange(len(m)) >= first)
        for name, p, y in (("mu_hat", mu, y_mu), ("sig_hat", sig, y_sig)):
            daily = [spearmanr(p[i], y[i])[0] for i in np.where(m)[0]]
            ic = np.nanmean(daily)
            se = np.nanstd(daily) / np.sqrt(np.sum(m) / H)  # labels chevauchants : ~n/H obs. indépendantes
            pooled = spearmanr(p[m].ravel(), y[m].ravel())[0]
            print(f"{split:5s} {name:7s} n={m.sum():4d}  IC cross-sect. = {ic:+.3f} (±{se:.3f})  IC poolé = {pooled:+.3f}")
