import numpy as np
import pandas as pd
import pytest

from src.data import dataset
from src.data.dataset import FRED_SERIES, TICKERS, UNIVERSES, Z_WIN, _zscore, build_dataset


def _make_synthetic_raw(n_days=450, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-02", periods=n_days)
    cols = {}
    for t in TICKERS:
        close = 100.0 * np.cumprod(1.0 + rng.normal(3e-4, 0.012, n_days))
        open_ = close * (1.0 + rng.normal(0.0, 0.002, n_days))
        cols[f"open_{t}"] = open_
        cols[f"close_{t}"] = close
    cols["VIXCLS"] = np.clip(18.0 + np.cumsum(rng.normal(0.0, 0.5, n_days)), 10.0, 60.0)
    cols["DGS3MO"] = np.clip(2.0 + np.cumsum(rng.normal(0.0, 0.02, n_days)), 0.1, 6.0)
    cols["T10Y2Y"] = np.clip(1.0 + np.cumsum(rng.normal(0.0, 0.03, n_days)), -1.5, 3.0)
    df = pd.DataFrame(cols, index=dates)
    df.index.name = "date"
    return df


@pytest.mark.parametrize("universe", ["etf", "large50"])
def test_snapshot_no_nan_and_clipping(universe):
    ds = build_dataset(universe=universe)
    T, N, F = len(ds["dates"]), len(ds["tickers"]), len(ds["feature_names"])
    assert T > 3000 and N == len(UNIVERSES[universe][0]) and F == 7 * N + 4
    assert ds["dates"].is_monotonic_increasing
    for k in ("open", "close", "rf", "features"):
        assert np.isfinite(ds[k]).all(), f"NaN/Inf detected in {k}"
    assert (ds["open"] > 0).all() and (ds["close"] > 0).all()
    assert ds["features"].min() >= -5.0 and ds["features"].max() <= 5.0


def test_zscore_causal_no_future_leakage():
    rng = np.random.default_rng(1)
    s = pd.Series(rng.normal(0.0, 1.0, 400))
    z_orig = _zscore(s)
    # Warm-up exact : Z_WIN - 1 NaN initiaux puis aucun NaN
    assert z_orig.iloc[: Z_WIN - 1].isna().all()
    assert z_orig.iloc[Z_WIN - 1 :].notna().all()

    t0 = 320
    s_pert = s.copy()
    s_pert.iloc[t0 + 1 :] = 1e6  # choc massif strictement dans le futur
    z_pert = _zscore(s_pert)
    pd.testing.assert_series_equal(z_orig.iloc[: t0 + 1], z_pert.iloc[: t0 + 1])


def test_fred_one_day_shift_causality(tmp_path, monkeypatch):
    raw = _make_synthetic_raw(n_days=420, seed=2)
    snap = tmp_path / "market.csv.gz"
    raw.to_csv(snap, float_format="%.10g", compression="gzip")
    monkeypatch.setattr(dataset, "_snapshot", lambda u: snap)

    ds = build_dataset(start="2015-01-01", universe="etf")
    # Vérifie que rf, t10y2y et dgs3mo à la date d_t proviennent strictement de d_{t-1}
    f_names = ds["feature_names"]
    i_t10 = f_names.index("t10y2y")
    i_dgs = f_names.index("dgs3mo")
    for k in (0, 10, len(ds["dates"]) - 1):
        dt = ds["dates"][k]
        pos = raw.index.get_loc(dt)
        prev = raw.iloc[pos - 1]
        assert np.isclose(ds["rf"][k], prev["DGS3MO"] / 100.0 / 252.0, rtol=1e-5)
        assert np.isclose(ds["features"][k, i_t10], np.clip(prev["T10Y2Y"], -5.0, 5.0), rtol=1e-5)
        assert np.isclose(ds["features"][k, i_dgs], np.clip(prev["DGS3MO"] / 2.0, -5.0, 5.0), rtol=1e-5)

    # Choc macro le jour t0 lui-même : ne doit PAS affecter les features ni rf au jour t0,
    # mais DOIT affecter t0 + 1 (décalage conservateur d'un jour sur FRED)
    k_shock = 40
    dt_shock = ds["dates"][k_shock]
    raw_shock = raw.copy()
    raw_shock.loc[dt_shock, "VIXCLS"] = 55.0
    raw_shock.loc[dt_shock, "DGS3MO"] = 5.5
    raw_shock.loc[dt_shock, "T10Y2Y"] = -1.2
    raw_shock.to_csv(snap, float_format="%.10g", compression="gzip")

    ds_shock = build_dataset(start="2015-01-01", universe="etf")
    assert np.array_equal(ds["features"][: k_shock + 1], ds_shock["features"][: k_shock + 1])
    assert np.array_equal(ds["rf"][: k_shock + 1], ds_shock["rf"][: k_shock + 1])
    assert not np.isclose(ds["rf"][k_shock + 1], ds_shock["rf"][k_shock + 1])
    assert not np.isclose(ds["features"][k_shock + 1, i_t10], ds_shock["features"][k_shock + 1, i_t10])


def test_full_pipeline_no_future_leakage_and_extreme_clipping(tmp_path, monkeypatch):
    raw = _make_synthetic_raw(n_days=420, seed=3)
    snap = tmp_path / "market.csv.gz"
    raw.to_csv(snap, float_format="%.10g", compression="gzip")
    monkeypatch.setattr(dataset, "_snapshot", lambda u: snap)

    ds_orig = build_dataset(start="2015-01-01", universe="etf")
    k_cut = 50
    dt_cut = ds_orig["dates"][k_cut]

    raw_fut = raw.copy()
    mask_future = raw_fut.index > dt_cut
    for t in TICKERS:
        raw_fut.loc[mask_future, f"open_{t}"] *= 50.0
        raw_fut.loc[mask_future, f"close_{t}"] *= 50.0
    for sid in FRED_SERIES:
        raw_fut.loc[mask_future, sid] = 500.0
    raw_fut.to_csv(snap, float_format="%.10g", compression="gzip")

    ds_fut = build_dataset(start="2015-01-01", universe="etf")
    # Aucune fuite future sur [0..k_cut]
    assert np.array_equal(ds_orig["features"][: k_cut + 1], ds_fut["features"][: k_cut + 1])
    assert np.array_equal(ds_orig["rf"][: k_cut + 1], ds_fut["rf"][: k_cut + 1])
    # Même sous chocs extrêmes, le clipping [-5, 5] et l'absence de NaN tiennent
    assert np.isfinite(ds_fut["features"]).all()
    assert ds_fut["features"].min() >= -5.0 and ds_fut["features"].max() <= 5.0
    assert ds_fut["features"].max() == 5.0
