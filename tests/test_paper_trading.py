"""Paper trading sur données synthétiques (sans réseau ni checkpoint) : idempotence, refus des données périmées,
cohérence comptable du registre, absence de look-ahead."""
import numpy as np
import pandas as pd
import pytest

from experiments.paper_dashboard import render
from experiments.paper_trading import DataError, advance, check_data

N, T, START = 3, 80, 5


class LinearPolicy:
    """Action = combinaison des features courantes : toute fuite du futur changerait les décisions."""
    def predict(self, obs, deterministic=True, **_):
        return 3 * obs[:N + 1] - obs[N + 1:2 * N + 2], None


def make_ds(seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0))
    opn = close * np.exp(rng.normal(0, 0.01, (T, N)))
    return {"dates": pd.bdate_range("2026-01-01", periods=T), "tickers": [f"A{i}" for i in range(N)],
            "open": opn.astype(np.float32), "close": close.astype(np.float32),
            "rf": np.full(T, 1e-4, np.float32), "features": rng.normal(0, 1, (T, 2 * N + 2)).astype(np.float32)}


def cut(ds, k):
    return {**ds, **{key: ds[key][:k] for key in ("dates", "open", "close", "rf", "features")}}


@pytest.fixture(scope="module")
def ledger():
    return advance(None, make_ds(), LinearPolicy(), start=make_ds()["dates"][START])


def test_idempotent_and_incremental(ledger, tmp_path):
    ds, m = make_ds(), LinearPolicy()
    assert len(ledger) == T - START and ledger.traded.sum() > 3
    # relancer le même jour (après aller-retour CSV) n'ajoute ni ne modifie rien
    ledger.to_csv(tmp_path / "ledger.csv", index=False)
    again = advance(pd.read_csv(tmp_path / "ledger.csv"), ds, m)
    pd.testing.assert_frame_equal(again, ledger, check_dtype=False)
    # jour par jour == d'un coup
    led = advance(None, cut(ds, START + 1), m, start=ds["dates"][START])
    for k in range(START + 2, T + 1):
        led = advance(led, cut(ds, k), m)
    pd.testing.assert_frame_equal(led, ledger, check_dtype=False)


def test_accounting(ledger):
    ds, fee = make_ds(), 0.001
    a = ["cash"] + ds["tickers"]
    o, c, rf = (ds[k].astype(float) for k in ("open", "close", "rf"))  # comptabilité float64, comme l'env
    v = lambda row, p: row[[f"{p}_{x}" for x in a]].to_numpy(float)
    for j in range(1, len(ledger)):
        prev, row, i = ledger.iloc[j - 1], ledger.iloc[j], START + j
        y_on = np.r_[1 + rf[i - 1], o[i] / c[i - 1]]
        y_id = np.r_[1.0, c[i] / o[i]]
        w, ex = v(prev, "w"), v(row, "exec")
        v_open = prev.value * (y_on @ w)
        assert row.turnover == pytest.approx(np.abs(v(row, "order")[1:]).sum())
        assert row.fees == pytest.approx(fee * row.turnover * v_open)
        assert row.value == pytest.approx((v_open - row.fees) * (y_id @ ex), rel=1e-12)
        # holdings en $ à la clôture : leur somme est la valeur, et ils viennent des ordres exécutés
        assert np.allclose(row.value * v(row, "w"), (v_open - row.fees) * ex * y_id)
        assert v(row, "w").sum() == pytest.approx(1) and v(row, "intent").sum() == pytest.approx(1)
        if row.traded:
            assert np.allclose(ex, v(prev, "intent"))  # hors bande : on exécute la cible de la veille
        else:
            assert row.fees == 0 and np.allclose(v(row, "order"), 0)


def test_no_lookahead(ledger):
    ds, k = make_ds(), 40
    fut = {**ds, **{key: ds[key].copy() for key in ("open", "close", "features")}}
    rng = np.random.default_rng(1)
    fut["open"][k + 1:] *= 1.5
    fut["close"][k + 1:] *= rng.uniform(0.5, 1.5, (T - k - 1, N))
    fut["features"][k + 1:] = rng.normal(0, 3, fut["features"][k + 1:].shape)
    other = advance(None, fut, LinearPolicy(), start=ds["dates"][START])
    n = k - START + 1  # lignes jusqu'à la date k incluse (dont la décision prise à la clôture de k)
    pd.testing.assert_frame_equal(other.iloc[:n], ledger.iloc[:n])
    assert not np.allclose(other.value.iloc[n:], ledger.value.iloc[n:])


def test_data_checks():
    ds = make_ds()
    last = ds["dates"][-1]
    check_data(ds, last + pd.offsets.BDay(3))  # week-end / jour férié isolé : accepté
    with pytest.raises(DataError, match="périmée"):
        check_data(ds, last + pd.offsets.BDay(10))
    with pytest.raises(DataError, match="incomplète"):
        check_data({**ds, "raw_last": last + pd.offsets.BDay(1)}, last + pd.offsets.BDay(1))
    bad = {**ds, "features": ds["features"].copy()}
    bad["features"][-1, 0] = np.nan
    with pytest.raises(DataError, match="non finies"):
        check_data(bad, last)
    with pytest.raises(DataError, match="backfill"):
        advance(None, ds, LinearPolicy())


def test_dashboard(ledger, tmp_path):
    ledger.to_csv(tmp_path / "ledger.csv", index=False)
    (tmp_path / "status.json").write_text('{"status": "refused", "message": "x", "asof": "2027-01-01"}')
    levels = [lvl for lvl, _ in render(tmp_path)]
    assert levels.count("critique") == 2  # refus + registre en retard
    assert "data:image/png;base64" in (tmp_path / "dashboard.html").read_text()
