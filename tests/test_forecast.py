import numpy as np

from src.models.forecast import N_FEAT, augment, augment_only, oof_predictions

T, N = 260, 3
KW = dict(min_train=60, refit=20, lgb_params=dict(n_estimators=20, num_leaves=7, n_jobs=1, deterministic=True, verbose=-1))


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0)).astype(np.float32)
    feats = rng.normal(size=(T, N * N_FEAT + 4)).astype(np.float32)
    return close, feats


def test_no_lookahead_and_shapes():
    close, feats = make_data()
    mu, sig = oof_predictions(close, feats, **KW)
    assert mu.shape == sig.shape == (T, N) and np.isfinite(mu).all() and np.isfinite(sig).all()
    first = KW["min_train"] + 4
    assert not mu[:first].any() and mu[first:].any() and sig[first:].any()
    d = 150  # on perturbe prix et features strictement après d : rien ne doit changer jusqu'à d inclus
    c2, f2 = close.copy(), feats.copy()
    c2[d + 1:] *= np.exp(np.random.default_rng(1).normal(0, 0.05, (T - d - 1, N))).astype(np.float32)
    f2[d + 1:] = np.random.default_rng(2).normal(size=f2[d + 1:].shape)
    mu2, sig2 = oof_predictions(c2, f2, **KW)
    np.testing.assert_array_equal(mu[:d + 1], mu2[:d + 1])
    np.testing.assert_array_equal(sig[:d + 1], sig2[:d + 1])
    assert not np.array_equal(mu[d + 1:], mu2[d + 1:])


def test_augment_feature_layout(monkeypatch):
    import src.models.forecast as fc
    close, feats = make_data()
    ds = dict(tickers=list("ABC"), close=close, features=feats, feature_names=[f"f{i}" for i in range(feats.shape[1])])
    monkeypatch.setattr(fc, "_cached", lambda ds: oof_predictions(ds["close"], ds["features"], **KW))
    a, o = augment(ds), augment_only(ds)
    assert a["features"].shape == (T, feats.shape[1] + 2 * N) and len(a["feature_names"]) == a["features"].shape[1]
    assert o["features"].shape == (T, 2 * N + 4) and o["feature_names"][-4:] == ds["feature_names"][-4:]
    assert ds["features"] is feats and len(ds["feature_names"]) == feats.shape[1]  # entrée non modifiée
