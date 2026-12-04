"""Alignement temporel des news (aucune news connue après la clôture de t ne doit servir à t) et features."""
import numpy as np
import pandas as pd

from src.data.news import align, news_features

# lun 6, mar 7, mer 8 ; ven 10 ; lun 13 janvier 2020 (jeudi 9 fermé pour l'exemple)
DATES = pd.DatetimeIndex(["2020-01-06", "2020-01-07", "2020-01-08", "2020-01-10", "2020-01-13"])


def _t(*stamps):
    return align(pd.to_datetime(list(stamps), utc=True), DATES)


def test_before_close_same_day():
    # 15h59 ET = 20h59 UTC en hiver -> connue à la clôture du jour même
    assert _t("2020-01-07 20:59:00").tolist() == [1]


def test_after_close_next_day():
    # 16h00 ET pile -> trop tard pour la clôture : jour de bourse suivant
    assert _t("2020-01-07 21:00:00", "2020-01-08 01:00:00").tolist() == [2, 2]


def test_closed_days_roll_forward():
    # jeudi 9 fermé et week-end -> prochain jour de bourse
    assert _t("2020-01-09 15:00:00", "2020-01-11 15:00:00", "2020-01-12 23:00:00").tolist() == [3, 4, 4]


def test_date_without_time_is_next_day():
    # 00:00:00 UTC = heure inconnue : supposée fin de journée -> jour de bourse strictement après la date
    assert _t("2020-01-07 00:00:00", "2020-01-10 00:00:00").tolist() == [2, 4]


def test_after_last_date_is_out_of_range():
    assert _t("2020-01-13 22:00:00").tolist() == [len(DATES)]


def test_news_features_causal_and_decay(tmp_path):
    dates = pd.bdate_range("2020-01-01", periods=300)
    raw = pd.DataFrame(0.0, index=dates, columns=["sum_A", "count_A"])
    raw.loc[dates[290], ["sum_A", "count_A"]] = [0.8, 2]  # 2 news, score moyen 0.4
    path = tmp_path / "d.csv"
    raw.rename_axis("date").to_csv(path)
    f, names = news_features(dates, ["A"], half_life=3, path=path)
    assert names == ["A_news_sent", "A_news_cnt", "A_news_has"]
    assert np.all(f[:290, 0] == 0) and np.all(f[:290, 2] == 0)  # rien avant la news
    assert f[290, 2] == 1 and f[291, 2] == 0
    # S/(N+1) : 0.8 / 3 le jour même, puis divisé par 2 en 3 jours (demi-vie) environ, vers 0
    np.testing.assert_allclose(f[290, 0], 0.8 / 3, rtol=1e-5)
    lam = 0.5 ** (1 / 3)
    np.testing.assert_allclose(f[293, 0], 0.8 * lam**3 / (2 * lam**3 + 1), rtol=1e-5)
    assert np.all(np.diff(f[290:, 0]) < 0) and f[-1, 0] > 0
    assert np.isfinite(f).all()
