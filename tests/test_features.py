import pandas as pd
import pytest

from src.features import build_features as bf


def serie_horaire(debut, n, valeurs=None):
    index = pd.date_range(debut, periods=n, freq="h", tz="UTC", name="date")
    valeurs = valeurs if valeurs is not None else [float(i) for i in range(n)]
    return pd.DataFrame({"demande_mw": valeurs}, index=index)


def test_add_calendar_change_de_jour_a_minuit_heure_du_quebec():
    df = serie_horaire("2019-07-01 03:00", 2)

    resultat = bf.add_calendar(df, "America/Toronto", "QC")

    dimanche_23h, lundi_0h = resultat.iloc[0], resultat.iloc[1]
    assert (
        dimanche_23h["heure"],
        dimanche_23h["jour_semaine"],
        dimanche_23h["mois"],
    ) == (23, 6, 6)
    assert (lundi_0h["heure"], lundi_0h["jour_semaine"], lundi_0h["mois"]) == (0, 0, 7)


def test_add_calendar_heure_d_hiver_utc_moins_5():
    df = serie_horaire("2020-01-15 12:00", 1)

    resultat = bf.add_calendar(df, "America/Toronto", "QC")

    assert resultat["heure"].iloc[0] == 7


def test_add_calendar_fete_du_canada_commence_a_minuit_locale():
    df = serie_horaire("2019-07-01 03:00", 2)

    resultat = bf.add_calendar(df, "America/Toronto", "QC")

    assert list(resultat["ferie"]) == [0, 1]


def test_add_calendar_saint_jean_feriee_au_quebec():
    df = serie_horaire("2024-06-24 16:00", 1)

    resultat = bf.add_calendar(df, "America/Toronto", "QC")

    assert resultat["ferie"].iloc[0] == 1


def test_add_calendar_civic_holiday_ontarien_non_ferie_au_quebec():
    df = serie_horaire("2024-08-05 16:00", 1)

    resultat = bf.add_calendar(df, "America/Toronto", "QC")

    assert resultat["ferie"].iloc[0] == 0


def test_add_lags_decale_de_24_heures():
    df = serie_horaire("2020-01-01 00:00", 30)

    resultat = bf.add_lags(df, [24], horizon_heures=24)

    assert resultat["lag_24h"].iloc[24] == resultat["demande_mw"].iloc[0]
    assert resultat["lag_24h"].iloc[:24].isna().all()


@pytest.mark.parametrize("lag_interdit", [1, 12, 23])
def test_add_lags_refuse_un_lag_plus_court_que_l_horizon(lag_interdit):
    df = serie_horaire("2020-01-01 00:00", 30)

    with pytest.raises(ValueError):
        bf.add_lags(df, [lag_interdit, 24], horizon_heures=24)


def test_build_features_retire_les_168_premieres_heures_sans_nan():
    df = serie_horaire("2020-01-01 00:00", 200)

    resultat = bf.build_features(df, "America/Toronto", "QC", [24, 168], 24)

    assert len(resultat) == 200 - 168
    assert resultat.isna().sum().sum() == 0
    assert list(resultat.columns) == [
        "demande_mw",
        "heure",
        "jour_semaine",
        "mois",
        "ferie",
        "lag_24h",
        "lag_168h",
    ]


def test_build_features_ajoute_la_temperature_a_la_bonne_heure():
    df = serie_horaire("2020-01-01 00:00", 30)
    index = pd.date_range("2020-01-01 00:00", periods=30, freq="h", tz="UTC")
    meteo = pd.DataFrame(
        {"temperature_ponderee": [-float(i) for i in range(30)]}, index=index
    )

    resultat = bf.build_features(df, "America/Toronto", "QC", [24], 24, meteo=meteo)

    assert resultat["temperature_ponderee"].iloc[0] == -24.0
    assert resultat.isna().sum().sum() == 0


def test_build_features_heure_sans_meteo_retiree():
    df = serie_horaire("2020-01-01 00:00", 30)
    index = pd.date_range("2020-01-01 00:00", periods=28, freq="h", tz="UTC")
    meteo = pd.DataFrame({"temperature_ponderee": 0.0}, index=index)

    resultat = bf.build_features(df, "America/Toronto", "QC", [24], 24, meteo=meteo)

    assert len(resultat) == 4
