from datetime import date

import numpy as np
import pandas as pd
import pytest
import requests

from src.serving import predict_daily as pdl

TZ = "America/Toronto"


def quarts_d_heure(debut_local, fin_local, valeur=1000.0):
    index = pd.date_range(debut_local, fin_local, freq="15min", tz=TZ).tz_convert("UTC")
    return pd.DataFrame({"demande_mw": valeur}, index=index.rename("date"))


def test_to_hourly_moyenne_les_4_quarts_d_heure_etiquetee_a_la_fin():
    index = pd.date_range(
        "2026-11-27 05:15", periods=4, freq="15min", tz="UTC", name="date"
    )
    df = pd.DataFrame({"demande_mw": [10.0, 20.0, 30.0, 40.0]}, index=index)

    horaire = pdl.to_hourly(df)

    assert list(horaire.index) == [pd.Timestamp("2026-11-27 06:00", tz="UTC")]
    assert horaire.iloc[0] == 25.0


def test_to_hourly_ignore_une_heure_incomplete():
    index = pd.date_range(
        "2026-11-27 05:15", periods=3, freq="15min", tz="UTC", name="date"
    )
    df = pd.DataFrame({"demande_mw": [10.0, 20.0, 30.0]}, index=index)

    assert pdl.to_hourly(df).empty


def test_heures_du_jour_donne_24_heures_locales_en_utc():
    heures = pdl.heures_du_jour(date(2026, 11, 28), TZ)

    assert len(heures) == 24
    assert heures[0] == pd.Timestamp("2026-11-28 05:00", tz="UTC")


def test_heures_du_jour_jour_du_recul_de_l_heure_a_25_heures():
    assert len(pdl.heures_du_jour(date(2026, 11, 1), TZ)) == 25


def test_dernier_jour_complet_ignore_la_journee_en_cours():
    df = quarts_d_heure("2026-11-26 23:15", "2026-11-28 17:30")
    horaire = pdl.to_hourly(df)

    assert pdl.dernier_jour_complet(horaire, TZ) == date(2026, 11, 27)


def test_dernier_jour_complet_sans_journee_complete_leve_valueerror():
    horaire = pdl.to_hourly(quarts_d_heure("2026-11-28 00:15", "2026-11-28 17:30"))

    with pytest.raises(ValueError):
        pdl.dernier_jour_complet(horaire, TZ)


def test_build_prediction_features_utilise_la_veille_pour_lag_24h():
    df = quarts_d_heure("2026-11-26 23:15", "2026-11-27 23:00")
    df["demande_mw"] = np.arange(len(df), dtype=float)
    horaire = pdl.to_hourly(df)

    X = pdl.build_prediction_features(horaire, date(2026, 11, 28), TZ, "QC")

    assert len(X) == 24
    assert list(X["heure"]) == list(range(24))
    assert (
        X["lag_24h"].iloc[0] == horaire.loc[pd.Timestamp("2026-11-27 05:00", tz="UTC")]
    )


def test_build_prediction_features_veille_incomplete_leve_valueerror():
    horaire = pdl.to_hourly(quarts_d_heure("2026-11-27 00:15", "2026-11-27 12:00"))

    with pytest.raises(ValueError):
        pdl.build_prediction_features(horaire, date(2026, 11, 28), TZ, "QC")


class ModeleFactice:
    def predict(self, X):
        return X["lag_24h"].to_numpy() + 1


def test_predict_trace_la_version_et_le_jour_cible():
    horaire = pdl.to_hourly(
        quarts_d_heure("2026-11-26 23:15", "2026-11-27 23:00", 500.0)
    )
    X = pdl.build_prediction_features(horaire, date(2026, 11, 28), TZ, "QC")

    predictions = pdl.predict(ModeleFactice(), X, ["lag_24h"], "2", date(2026, 11, 28))

    assert (predictions["prediction_mw"] == 501.0).all()
    assert set(predictions["version_modele"]) == {"2"}
    assert set(predictions["jour_cible"]) == {"2026-11-28"}


def test_predict_garde_les_entrees_du_modele():
    horaire = pdl.to_hourly(
        quarts_d_heure("2026-11-26 23:15", "2026-11-27 23:00", 500.0)
    )
    temperature = pd.Series(-12.5, index=pdl.heures_du_jour(date(2026, 11, 28), TZ))
    X = pdl.build_prediction_features(
        horaire, date(2026, 11, 28), TZ, "QC", temperature
    )
    variables = ["heure", "lag_24h", "temperature_ponderee"]

    predictions = pdl.predict(ModeleFactice(), X, variables, "3", date(2026, 11, 28))

    assert (predictions["temperature_ponderee"] == -12.5).all()
    assert (predictions["lag_24h"] == 500.0).all()
    assert predictions["heure"].tolist() == list(range(24))


def test_merge_predictions_ne_remplace_jamais_une_prevision_publiee():
    index = pd.date_range(
        "2026-11-28 05:00", periods=2, freq="h", tz="UTC", name="date"
    )
    v1 = pd.DataFrame({"prediction_mw": [1.0, 2.0]}, index=index)
    v2 = pd.DataFrame({"prediction_mw": [3.0, 4.0]}, index=index)

    resultat = pdl.merge_predictions(v1, v2)

    assert list(resultat["prediction_mw"]) == [1.0, 2.0]


def test_merge_predictions_ajoute_un_nouveau_jour():
    jour_1 = pd.date_range(
        "2026-11-28 05:00", periods=2, freq="h", tz="UTC", name="date"
    )
    jour_2 = pd.date_range(
        "2026-11-29 05:00", periods=2, freq="h", tz="UTC", name="date"
    )
    v1 = pd.DataFrame({"prediction_mw": [1.0, 2.0]}, index=jour_1)
    v2 = pd.DataFrame({"prediction_mw": [3.0, 4.0]}, index=jour_2)

    resultat = pdl.merge_predictions(v1, v2)

    assert list(resultat["prediction_mw"]) == [1.0, 2.0, 3.0, 4.0]


def test_evaluate_past_calcule_l_erreur_par_jour():
    index = pd.date_range(
        "2026-11-28 05:00", periods=2, freq="h", tz="UTC", name="date"
    )
    predictions = pd.DataFrame({"prediction_mw": [110.0, 90.0]}, index=index)
    reel = pd.Series([100.0, 100.0], index=index)

    resultat = pdl.evaluate_past(predictions, reel, TZ)

    assert resultat.loc[date(2026, 11, 28), "mae_mw"] == pytest.approx(10.0)
    assert resultat.loc[date(2026, 11, 28), "mape_pct"] == pytest.approx(10.0)
    assert resultat.loc[date(2026, 11, 28), "heures"] == 2


def test_build_prediction_features_ajoute_la_prevision_meteo():
    horaire = pdl.to_hourly(quarts_d_heure("2026-11-26 23:15", "2026-11-27 23:00"))
    heures = pdl.heures_du_jour(date(2026, 11, 28), TZ)
    temperature = pd.Series(-10.0, index=heures)

    X = pdl.build_prediction_features(
        horaire, date(2026, 11, 28), TZ, "QC", temperature
    )

    assert (X["temperature_ponderee"] == -10.0).all()


def test_build_prediction_features_meteo_incomplete_leve_valueerror():
    horaire = pdl.to_hourly(quarts_d_heure("2026-11-26 23:15", "2026-11-27 23:00"))
    heures = pdl.heures_du_jour(date(2026, 11, 28), TZ)[:12]
    temperature = pd.Series(-10.0, index=heures)

    with pytest.raises(ValueError):
        pdl.build_prediction_features(
            horaire, date(2026, 11, 28), TZ, "QC", temperature
        )


class Schema:
    def __init__(self, noms):
        self._noms = noms

    def input_names(self):
        return self._noms


class Metadonnees:
    def __init__(self, schema):
        self._schema = schema

    def get_input_schema(self):
        return self._schema


class ModeleAvecSchema:
    def __init__(self, schema):
        self.metadata = Metadonnees(schema)


def test_model_variables_suit_le_schema_du_modele_et_non_la_config():
    modele = ModeleAvecSchema(Schema(["heure", "lag_24h"]))

    assert pdl.model_variables(
        modele, ["heure", "lag_24h", "temperature_ponderee"]
    ) == [
        "heure",
        "lag_24h",
    ]


def test_model_variables_sans_schema_utilise_la_config():
    modele = ModeleAvecSchema(None)

    assert pdl.model_variables(modele, ["heure"]) == ["heure"]


def test_temperature_or_normal_utilise_la_prevision_si_disponible(monkeypatch):
    heures = pdl.heures_du_jour(date(2026, 12, 2), TZ)
    prevue = pd.Series(-5.0, index=heures)
    monkeypatch.setattr(pdl.meteo, "download_forecast", lambda cfg: prevue)

    temperature, source = pdl.temperature_or_normal({}, heures, TZ)

    assert source == "prevision"
    assert (temperature == -5.0).all()


def test_temperature_or_normal_se_replie_sur_la_normale(monkeypatch, tmp_path):
    heures = pdl.heures_du_jour(date(2026, 12, 2), TZ)

    def panne(cfg):
        raise requests.Timeout("open-meteo ne répond pas")

    monkeypatch.setattr(pdl.meteo, "download_forecast", panne)
    pd.DataFrame({"mois": 12, "heure": range(24), "temperature_ponderee": -7.5}).to_csv(
        tmp_path / "normales.csv", index=False
    )

    temperature, source = pdl.temperature_or_normal(
        {"normales_path": "normales.csv"}, heures, TZ, racine=tmp_path
    )

    assert source == "normale"
    assert len(temperature) == 24
    assert (temperature == -7.5).all()


def test_to_hourly_ignore_les_points_hors_grille_de_15_minutes():
    df = quarts_d_heure("2026-11-30 13:15", "2026-11-30 14:00", valeur=1000.0)
    decales = pd.date_range("2026-11-30 13:05", periods=4, freq="15min", tz=TZ)
    hors_grille = pd.DataFrame(
        {"demande_mw": 9999.0}, index=decales.tz_convert("UTC").rename("date")
    )

    horaire = pdl.to_hourly(pd.concat([df, hors_grille]).sort_index())

    assert len(horaire) == 1
    assert horaire.iloc[0] == 1000.0


def test_check_target_day_refuse_un_jour_passe():
    maintenant = pd.Timestamp("2026-12-01 19:43", tz=TZ)

    with pytest.raises(ValueError, match="déjà passé"):
        pdl.check_target_day(date(2026, 11, 30), TZ, maintenant)


def test_check_target_day_accepte_aujourd_hui_et_demain():
    maintenant = pd.Timestamp("2026-12-01 00:30", tz=TZ)

    pdl.check_target_day(date(2026, 12, 1), TZ, maintenant)
    pdl.check_target_day(date(2026, 12, 2), TZ, maintenant)


def heures_avec_trou(debut, fin, trou_debut, trou_fin):
    heures = pd.date_range(debut, fin, freq="h", tz="UTC", name="date")
    serie = pd.Series(range(len(heures)), index=heures, dtype=float)
    return serie.drop(serie.loc[trou_debut:trou_fin].index)


def test_fill_short_gaps_comble_un_trou_de_4_heures():
    horaire = heures_avec_trou(
        "2026-12-01 00:00", "2026-12-01 12:00", "2026-12-01 03:00", "2026-12-01 06:00"
    )

    comble = pdl.fill_short_gaps(horaire, "time", 4)

    assert len(comble) == 13
    assert comble.loc["2026-12-01 04:00"].item() == 4.0


def test_fill_short_gaps_laisse_un_trou_trop_long():
    horaire = heures_avec_trou(
        "2026-12-01 00:00", "2026-12-01 12:00", "2026-12-01 03:00", "2026-12-01 07:00"
    )

    comble = pdl.fill_short_gaps(horaire, "time", 4)

    assert len(comble) == 8
    assert not comble.index.isin(
        pd.date_range("2026-12-01 03:00", "2026-12-01 07:00", freq="h", tz="UTC")
    ).any()


def test_fill_short_gaps_rend_la_journee_complete():
    df = quarts_d_heure("2026-11-26 23:15", "2026-11-28 00:00")
    df = df.drop(df.loc["2026-11-27 20:15":"2026-11-27 23:00"].index)
    horaire = pdl.to_hourly(df)

    assert pdl.dernier_jour_complet(pdl.fill_short_gaps(horaire), TZ) == date(
        2026, 11, 27
    )


def test_already_published_detecte_le_jour_cible(tmp_path):
    chemin = tmp_path / "predictions.parquet"
    index = pd.date_range(
        "2026-12-03 05:00", periods=2, freq="h", tz="UTC", name="date"
    )
    pd.DataFrame(
        {"prediction_mw": [20000.0, 21000.0], "jour_cible": "2026-12-03"}, index=index
    ).to_parquet(chemin)

    assert pdl.already_published(chemin, date(2026, 12, 3))
    assert not pdl.already_published(chemin, date(2026, 12, 4))


def test_already_published_sans_fichier(tmp_path):
    assert not pdl.already_published(tmp_path / "absent.parquet", date(2026, 12, 3))
