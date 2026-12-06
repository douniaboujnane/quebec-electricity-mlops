import json
from datetime import date

import pandas as pd
import pytest

from src.monitoring import drift_data as dd
from src.serving.predict_daily import heures_du_jour

TZ = "America/Toronto"
VARIABLES = ["heure", "lag_24h", "temperature_ponderee"]


class ModeleLineaire:
    metadata = None

    def predict(self, X):
        return (X["lag_24h"] - 100 * X["temperature_ponderee"]).to_numpy()


def features(debut, fin):
    index = pd.date_range(debut, fin, freq="h", tz="UTC", name="date")
    return pd.DataFrame(
        {
            "demande_mw": 21000.0,
            "heure": index.tz_convert(TZ).hour,
            "lag_24h": 20000.0,
            "temperature_ponderee": -5.0,
        },
        index=index,
    )


def test_period_frame_coupe_selon_les_dates_locales():
    df = features("2023-11-10", "2023-12-20")

    periode = dd.period_frame(
        df, "2023-11-15", "2023-12-15", TZ, ModeleLineaire(), VARIABLES
    )

    assert len(periode) == 31 * 24
    assert periode.index.tz_convert(TZ).date.min() == date(2023, 11, 15)
    assert periode.index.tz_convert(TZ).date.max() == date(2023, 12, 15)
    assert (periode["prediction_mw"] == 20500.0).all()


def test_period_frame_sans_donnees_leve_valueerror():
    with pytest.raises(ValueError):
        dd.period_frame(
            features("2023-11-10", "2023-11-12"),
            "2024-11-15",
            "2024-12-15",
            TZ,
            ModeleLineaire(),
            VARIABLES,
        )


def test_simulate_shift_decale_la_colonne_et_reprevoit():
    periode = dd.period_frame(
        features("2023-11-15 05:00", "2023-11-16 04:00"),
        "2023-11-15",
        "2023-11-15",
        TZ,
        ModeleLineaire(),
        VARIABLES,
    )

    simulee = dd.simulate_shift(
        periode, "temperature_ponderee", 6.0, ModeleLineaire(), VARIABLES
    )

    assert (simulee["temperature_ponderee"] == 1.0).all()
    assert (simulee["prediction_mw"] == 19900.0).all()
    assert (simulee["demande_mw"] == periode["demande_mw"]).all()
    assert (periode["temperature_ponderee"] == -5.0).all()


def journee(jour, valeur):
    return pd.Series(valeur, index=heures_du_jour(jour, TZ))


def test_production_frame_reconstruit_les_entrees_non_journalisees():
    jour = date(2026, 12, 5)
    horaire = pd.concat([journee(date(2026, 12, 4), 20000.0), journee(jour, 21500.0)])
    predictions = pd.DataFrame(
        {
            "prediction_mw": 20800.0,
            "jour_cible": str(jour),
            "version_modele": "3",
            "cree_le": "2026-12-05T05:38:00+00:00",
        },
        index=heures_du_jour(jour, TZ),
    )
    temperatures = pd.DataFrame(
        {"temperature_prevue_veille": -8.0, "temperature_observee": -15.0},
        index=heures_du_jour(jour, TZ),
    )

    production = dd.production_frame(
        predictions, horaire, temperatures, VARIABLES, TZ, "QC"
    )

    assert len(production) == 24
    assert (production["entrees"] == "reconstruites").all()
    assert (production["temperature_ponderee"] == -8.0).all()
    assert (production["lag_24h"] == 20000.0).all()
    assert (production["prediction_mw"] == 20800.0).all()
    assert (production["demande_mw"] == 21500.0).all()


def test_production_frame_garde_les_entrees_journalisees():
    jour = date(2026, 12, 7)
    horaire = pd.concat([journee(date(2026, 12, 6), 20000.0), journee(jour, 21500.0)])
    predictions = pd.DataFrame(
        {
            "prediction_mw": 20800.0,
            "jour_cible": str(jour),
            "version_modele": "3",
            "cree_le": "2026-12-07T05:38:00+00:00",
            "heure": range(24),
            "lag_24h": 19999.0,
            "temperature_ponderee": -3.5,
        },
        index=heures_du_jour(jour, TZ),
    )
    temperatures = pd.DataFrame(
        {"temperature_prevue_veille": [], "temperature_observee": []},
        index=pd.DatetimeIndex([], tz="UTC"),
    )

    production = dd.production_frame(
        predictions, horaire, temperatures, VARIABLES, TZ, "QC"
    )

    assert (production["entrees"] == "journalisees").all()
    assert (production["temperature_ponderee"] == -3.5).all()
    assert (production["lag_24h"] == 19999.0).all()


def test_production_frame_ignore_un_jour_sans_temperature():
    jour = date(2026, 12, 5)
    horaire = pd.concat([journee(date(2026, 12, 4), 20000.0), journee(jour, 21500.0)])
    predictions = pd.DataFrame(
        {
            "prediction_mw": 20800.0,
            "jour_cible": str(jour),
            "version_modele": "3",
            "cree_le": "2026-12-05T05:38:00+00:00",
        },
        index=heures_du_jour(jour, TZ),
    )
    temperatures = pd.DataFrame(
        {"temperature_prevue_veille": [], "temperature_observee": []},
        index=pd.DatetimeIndex([], tz="UTC"),
    )

    production = dd.production_frame(
        predictions, horaire, temperatures, VARIABLES, TZ, "QC"
    )

    assert production.empty


def test_write_datasets_ecrit_les_fichiers_et_le_manifeste(tmp_path):
    cfg = {
        "colonnes_derive": ["lag_24h"],
        "methode_numerique": "wasserstein",
        "seuil": 0.1,
    }
    jeux = {
        "reference_2023": ("reference", pd.DataFrame({"a": [1, 2]})),
        "test_2024": ("comparaison", pd.DataFrame({"a": [3]})),
    }

    dd.write_datasets(jeux, "reference_2023", tmp_path, VARIABLES, cfg)

    manifeste = json.loads((tmp_path / "manifeste.json").read_text(encoding="utf-8"))
    assert manifeste["reference"] == "reference_2023"
    assert manifeste["seuil"] == 0.1
    assert [j["lignes"] for j in manifeste["jeux"]] == [2, 1]
    assert (tmp_path / "test_2024.parquet").exists()
