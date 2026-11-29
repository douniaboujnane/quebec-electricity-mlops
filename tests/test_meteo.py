import pandas as pd
import pytest
import requests

from src.ingestion import meteo

VILLES = [
    {"nom": "montreal", "latitude": 45.5, "longitude": -73.57, "population": 3},
    {"nom": "quebec", "latitude": 46.81, "longitude": -71.21, "population": 1},
]


def reponse(temperatures, debut="2025-12-30T00:00"):
    temps = pd.date_range(debut, periods=len(temperatures), freq="h")
    return {
        "hourly": {
            "time": [t.strftime("%Y-%m-%dT%H:%M") for t in temps],
            "temperature_2m": temperatures,
        }
    }


def cfg():
    return {
        "archive_url": "https://exemple.test/archive",
        "forecast_url": "https://exemple.test/forecast",
        "timeout_s": 5,
        "variable": "temperature_2m",
        "debut": "2019-06-01",
        "fin": "2025-12-31",
        "prevision_jours": 3,
        "villes": VILLES,
    }


def test_to_frame_une_colonne_par_ville_en_utc():
    df = meteo.to_frame(
        [reponse([1.0, 2.0]), reponse([5.0, 6.0])], VILLES, "temperature_2m"
    )

    assert list(df.columns) == ["t_montreal", "t_quebec"]
    assert df.index[0] == pd.Timestamp("2025-12-30 00:00", tz="UTC")


def test_to_frame_nombre_de_reponses_different_leve_valueerror():
    with pytest.raises(ValueError):
        meteo.to_frame([reponse([1.0])], VILLES, "temperature_2m")


def test_temperature_ponderee_par_la_population():
    df = meteo.to_frame([reponse([-20.0]), reponse([0.0])], VILLES, "temperature_2m")

    resultat = meteo.weighted_temperature(df, VILLES)

    assert resultat.iloc[0] == pytest.approx(-15.0)


def test_temperature_ponderee_ignore_une_ville_manquante():
    df = meteo.to_frame([reponse([None]), reponse([-8.0])], VILLES, "temperature_2m")

    assert meteo.weighted_temperature(df, VILLES).iloc[0] == pytest.approx(-8.0)


class FakeResponse:
    def __init__(self, data, status_code=200):
        self._data, self.status_code = data, status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Server Error")

    def json(self):
        return self._data


def test_download_history_envoie_les_coordonnees_et_les_dates(monkeypatch):
    appels = {}

    def fake_get(url, params, timeout):
        appels.update(url=url, params=params)
        return FakeResponse([reponse([1.0]), reponse([2.0])])

    monkeypatch.setattr(meteo.requests, "get", fake_get)

    df = meteo.download_history(cfg())

    assert appels["url"] == "https://exemple.test/archive"
    assert appels["params"]["latitude"] == "45.5,46.81"
    assert appels["params"]["start_date"] == "2019-06-01"
    assert appels["params"]["timezone"] == "UTC"
    assert "temperature_ponderee" in df.columns


def test_download_forecast_erreur_serveur_leve_httperror(monkeypatch):
    monkeypatch.setattr(
        meteo.requests,
        "get",
        lambda url, params, timeout: FakeResponse({}, status_code=500),
    )

    with pytest.raises(requests.HTTPError):
        meteo.download_forecast(cfg())
