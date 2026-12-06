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


def test_get_with_retry_reussit_a_la_deuxieme_tentative(monkeypatch):
    reponses = iter([requests.Timeout("lent"), FakeResponse({"ok": True})])

    def fake_get(url, params, timeout):
        valeur = next(reponses)
        if isinstance(valeur, Exception):
            raise valeur
        return valeur

    monkeypatch.setattr(meteo.requests, "get", fake_get)
    monkeypatch.setattr(meteo.time, "sleep", lambda s: None)

    r = meteo.get_with_retry("https://exemple.test", {}, 5, tentatives=3)

    assert r.json() == {"ok": True}


def test_get_with_retry_abandonne_apres_toutes_les_tentatives(monkeypatch):
    appels = []

    def fake_get(url, params, timeout):
        appels.append(url)
        raise requests.Timeout("lent")

    monkeypatch.setattr(meteo.requests, "get", fake_get)
    monkeypatch.setattr(meteo.time, "sleep", lambda s: None)

    with pytest.raises(requests.Timeout):
        meteo.get_with_retry("https://exemple.test", {}, 5, tentatives=3)
    assert len(appels) == 3


def test_get_with_retry_ne_reessaie_pas_une_erreur_client(monkeypatch):
    appels = []

    def fake_get(url, params, timeout):
        appels.append(url)
        reponse_404 = requests.Response()
        reponse_404.status_code = 404
        raise requests.HTTPError("404", response=reponse_404)

    monkeypatch.setattr(meteo.requests, "get", fake_get)
    monkeypatch.setattr(meteo.time, "sleep", lambda s: None)

    with pytest.raises(requests.HTTPError):
        meteo.get_with_retry("https://exemple.test", {}, 5, tentatives=3)
    assert len(appels) == 1


def test_build_normals_moyenne_par_mois_et_heure_locale():
    index = pd.DatetimeIndex(
        ["2024-01-10 05:00", "2025-01-20 05:00", "2025-07-01 16:00"], tz="UTC"
    )
    temperature = pd.Series([-10.0, -20.0, 25.0], index=index)

    normales = meteo.build_normals(temperature, "America/Toronto")

    janvier_minuit = normales.query("mois == 1 and heure == 0")
    assert janvier_minuit["temperature_ponderee"].item() == -15.0
    assert len(normales) == 2


def test_normal_temperature_donne_une_valeur_par_heure():
    normales = pd.DataFrame(
        {"mois": [12, 12], "heure": [0, 1], "temperature_ponderee": [-8.0, -9.0]}
    )
    heures = pd.DatetimeIndex(["2026-12-02 05:00", "2026-12-02 06:00"], tz="UTC")

    serie = meteo.normal_temperature(normales, heures, "America/Toronto")

    assert serie.tolist() == [-8.0, -9.0]
    assert serie.index.equals(heures)


def test_normal_temperature_heure_absente_leve_valueerror():
    normales = pd.DataFrame(
        {"mois": [12], "heure": [0], "temperature_ponderee": [-8.0]}
    )
    heures = pd.DatetimeIndex(["2026-12-02 06:00"], tz="UTC")

    with pytest.raises(ValueError):
        meteo.normal_temperature(normales, heures, "America/Toronto")


def test_download_forecast_demande_aussi_les_jours_passes(monkeypatch):
    appels = {}

    def fake_get(url, params, timeout):
        appels.update(params=params)
        return FakeResponse([reponse([1.0]), reponse([2.0])])

    monkeypatch.setattr(meteo.requests, "get", fake_get)

    meteo.download_forecast({**cfg(), "jours_passes": 1})

    assert appels["params"]["past_days"] == 1
    assert appels["params"]["forecast_days"] == 3


def reponse_runs(observee, prevue, debut="2026-12-05T05:00"):
    donnees = reponse(observee, debut)
    donnees["hourly"]["temperature_2m_previous_day1"] = prevue
    return donnees


def test_download_previous_runs_donne_observee_et_prevue_la_veille(monkeypatch):
    appels = {}

    def fake_get(url, params, timeout):
        appels.update(url=url, params=params)
        return FakeResponse(
            [
                reponse_runs([-15.0, -16.0], [-8.0, -9.0]),
                reponse_runs([-15.0, -16.0], [-8.0, -9.0]),
            ]
        )

    monkeypatch.setattr(meteo.requests, "get", fake_get)
    config = {**cfg(), "previous_runs_url": "https://exemple.test/runs"}

    temperatures = meteo.download_previous_runs(config, 8)

    assert appels["url"] == "https://exemple.test/runs"
    assert appels["params"]["hourly"] == "temperature_2m,temperature_2m_previous_day1"
    assert appels["params"]["past_days"] == 8
    assert temperatures["temperature_observee"].tolist() == [-15.0, -16.0]
    assert temperatures["temperature_prevue_veille"].tolist() == [-8.0, -9.0]
