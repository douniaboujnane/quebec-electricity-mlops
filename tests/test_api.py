import pytest
from fastapi.testclient import TestClient

from src.serving.api import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def heure(date="2026-11-30T07:00:00-05:00", lag=22000.0, temperature=-12.0):
    return {"date": date, "lag_24h": lag, "temperature_ponderee": temperature}


def test_health_donne_la_version_du_modele(client):
    reponse = client.get("/health")

    assert reponse.status_code == 200
    assert reponse.json()["status"] == "ok"
    assert reponse.json()["version_modele"]


def test_model_liste_les_variables(client):
    variables = client.get("/model").json()["variables"]

    assert "heure" in variables
    assert "lag_24h" in variables


def test_predict_renvoie_une_prevision_par_heure_en_utc(client):
    reponse = client.post(
        "/predict",
        json={"heures": [heure(), heure(date="2026-11-30T08:00:00-05:00")]},
    )

    corps = reponse.json()
    assert reponse.status_code == 200
    assert len(corps["previsions"]) == 2
    assert corps["previsions"][0]["date"].startswith("2026-11-30T12:00:00")
    assert 5000 < corps["previsions"][0]["prediction_mw"] < 50000


def test_predict_meme_instant_dans_deux_fuseaux_donne_la_meme_prevision(client):
    local = client.post("/predict", json={"heures": [heure()]}).json()
    utc = client.post(
        "/predict", json={"heures": [heure(date="2026-11-30T12:00:00Z")]}
    ).json()

    assert (
        local["previsions"][0]["prediction_mw"] == utc["previsions"][0]["prediction_mw"]
    )


def test_predict_date_sans_fuseau_refusee(client):
    reponse = client.post(
        "/predict", json={"heures": [heure(date="2026-11-30T07:00:00")]}
    )

    assert reponse.status_code == 422
    assert "fuseau" in reponse.text


@pytest.mark.parametrize("temperature", [-80.0, 60.0])
def test_predict_temperature_absurde_refusee(client, temperature):
    reponse = client.post("/predict", json={"heures": [heure(temperature=temperature)]})

    assert reponse.status_code == 422


def test_predict_liste_vide_refusee(client):
    assert client.post("/predict", json={"heures": []}).status_code == 422


def test_predict_lag_negatif_refuse(client):
    assert (
        client.post("/predict", json={"heures": [heure(lag=-5.0)]}).status_code == 422
    )


def valeur(texte, nom):
    for ligne in texte.splitlines():
        if ligne.startswith((nom + " ", nom + "{")):
            return float(ligne.rsplit(" ", 1)[1])
    return 0.0


@pytest.fixture
def client_neuf():
    with TestClient(create_app()) as c:
        yield c


def test_metrics_expose_le_modele_servi(client_neuf):
    texte = client_neuf.get("/metrics").text

    assert "api_modele_info{version=" in texte


def test_metrics_compte_les_predictions(client_neuf):
    client_neuf.post("/predict", json={"heures": [heure(), heure()]})
    texte = client_neuf.get("/metrics").text

    assert valeur(texte, "api_heures_predites_total") == 2
    assert (
        valeur(texte, 'api_requetes_total{code="200",methode="POST",route="/predict"}')
        == 1
    )
    assert valeur(texte, "api_inference_secondes_count") == 1


def test_metrics_compte_les_rejets_par_champ(client_neuf):
    client_neuf.post("/predict", json={"heures": [heure(temperature=99.0)]})
    texte = client_neuf.get("/metrics").text

    assert (
        valeur(texte, 'api_rejets_validation_total{champ="temperature_ponderee"}') == 1
    )
    assert (
        valeur(texte, 'api_requetes_total{code="422",methode="POST",route="/predict"}')
        == 1
    )


def test_metrics_route_inconnue_regroupee(client_neuf):
    client_neuf.get("/nimporte/quoi")
    texte = client_neuf.get("/metrics").text

    assert 'route="non_trouvee"' in texte
    assert "/nimporte" not in texte
