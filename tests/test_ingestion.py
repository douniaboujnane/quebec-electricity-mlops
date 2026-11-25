import pytest
import requests

from src.ingestion import hq_demand
from src.ingestion.hq_demand import build_url_config


def test_build_good_url():
    config = {
        "ingestion": {
            "base_url": "https://exemple.test/api",
            "dataset_id": "mon-dataset",
            "dataset_format": "parquet",
        }
    }

    url = build_url_config(config)

    assert url == "https://exemple.test/api/mon-dataset/exports/parquet"


@pytest.mark.parametrize("cle_manquante", ["base_url", "dataset_id", "dataset_format"])
def test_build_url_config_cle_manquante_leve_keyerror(cle_manquante):
    config = {
        "ingestion": {
            "base_url": "https://exemple.test/api",
            "dataset_id": "mon-dataset",
            "dataset_format": "parquet",
        }
    }
    del config["ingestion"][cle_manquante]

    with pytest.raises(KeyError):
        build_url_config(config)


# --- download_dataset : on remplace requests.get par un faux (aucun appel réseau) ---


def make_config():
    return {
        "ingestion": {
            "base_url": "https://exemple.test/api",
            "dataset_id": "mon-dataset",
            "dataset_format": "parquet",
            "lang": "fr",
            "timezone": "UTC",
            "timeout_s": 60,
        }
    }


class FakeResponse:
    def __init__(self, status_code=200, content=b"faux contenu parquet"):
        self.status_code = status_code
        self.content = content

    def raise_for_status(self):
        # Même comportement que requests : erreur si le code HTTP est 4xx ou 5xx
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Server Error")


def test_download_dataset_appelle_la_bonne_url(monkeypatch):
    appels = {}

    def fake_get(url, params, timeout):
        appels["url"] = url
        appels["params"] = params
        appels["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(hq_demand.requests, "get", fake_get)

    r = hq_demand.download_dataset(make_config())

    assert appels["url"] == "https://exemple.test/api/mon-dataset/exports/parquet"
    assert appels["params"] == {"lang": "fr", "timezone": "UTC"}
    assert appels["timeout"] == 60
    assert r.content == b"faux contenu parquet"


def test_download_dataset_erreur_serveur_leve_httperror(monkeypatch):
    def fake_get(url, params, timeout):
        return FakeResponse(status_code=500)

    monkeypatch.setattr(hq_demand.requests, "get", fake_get)

    with pytest.raises(requests.HTTPError):
        hq_demand.download_dataset(make_config())


# --- save_raw : tmp_path est un dossier temporaire fourni par pytest (on ne touche pas au vrai data/raw) ---


def test_save_raw_ecrit_le_fichier_avec_le_bon_nom(tmp_path):
    config = make_config()
    config["ingestion"]["raw_data_folder"] = str(
        tmp_path / "data" / "raw"
    )  # dossier qui n'existe pas encore

    fichier = hq_demand.save_raw(b"octets du parquet", config)

    assert fichier == tmp_path / "data" / "raw" / "mon-dataset.parquet"
    assert fichier.read_bytes() == b"octets du parquet"


def test_save_raw_ne_laisse_pas_de_fichier_tmp(tmp_path):
    config = make_config()
    config["ingestion"]["raw_data_folder"] = str(tmp_path)

    hq_demand.save_raw(b"octets", config)

    assert list(tmp_path.glob("*.tmp")) == []


def test_save_raw_deux_executions_ecrasent_le_fichier(tmp_path):
    config = make_config()
    config["ingestion"]["raw_data_folder"] = str(tmp_path)

    hq_demand.save_raw(b"version 1", config)
    fichier = hq_demand.save_raw(b"version 2", config)

    assert fichier.read_bytes() == b"version 2"
    assert len(list(tmp_path.iterdir())) == 1
