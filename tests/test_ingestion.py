import pytest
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
