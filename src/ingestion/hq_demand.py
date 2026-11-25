import logging
from pathlib import Path

import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("ingestion.hq_demand")


def load_config(file_path):
    with open(file=file_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def build_url_config(config):
    cfg = config["ingestion"]
    base_url = cfg["base_url"]
    dataset_id = cfg["dataset_id"]
    dataset_format = cfg["dataset_format"]
    return f"{base_url}/{dataset_id}/exports/{dataset_format}"


def download_dataset(config):
    url = build_url_config(config)
    logger.info("telechargement_debut url=%s", url)
    cfg = config["ingestion"]
    payload = {"lang": cfg["lang"], "timezone": cfg["timezone"]}
    r = requests.get(url, params=payload, timeout=cfg["timeout_s"])
    r.raise_for_status()
    logger.info("telechargement_fin octets=%d", len(r.content))
    return r


def save_raw(content, config):
    cfg = config["ingestion"]
    dossier = PROJECT_ROOT / cfg["raw_data_folder"]
    dossier.mkdir(parents=True, exist_ok=True)

    fichier = dossier / f"{cfg['dataset_id']}.{cfg['dataset_format']}"
    tmp = fichier.with_suffix(".tmp")

    tmp.write_bytes(content)
    tmp.replace(fichier)
    logger.info("ecriture_fin fichier=%s", fichier)
    return fichier


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    try:
        config = load_config(PROJECT_ROOT / "configs" / "ingestion.yaml")
        r = download_dataset(config)
        fichier = save_raw(r.content, config)
        logger.info("ingestion_fin fichier=%s", fichier)
    except Exception:
        logger.exception("ingestion_echec")
        raise


if __name__ == "__main__":
    main()
