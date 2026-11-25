import logging

import requests

from src.common import PROJECT_ROOT, load_config, setup_logging

logger = logging.getLogger("ingestion.hq_demand")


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
    setup_logging()
    try:
        config = load_config("ingestion")
        r = download_dataset(config)
        fichier = save_raw(r.content, config)
        logger.info("ingestion_fin fichier=%s", fichier)
    except Exception:
        logger.exception("ingestion_echec")
        raise


if __name__ == "__main__":
    main()
