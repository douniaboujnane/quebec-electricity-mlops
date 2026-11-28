import logging
from pathlib import Path

import pandas as pd
import requests

from src.common import PROJECT_ROOT, load_config, save_parquet, setup_logging

logger = logging.getLogger("ingestion.hq_realtime")

COLONNE = "demande_mw"


def download_json(url, timeout_s):
    logger.info("telechargement_debut url=%s", url)
    r = requests.get(url, timeout=timeout_s)
    r.raise_for_status()
    payload = r.json()
    logger.info("telechargement_fin points=%d", len(payload.get("details", [])))
    return payload


def parse(payload, timezone_source):
    lignes = [
        (d["date"], (d.get("valeurs") or {}).get("demandeTotal"))
        for d in payload.get("details", [])
    ]
    df = pd.DataFrame(lignes, columns=["date", COLONNE]).dropna()
    heure_locale = pd.DatetimeIndex(pd.to_datetime(df["date"]))
    heure_locale = heure_locale.tz_localize(
        timezone_source, ambiguous="NaT", nonexistent="NaT"
    )
    df = pd.DataFrame(
        {COLONNE: df[COLONNE].astype(float).to_numpy()},
        index=heure_locale.tz_convert("UTC").rename("date"),
    )
    ignorees = int(df.index.isna().sum())
    if ignorees:
        logger.warning("heures_ambigues_ignorees n=%d", ignorees)
    return df[df.index.notna()].sort_index()


def load_archive(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(
            {COLONNE: pd.Series(dtype=float)},
            index=pd.DatetimeIndex([], tz="UTC", name="date"),
        )
    return pd.read_parquet(path)


def merge(archive, nouveau):
    combine = pd.concat([archive, nouveau])
    combine = combine[~combine.index.duplicated(keep="last")]
    return combine.sort_index()


def run_archive(cfg, racine=PROJECT_ROOT):
    payload = download_json(cfg["url"], cfg["timeout_s"])
    nouveau = parse(payload, cfg["timezone_source"])
    chemin = racine / cfg["archive_path"]
    archive = load_archive(chemin)
    resultat = merge(archive, nouveau)
    save_parquet(resultat, chemin)
    logger.info(
        "archivage_fin fichier=%s avant=%d apres=%d ajoutees=%d debut=%s fin=%s",
        chemin,
        len(archive),
        len(resultat),
        len(resultat) - len(archive),
        resultat.index.min(),
        resultat.index.max(),
    )
    return resultat


def main():
    setup_logging()
    try:
        cfg = load_config("realtime")["realtime"]
        run_archive(cfg)
    except Exception:
        logger.exception("archivage_echec")
        raise


if __name__ == "__main__":
    main()
