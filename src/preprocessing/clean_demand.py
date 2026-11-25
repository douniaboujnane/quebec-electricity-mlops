import logging
from pathlib import Path

import pandas as pd

from src.common import PROJECT_ROOT, load_config, setup_logging

logger = logging.getLogger("preprocessing.clean_demand")


def load_raw(path):
    df = pd.read_parquet(path)
    logger.info("lecture_fin fichier=%s lignes=%d", path, len(df))
    return df


def deduplicate(df):
    n_doublons = int(df["date"].duplicated().sum())
    serie = df.groupby("date")["moyenne_mw"].mean().sort_index()
    logger.info("dedoublonnage doublons=%d", n_doublons)
    return serie


def fill_missing_hours(serie):
    heures_attendues = pd.date_range(serie.index.min(), serie.index.max(), freq="h")
    n_absentes = len(heures_attendues.difference(serie.index))
    serie = serie.reindex(heures_attendues)
    serie.index.name = "date"
    logger.info("heures_absentes ajoutees=%d", n_absentes)
    return serie


def clean(serie, start_date, method="time", limit=4):
    serie = serie.loc[start_date:]
    n_vides = int(serie.isna().sum())
    serie = serie.interpolate(method=method, limit=limit)
    n_restants = int(serie.isna().sum())
    logger.info("interpolation vides=%d comblees=%d", n_vides, n_vides - n_restants)
    if n_restants > 0:
        premieres = list(serie[serie.isna()].index[:5])
        raise ValueError(
            f"{n_restants} heure(s) vide(s) après interpolation (trou > {limit} h), ex. : {premieres}"
        )
    return serie


def save_processed(serie, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    serie.to_frame("demande_mw").to_parquet(tmp)
    tmp.replace(path)
    logger.info("ecriture_fin fichier=%s lignes=%d", path, len(serie))
    return path


def main():
    setup_logging()
    try:
        cfg = load_config("preprocessing")["preprocessing"]
        df = load_raw(PROJECT_ROOT / cfg["input_path"])
        serie = deduplicate(df)
        serie = fill_missing_hours(serie)
        serie = clean(
            serie,
            start_date=cfg["start_date"],
            method=cfg["interpolation_method"],
            limit=cfg["interpolation_limit"],
        )
        fichier = save_processed(serie, PROJECT_ROOT / cfg["output_path"])
        logger.info("preprocessing_fin fichier=%s", fichier)
    except Exception:
        logger.exception("preprocessing_echec")
        raise


if __name__ == "__main__":
    main()
