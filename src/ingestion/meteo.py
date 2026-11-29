import logging

import pandas as pd
import requests

from src.common import PROJECT_ROOT, load_config, save_parquet, setup_logging

logger = logging.getLogger("ingestion.meteo")

COLONNE = "temperature_ponderee"


def fetch(url, villes, variable, timeout_s, **params):
    requete = {
        "latitude": ",".join(str(v["latitude"]) for v in villes),
        "longitude": ",".join(str(v["longitude"]) for v in villes),
        "hourly": variable,
        "timezone": "UTC",
        **params,
    }
    logger.info("telechargement_debut url=%s villes=%d", url, len(villes))
    r = requests.get(url, params=requete, timeout=timeout_s)
    r.raise_for_status()
    reponses = r.json()
    return reponses if isinstance(reponses, list) else [reponses]


def to_frame(reponses, villes, variable):
    if len(reponses) != len(villes):
        raise ValueError(f"{len(reponses)} réponses pour {len(villes)} villes")
    colonnes = {}
    for ville, reponse in zip(villes, reponses):
        index = pd.to_datetime(reponse["hourly"]["time"], utc=True)
        colonnes[f"t_{ville['nom']}"] = pd.Series(
            reponse["hourly"][variable], index=index, dtype=float
        )
    df = pd.DataFrame(colonnes)
    df.index.name = "date"
    return df


def weighted_temperature(df, villes):
    poids = pd.Series({f"t_{v['nom']}": float(v["population"]) for v in villes})
    valeurs = df[poids.index]
    present = valeurs.notna()
    numerateur = (valeurs.fillna(0.0) * poids).sum(axis=1)
    denominateur = (present * poids).sum(axis=1)
    return (numerateur / denominateur).where(denominateur > 0).rename(COLONNE)


def build_meteo(reponses, cfg):
    df = to_frame(reponses, cfg["villes"], cfg["variable"])
    df[COLONNE] = weighted_temperature(df, cfg["villes"])
    return df


def download_history(cfg):
    reponses = fetch(
        cfg["archive_url"],
        cfg["villes"],
        cfg["variable"],
        cfg["timeout_s"],
        start_date=cfg["debut"],
        end_date=cfg["fin"],
    )
    df = build_meteo(reponses, cfg)
    logger.info(
        "historique_fin heures=%d debut=%s fin=%s manquantes=%d",
        len(df),
        df.index.min(),
        df.index.max(),
        int(df[COLONNE].isna().sum()),
    )
    return df


def download_forecast(cfg):
    reponses = fetch(
        cfg["forecast_url"],
        cfg["villes"],
        cfg["variable"],
        cfg["timeout_s"],
        forecast_days=cfg["prevision_jours"],
    )
    df = build_meteo(reponses, cfg)
    logger.info("prevision_meteo_fin heures=%d fin=%s", len(df), df.index.max())
    return df[COLONNE]


def main():
    setup_logging()
    try:
        cfg = load_config("meteo")["meteo"]
        df = download_history(cfg)
        fichier = save_parquet(df, PROJECT_ROOT / cfg["historique_path"])
        logger.info("meteo_fin fichier=%s", fichier)
    except Exception:
        logger.exception("meteo_echec")
        raise


if __name__ == "__main__":
    main()
