import argparse
import logging
import time

import pandas as pd
import requests

from src.common import PROJECT_ROOT, load_config, save_parquet, setup_logging

logger = logging.getLogger("ingestion.meteo")

COLONNE = "temperature_ponderee"


def erreur_temporaire(erreur):
    if isinstance(erreur, requests.HTTPError):
        statut = erreur.response.status_code if erreur.response is not None else None
        return statut is None or statut == 429 or statut >= 500
    return isinstance(erreur, (requests.Timeout, requests.ConnectionError))


def get_with_retry(url, params, timeout_s, tentatives=1, attente_s=0):
    for tentative in range(1, tentatives + 1):
        try:
            r = requests.get(url, params=params, timeout=timeout_s)
            r.raise_for_status()
            return r
        except requests.RequestException as erreur:
            if tentative == tentatives or not erreur_temporaire(erreur):
                raise
            logger.warning(
                "tentative_echec url=%s tentative=%d/%d erreur=%s",
                url,
                tentative,
                tentatives,
                erreur,
            )
            time.sleep(attente_s * tentative)


def fetch(url, villes, variable, timeout_s, tentatives=1, attente_s=0, **params):
    requete = {
        "latitude": ",".join(str(v["latitude"]) for v in villes),
        "longitude": ",".join(str(v["longitude"]) for v in villes),
        "hourly": variable,
        "timezone": "UTC",
        **params,
    }
    logger.info("telechargement_debut url=%s villes=%d", url, len(villes))
    r = get_with_retry(url, requete, timeout_s, tentatives, attente_s)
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
        tentatives=cfg.get("tentatives", 1),
        attente_s=cfg.get("attente_s", 0),
        forecast_days=cfg["prevision_jours"],
        past_days=cfg.get("jours_passes", 0),
    )
    df = build_meteo(reponses, cfg)
    logger.info("prevision_meteo_fin heures=%d fin=%s", len(df), df.index.max())
    return df[COLONNE]


def download_previous_runs(cfg, jours_passes):
    observee = cfg["variable"]
    prevue_veille = f"{cfg['variable']}_previous_day1"
    reponses = fetch(
        cfg["previous_runs_url"],
        cfg["villes"],
        f"{observee},{prevue_veille}",
        cfg["timeout_s"],
        tentatives=cfg.get("tentatives", 1),
        attente_s=cfg.get("attente_s", 0),
        past_days=jours_passes,
        forecast_days=1,
    )
    temperatures = pd.DataFrame(
        {
            nom: weighted_temperature(
                to_frame(reponses, cfg["villes"], variable), cfg["villes"]
            )
            for nom, variable in [
                ("temperature_observee", observee),
                ("temperature_prevue_veille", prevue_veille),
            ]
        }
    )
    logger.info(
        "temperatures_passees_fin heures=%d debut=%s fin=%s",
        len(temperatures),
        temperatures.index.min(),
        temperatures.index.max(),
    )
    return temperatures


def build_normals(temperature, timezone_locale):
    locale = temperature.dropna().index.tz_convert(timezone_locale)
    valeurs = temperature.dropna().to_numpy()
    df = pd.DataFrame({"mois": locale.month, "heure": locale.hour, COLONNE: valeurs})
    return df.groupby(["mois", "heure"], as_index=False)[COLONNE].mean().round(2)


def normal_temperature(normales, heures, timezone_locale):
    locale = heures.tz_convert(timezone_locale)
    cles = pd.MultiIndex.from_arrays([locale.month, locale.hour])
    table = normales.set_index(["mois", "heure"])[COLONNE]
    valeurs = table.reindex(cles).to_numpy()
    if pd.isna(valeurs).any():
        raise ValueError("normale de température manquante pour certaines heures")
    return pd.Series(valeurs, index=heures, name=COLONNE)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--normales", action="store_true")
    args = parser.parse_args(argv)
    setup_logging()
    try:
        cfg = load_config("meteo")["meteo"]
        if args.normales:
            historique = pd.read_parquet(PROJECT_ROOT / cfg["historique_path"])
            tz = load_config("features")["features"]["timezone_locale"]
            normales = build_normals(historique[COLONNE], tz)
            fichier = PROJECT_ROOT / cfg["normales_path"]
            normales.to_csv(fichier, index=False)
            logger.info("normales_fin fichier=%s lignes=%d", fichier, len(normales))
            return
        df = download_history(cfg)
        fichier = save_parquet(df, PROJECT_ROOT / cfg["historique_path"])
        logger.info("meteo_fin fichier=%s", fichier)
    except Exception:
        logger.exception("meteo_echec")
        raise


if __name__ == "__main__":
    main()
