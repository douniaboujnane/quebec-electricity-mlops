import io
import logging
import os
import subprocess
from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import create_engine

from src.common import PROJECT_ROOT, load_config, setup_logging
from src.serving.predict_daily import heures_du_jour, to_hourly

logger = logging.getLogger("monitoring.load_metrics")

COLONNES_COMPARAISON = [
    "date",
    "jour_cible",
    "prediction_mw",
    "reel_mw",
    "ecart_mw",
    "version_modele",
    "source_temperature",
    "temperature_ponderee",
    "lag_24h",
    "cree_le",
]


def read_from_branch(branche, chemin, racine=PROJECT_ROOT):
    subprocess.run(
        [
            "git",
            "fetch",
            "origin",
            f"+refs/heads/{branche}:refs/remotes/origin/{branche}",
        ],
        cwd=racine,
        check=True,
        capture_output=True,
    )
    contenu = subprocess.run(
        ["git", "show", f"origin/{branche}:{chemin}"],
        cwd=racine,
        check=True,
        capture_output=True,
    ).stdout
    return pd.read_parquet(io.BytesIO(contenu))


def hourly_comparison(predictions, horaire):
    reel = horaire.rename("reel_mw")
    reel.index = pd.DatetimeIndex(reel.index).as_unit("ns")
    predictions = predictions.copy()
    predictions.index = pd.DatetimeIndex(predictions.index, name="date").as_unit("ns")
    for colonne in ["source_temperature", "temperature_ponderee", "lag_24h"]:
        if colonne not in predictions:
            predictions[colonne] = None
    comparaison = predictions.join(reel, how="left")
    comparaison["ecart_mw"] = comparaison["prediction_mw"] - comparaison["reel_mw"]
    comparaison["cree_le"] = pd.to_datetime(comparaison["cree_le"], utc=True)
    return comparaison.reset_index()[COLONNES_COMPARAISON]


def daily_evaluation(comparaison, timezone_locale):
    mesurees = comparaison.dropna(subset=["reel_mw"]).copy()
    colonnes = ["jour", "mae_mw", "mape_pct", "biais_mw", "heures", "version_modele"]
    if mesurees.empty:
        return pd.DataFrame(columns=colonnes)
    mesurees["jour"] = mesurees["date"].dt.tz_convert(timezone_locale).dt.date
    mesurees["erreur_abs"] = mesurees["ecart_mw"].abs()
    mesurees["erreur_rel"] = mesurees["erreur_abs"] / mesurees["reel_mw"]
    par_jour = mesurees.groupby("jour").agg(
        mae_mw=("erreur_abs", "mean"),
        mape_pct=("erreur_rel", "mean"),
        biais_mw=("ecart_mw", "mean"),
        heures=("erreur_abs", "size"),
        version_modele=("version_modele", "first"),
    )
    par_jour["mape_pct"] *= 100
    attendues = [len(heures_du_jour(jour, timezone_locale)) for jour in par_jour.index]
    completes = par_jour[par_jour["heures"] == attendues]
    logger.info(
        "evaluation jours_complets=%d jours_partiels_ignores=%d",
        len(completes),
        len(par_jour) - len(completes),
    )
    return completes.reset_index()[colonnes]


def pipeline_status(archive, predictions, maintenant=None):
    maintenant = maintenant or datetime.now(UTC)
    mesures = archive["demande_mw"].dropna()
    return pd.DataFrame(
        [
            {
                "maj_le": pd.Timestamp(maintenant),
                "derniere_mesure": mesures.index.max(),
                "dernier_jour_cible": pd.to_datetime(predictions["jour_cible"])
                .max()
                .date(),
                "derniere_prevision_creee": pd.to_datetime(
                    predictions["cree_le"], utc=True
                ).max(),
            }
        ]
    )


def write_tables(engine, tables):
    with engine.begin() as connexion:
        for nom, df in tables.items():
            df.to_sql(nom, connexion, if_exists="replace", index=False)
            logger.info("table_ecrite nom=%s lignes=%d", nom, len(df))


def main():
    setup_logging()
    try:
        cfg = load_config("monitoring")["monitoring"]
        cfg_pr = load_config("prediction")["prediction"]
        tz = cfg["timezone_locale"]

        archive = read_from_branch(cfg_pr["archive_branch"], cfg_pr["archive_path"])
        predictions = read_from_branch(
            cfg_pr["archive_branch"], cfg_pr["predictions_path"]
        )
        comparaison = hourly_comparison(predictions, to_hourly(archive))

        tables = {
            cfg["tables"]["comparaison"]: comparaison,
            cfg["tables"]["evaluation"]: daily_evaluation(comparaison, tz),
            cfg["tables"]["etat"]: pipeline_status(archive, predictions),
        }
        engine = create_engine(os.environ.get("MONITORING_DB_URL", cfg["database_url"]))
        write_tables(engine, tables)
        logger.info("chargement_fin")
    except Exception:
        logger.exception("chargement_echec")
        raise


if __name__ == "__main__":
    main()
