import io
import logging
import os
import subprocess
from datetime import UTC, datetime

import pandas as pd
import requests
from mlflow.exceptions import MlflowException
from sqlalchemy import create_engine

from src.common import PROJECT_ROOT, load_config, setup_logging
from src.ingestion import meteo
from src.serving.export_champion import load_exported
from src.serving.predict_daily import (
    build_prediction_features,
    fill_short_gaps,
    heures_du_jour,
    model_variables,
    to_hourly,
)
from src.serving.schema import align_to_schema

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


def past_days_needed(predictions, maintenant=None, maximum=92):
    maintenant = maintenant or datetime.now(UTC)
    premier = pd.to_datetime(predictions["jour_cible"]).min().date()
    return min(maximum, (maintenant.date() - premier).days + 2)


def replay_errors(
    modele, variables, horaire, jour, temperature, timezone_locale, province
):
    try:
        X = build_prediction_features(
            horaire, jour, timezone_locale, province, temperature
        )
    except ValueError:
        return None
    reel = horaire.reindex(X.index)
    if reel.isna().any():
        return None
    prevu = modele.predict(align_to_schema(modele, X[variables]))
    erreur = (pd.Series(prevu, index=X.index) - reel).abs()
    return float(erreur.mean()), float((erreur / reel).mean() * 100)


def attribution(
    evaluation, horaire, temperatures, modele, variables, timezone_locale, province
):
    colonnes = [
        "jour",
        "mae_publiee",
        "mae_temperature_prevue",
        "mae_temperature_observee",
        "mape_publiee",
        "mape_temperature_prevue",
        "mape_temperature_observee",
        "ecart_temperature",
    ]
    temperatures = temperatures.copy()
    temperatures.index = pd.DatetimeIndex(temperatures.index).as_unit("ns")
    lignes = []
    for _, jour_evalue in evaluation.iterrows():
        jour = jour_evalue["jour"]
        heures = heures_du_jour(jour, timezone_locale).as_unit("ns")
        du_jour = temperatures.reindex(heures)
        ligne = {
            "jour": jour,
            "mae_publiee": jour_evalue["mae_mw"],
            "mape_publiee": jour_evalue.get("mape_pct"),
        }
        for suffixe, colonne in [
            ("temperature_prevue", "temperature_prevue_veille"),
            ("temperature_observee", "temperature_observee"),
        ]:
            erreurs = replay_errors(
                modele,
                variables,
                horaire,
                jour,
                du_jour[colonne],
                timezone_locale,
                province,
            )
            ligne[f"mae_{suffixe}"], ligne[f"mape_{suffixe}"] = erreurs or (None, None)
        ecart = du_jour["temperature_prevue_veille"] - du_jour["temperature_observee"]
        ligne["ecart_temperature"] = (
            float(ecart.mean()) if ecart.notna().all() else None
        )
        lignes.append(ligne)
    return pd.DataFrame(lignes, columns=colonnes)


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

        evaluation = daily_evaluation(comparaison, tz)
        tables = {
            cfg["tables"]["comparaison"]: comparaison,
            cfg["tables"]["evaluation"]: evaluation,
            cfg["tables"]["etat"]: pipeline_status(archive, predictions),
        }

        try:
            cfg_meteo = load_config("meteo")["meteo"]
            temperatures = meteo.download_previous_runs(
                cfg_meteo, past_days_needed(predictions)
            )
            cfg_ft = load_config("features")["features"]
            cfg_tr = load_config("training")["training"]
            modele, _ = load_exported(cfg_pr["export_dir"])
            variables = model_variables(
                modele, cfg_tr["categorielles"] + cfg_tr["numeriques"]
            )
            horaire = fill_short_gaps(to_hourly(archive))
            tables[cfg["tables"]["temperatures"]] = temperatures.reset_index()
            tables[cfg["tables"]["attribution"]] = attribution(
                evaluation,
                horaire,
                temperatures,
                modele,
                variables,
                tz,
                cfg_ft["province"],
            )
        except (
            requests.RequestException,
            ValueError,
            OSError,
            MlflowException,
        ) as erreur:
            logger.warning("attribution_indisponible erreur=%s", erreur)
        engine = create_engine(os.environ.get("MONITORING_DB_URL", cfg["database_url"]))
        write_tables(engine, tables)
        logger.info("chargement_fin")
    except Exception:
        logger.exception("chargement_echec")
        raise


if __name__ == "__main__":
    main()
