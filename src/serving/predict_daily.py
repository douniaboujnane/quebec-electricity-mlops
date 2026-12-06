import argparse
import logging
import subprocess
from datetime import UTC, datetime, timedelta

import mlflow
import pandas as pd
import requests
from mlflow import MlflowClient

from src.common import (
    PROJECT_ROOT,
    load_config,
    resolve_tracking_uri,
    save_parquet,
    setup_logging,
)
from src.features.build_features import add_calendar
from src.ingestion import hq_realtime, meteo
from src.serving.export_champion import load_exported
from src.serving.schema import align_to_schema

logger = logging.getLogger("serving.predict_daily")


def sync_archive(branche, chemin_archive, racine=PROJECT_ROOT):
    chemin = racine / chemin_archive
    try:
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
            ["git", "show", f"origin/{branche}:{chemin_archive}"],
            cwd=racine,
            check=True,
            capture_output=True,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as erreur:
        logger.warning("archive_git_indisponible branche=%s erreur=%s", branche, erreur)
        return hq_realtime.load_archive(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_bytes(contenu)
    archive = pd.read_parquet(chemin)
    logger.info("archive_git_recuperee lignes=%d", len(archive))
    return archive


def to_hourly(df_15min, points_par_heure=4):
    sur_grille = df_15min.index == df_15min.index.floor("15min")
    if not sur_grille.all():
        logger.warning("points_hors_grille ignores=%d", int((~sur_grille).sum()))
    df_15min = df_15min[sur_grille]
    groupes = df_15min["demande_mw"].resample("h", label="right", closed="right")
    moyenne, nombre = groupes.mean(), groupes.count()
    horaire = moyenne[nombre == points_par_heure]
    horaire.index.name = "date"
    return horaire


def fill_short_gaps(horaire, methode="time", limite=4):
    if horaire.empty:
        return horaire
    heures = pd.date_range(
        horaire.index.min(), horaire.index.max(), freq="h", name="date"
    )
    serie = horaire.reindex(heures)
    vides = serie.isna()
    trous = (vides != vides.shift()).cumsum()
    taille_trou = vides.groupby(trous).transform("sum")
    comblables = vides & (taille_trou <= limite)
    interpolee = serie.interpolate(method=methode, limit_area="inside")
    serie[comblables] = interpolee[comblables]
    logger.info(
        "heures_interpolees=%d heures_manquantes_restantes=%d limite=%d",
        int(comblables.sum()),
        int((vides & ~comblables).sum()),
        limite,
    )
    return serie.dropna()


def heures_du_jour(jour, timezone_locale):
    debut = pd.Timestamp(jour).tz_localize(timezone_locale)
    fin = (pd.Timestamp(jour) + pd.Timedelta(days=1)).tz_localize(timezone_locale)
    heures = pd.date_range(debut, fin, freq="h", inclusive="left")
    return heures.tz_convert("UTC").rename("date")


def dernier_jour_complet(horaire, timezone_locale):
    jours = sorted(set(horaire.index.tz_convert(timezone_locale).date), reverse=True)
    for jour in jours:
        if heures_du_jour(jour, timezone_locale).isin(horaire.index).all():
            return jour
    raise ValueError("aucune journée complète dans l'archive temps réel")


def check_target_day(jour_cible, timezone_locale, maintenant=None):
    maintenant = maintenant or datetime.now(UTC)
    aujourd_hui = pd.Timestamp(maintenant).tz_convert(timezone_locale).date()
    if jour_cible < aujourd_hui:
        raise ValueError(
            f"jour cible {jour_cible} déjà passé (aujourd'hui {aujourd_hui}) : "
            "archive temps réel en retard ou journée incomplète"
        )


def build_prediction_features(
    horaire, jour_cible, timezone_locale, province, temperature=None
):
    heures = heures_du_jour(jour_cible, timezone_locale)
    X = add_calendar(pd.DataFrame(index=heures), timezone_locale, province)
    X["lag_24h"] = horaire.reindex(heures - pd.Timedelta(hours=24)).to_numpy()
    if X["lag_24h"].isna().any():
        raise ValueError(f"lag_24h incomplet pour le {jour_cible}")
    if temperature is not None:
        temperature = temperature.copy()
        temperature.index = pd.DatetimeIndex(temperature.index).as_unit(heures.unit)
        X["temperature_ponderee"] = temperature.reindex(heures).to_numpy()
        if X["temperature_ponderee"].isna().any():
            raise ValueError(f"prévision météo incomplète pour le {jour_cible}")
    return X


def temperature_or_normal(cfg_meteo, heures, timezone_locale, racine=PROJECT_ROOT):
    try:
        return meteo.download_forecast(cfg_meteo), "prevision"
    except requests.RequestException as erreur:
        logger.warning("meteo_indisponible repli=normale erreur=%s", erreur)
        normales = pd.read_csv(racine / cfg_meteo["normales_path"])
        return meteo.normal_temperature(normales, heures, timezone_locale), "normale"


def model_variables(modele, par_defaut):
    schema = modele.metadata.get_input_schema()
    return schema.input_names() if schema is not None else list(par_defaut)


def predict(modele, X, variables, version, jour_cible):
    entrees = X[variables]
    predictions = pd.DataFrame(
        {"prediction_mw": modele.predict(align_to_schema(modele, entrees))},
        index=X.index,
    )
    predictions = predictions.join(entrees)
    predictions["jour_cible"] = str(jour_cible)
    predictions["version_modele"] = str(version)
    predictions["cree_le"] = datetime.now(UTC).isoformat(timespec="seconds")
    return predictions


def already_published(chemin, jour_cible):
    if not chemin.exists():
        return False
    publiees = pd.read_parquet(chemin, columns=["jour_cible"])
    return bool((publiees["jour_cible"] == str(jour_cible)).any())


def merge_predictions(anciennes, nouvelles):
    combine = pd.concat([anciennes, nouvelles])
    combine = combine[~combine.index.duplicated(keep="first")]
    return combine.sort_index()


def evaluate_past(predictions, horaire, timezone_locale):
    reel = horaire.rename("reel_mw")
    reel.index = pd.DatetimeIndex(reel.index).as_unit("ns")
    predictions = predictions.copy()
    predictions.index = pd.DatetimeIndex(predictions.index).as_unit("ns")
    jointes = predictions.join(reel, how="inner")
    if jointes.empty:
        return pd.DataFrame(columns=["mae_mw", "mape_pct", "heures"])
    jointes["erreur"] = (jointes["prediction_mw"] - jointes["reel_mw"]).abs()
    jointes["jour"] = jointes.index.tz_convert(timezone_locale).date
    par_jour = jointes.groupby("jour").agg(
        mae_mw=("erreur", "mean"),
        reel_moyen=("reel_mw", "mean"),
        heures=("erreur", "size"),
    )
    par_jour["mape_pct"] = 100 * (
        jointes.groupby("jour").apply(lambda g: (g["erreur"] / g["reel_mw"]).mean())
    )
    return par_jour[["mae_mw", "mape_pct", "heures"]]


def load_champion(cfg_mlflow, alias, racine=PROJECT_ROOT):
    mlflow.set_tracking_uri(resolve_tracking_uri(cfg_mlflow["tracking_uri"], racine))
    nom = cfg_mlflow["nom_modele"]
    version = MlflowClient().get_model_version_by_alias(nom, alias).version
    modele = mlflow.pyfunc.load_model(f"models:/{nom}@{alias}")
    logger.info("modele_charge nom=%s alias=%s version=%s", nom, alias, version)
    return modele, version


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["registre", "export"], default="registre")
    args = parser.parse_args(argv)
    setup_logging()
    try:
        cfg = load_config("prediction")["prediction"]
        cfg_rt = load_config("realtime")["realtime"]
        cfg_ft = load_config("features")["features"]
        cfg_tr = load_config("training")["training"]
        cfg_pp = load_config("preprocessing")["preprocessing"]
        tz, province = cfg_ft["timezone_locale"], cfg_ft["province"]

        archive = sync_archive(cfg["archive_branch"], cfg["archive_path"])
        frais = hq_realtime.parse(
            hq_realtime.download_json(cfg_rt["url"], cfg_rt["timeout_s"]),
            cfg_rt["timezone_source"],
        )
        horaire = to_hourly(hq_realtime.merge(archive, frais), cfg["points_par_heure"])
        horaire_comble = fill_short_gaps(
            horaire, cfg_pp["interpolation_method"], cfg_pp["interpolation_limit"]
        )

        jour_complet = dernier_jour_complet(horaire_comble, tz)
        jour_cible = jour_complet + timedelta(days=1)
        logger.info("jour_complet=%s jour_cible=%s", jour_complet, jour_cible)
        chemin = PROJECT_ROOT / cfg["predictions_path"]
        if already_published(chemin, jour_cible):
            logger.info("prevision_deja_publiee jour_cible=%s", jour_cible)
            return
        check_target_day(jour_cible, tz)

        if args.source == "export":
            modele, version = load_exported(cfg["export_dir"])
        else:
            modele, version = load_champion(cfg_tr["mlflow"], cfg["model_alias"])
        variables = model_variables(
            modele, cfg_tr["categorielles"] + cfg_tr["numeriques"]
        )
        logger.info("variables_modele=%s", variables)

        temperature, source_temperature = None, "aucune"
        if "temperature_ponderee" in variables:
            temperature, source_temperature = temperature_or_normal(
                load_config("meteo")["meteo"], heures_du_jour(jour_cible, tz), tz
            )
        X = build_prediction_features(
            horaire_comble, jour_cible, tz, province, temperature
        )
        nouvelles = predict(modele, X, variables, version, jour_cible)
        nouvelles["source_temperature"] = source_temperature

        anciennes = pd.read_parquet(chemin) if chemin.exists() else nouvelles.iloc[0:0]
        toutes = merge_predictions(anciennes, nouvelles)
        save_parquet(toutes, chemin)
        logger.info(
            "prediction_fin jour_cible=%s heures=%d min_mw=%.0f max_mw=%.0f "
            "version=%s source_temperature=%s",
            jour_cible,
            len(nouvelles),
            nouvelles["prediction_mw"].min(),
            nouvelles["prediction_mw"].max(),
            version,
            source_temperature,
        )

        for jour, ligne in evaluate_past(toutes, horaire, tz).iterrows():
            logger.info(
                "evaluation jour=%s mae_mw=%.0f mape_pct=%.2f heures=%d",
                jour,
                ligne["mae_mw"],
                ligne["mape_pct"],
                ligne["heures"],
            )
    except Exception:
        logger.exception("prediction_echec")
        raise


if __name__ == "__main__":
    main()
