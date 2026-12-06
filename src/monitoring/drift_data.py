import json
import logging
from pathlib import Path

import pandas as pd

from src.common import PROJECT_ROOT, load_config, save_parquet, setup_logging
from src.ingestion import meteo
from src.monitoring.load_metrics import (
    daily_evaluation,
    hourly_comparison,
    past_days_needed,
    read_from_branch,
)
from src.serving.export_champion import load_exported
from src.serving.predict_daily import (
    build_prediction_features,
    fill_short_gaps,
    model_variables,
    to_hourly,
)
from src.serving.schema import align_to_schema

logger = logging.getLogger("monitoring.drift_data")

CIBLE = "demande_mw"
PREDICTION = "prediction_mw"
MANIFESTE = "manifeste.json"


def predict_frame(modele, variables, X):
    return modele.predict(align_to_schema(modele, X[variables]))


def period_frame(features, debut, fin, timezone_locale, modele, variables):
    jours = features.index.tz_convert(timezone_locale).date
    debut, fin = pd.Timestamp(debut).date(), pd.Timestamp(fin).date()
    periode = features[(jours >= debut) & (jours <= fin)][variables + [CIBLE]].copy()
    if periode.empty:
        raise ValueError(f"aucune donnée entre {debut} et {fin}")
    periode[PREDICTION] = predict_frame(modele, variables, periode)
    return periode


def simulate_shift(periode, colonne, decalage, modele, variables):
    simulee = periode.copy()
    simulee[colonne] = simulee[colonne] + decalage
    simulee[PREDICTION] = predict_frame(modele, variables, simulee)
    return simulee


def production_frame(
    predictions, horaire, temperatures, variables, timezone_locale, province
):
    comparaison = hourly_comparison(predictions, horaire)
    jours_complets = daily_evaluation(comparaison, timezone_locale)["jour"]
    predictions = predictions.copy()
    predictions.index = pd.DatetimeIndex(predictions.index, name="date").as_unit("ns")
    temperatures = temperatures.copy()
    temperatures.index = pd.DatetimeIndex(temperatures.index).as_unit("ns")
    morceaux = []
    for jour in jours_complets:
        publiees = predictions[predictions["jour_cible"] == str(jour)]
        journalisees = all(v in publiees for v in variables) and publiees[
            variables
        ].notna().all(axis=None)
        if journalisees:
            X = publiees[variables].copy()
        else:
            temperature = temperatures["temperature_prevue_veille"]
            try:
                X = build_prediction_features(
                    horaire, jour, timezone_locale, province, temperature
                )[variables]
            except ValueError as erreur:
                logger.warning("jour_ignore jour=%s raison=%s", jour, erreur)
                continue
        X[CIBLE] = horaire.reindex(X.index).to_numpy()
        X[PREDICTION] = publiees["prediction_mw"].reindex(X.index).to_numpy()
        X["entrees"] = "journalisees" if journalisees else "reconstruites"
        morceaux.append(X)
    if not morceaux:
        return pd.DataFrame(columns=variables + [CIBLE, PREDICTION, "entrees"])
    return pd.concat(morceaux).dropna(subset=[CIBLE, PREDICTION])


def write_datasets(jeux, reference, dossier, variables, cfg):
    dossier = Path(dossier)
    manifeste = {
        "reference": reference,
        "variables": variables,
        "colonnes_derive": cfg["colonnes_derive"],
        "cible": CIBLE,
        "prediction": PREDICTION,
        "methode_numerique": cfg["methode_numerique"],
        "seuil": cfg["seuil"],
        "jeux": [],
    }
    for nom, (role, df) in jeux.items():
        save_parquet(df, dossier / f"{nom}.parquet")
        manifeste["jeux"].append({"nom": nom, "role": role, "lignes": len(df)})
        logger.info("jeu_ecrit nom=%s role=%s lignes=%d", nom, role, len(df))
    (dossier / MANIFESTE).write_text(
        json.dumps(manifeste, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifeste


def main():
    setup_logging()
    try:
        cfg = load_config("drift")["drift"]
        cfg_pr = load_config("prediction")["prediction"]
        cfg_tr = load_config("training")["training"]
        cfg_ft = load_config("features")["features"]
        tz = cfg["timezone_locale"]

        modele, version = load_exported(cfg_pr["export_dir"])
        variables = model_variables(
            modele, cfg_tr["categorielles"] + cfg_tr["numeriques"]
        )
        features = pd.read_parquet(PROJECT_ROOT / cfg["features_path"])

        ref = cfg["reference"]
        reference = period_frame(
            features, ref["debut"], ref["fin"], tz, modele, variables
        )
        jeux = {ref["nom"]: ("reference", reference)}
        for periode in cfg["comparaisons"]:
            jeux[periode["nom"]] = (
                "comparaison",
                period_frame(
                    features, periode["debut"], periode["fin"], tz, modele, variables
                ),
            )
        sim = cfg["simulation"]
        jeux[sim["nom"]] = (
            "simulation",
            simulate_shift(
                reference, sim["colonne"], sim["decalage"], modele, variables
            ),
        )

        archive = read_from_branch(cfg_pr["archive_branch"], cfg_pr["archive_path"])
        predictions = read_from_branch(
            cfg_pr["archive_branch"], cfg_pr["predictions_path"]
        )
        temperatures = meteo.download_previous_runs(
            load_config("meteo")["meteo"], past_days_needed(predictions)
        )
        jeux[cfg["production"]["nom"]] = (
            "production",
            production_frame(
                predictions,
                fill_short_gaps(to_hourly(archive)),
                temperatures,
                variables,
                tz,
                cfg_ft["province"],
            ),
        )

        write_datasets(
            jeux,
            ref["nom"],
            PROJECT_ROOT / cfg["dossier_donnees"],
            variables,
            cfg,
        )
        logger.info("preparation_fin version_modele=%s", version)
    except Exception:
        logger.exception("preparation_echec")
        raise


if __name__ == "__main__":
    main()
