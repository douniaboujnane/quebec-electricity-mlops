import json
import logging
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Regression, Report
from evidently.presets import DataDriftPreset, RegressionPreset

from src.common import PROJECT_ROOT, load_config, setup_logging

logger = logging.getLogger("monitoring.drift_report")

CATEGORIELLES = {"heure", "jour_semaine", "mois", "ferie"}


def data_definition(variables, cible, prediction):
    categorielles = [v for v in variables if v in CATEGORIELLES]
    numeriques = [v for v in variables if v not in CATEGORIELLES] + [cible, prediction]
    return DataDefinition(
        numerical_columns=numeriques,
        categorical_columns=categorielles,
        regression=[Regression(target=cible, prediction=prediction)],
    )


def to_dataset(df, definition, colonnes):
    return Dataset.from_pandas(
        df[colonnes].reset_index(drop=True), data_definition=definition
    )


def summarize(snapshot, colonnes_derive):
    resume = {"colonnes": {}}
    for metrique in snapshot.dict()["metrics"]:
        config = metrique["config"]
        type_metrique = config.get("type", "").rsplit(":", 1)[-1]
        valeur = metrique["value"]
        if type_metrique == "ValueDrift" and config.get("column") in colonnes_derive:
            resume["colonnes"][config["column"]] = {
                "score": float(valeur),
                "methode": config.get("method"),
            }
        elif type_metrique == "DriftedColumnsCount":
            resume["part_colonnes_derivees"] = float(valeur["share"])
        elif type_metrique == "MAE":
            resume["mae_mw"] = float(valeur["mean"])
        elif type_metrique == "MAPE":
            resume["mape_pct"] = float(valeur["mean"])
        elif type_metrique == "MeanError":
            resume["biais_mw"] = float(valeur["mean"])
    return resume


def run_comparison(reference, courant, manifeste):
    variables = manifeste["variables"]
    cible, prediction = manifeste["cible"], manifeste["prediction"]
    seuil = manifeste["seuil"]
    colonnes_derive = manifeste["colonnes_derive"] + [cible]
    colonnes = variables + [cible, prediction]
    definition = data_definition(variables, cible, prediction)
    rapport = Report(
        [
            DataDriftPreset(
                columns=colonnes_derive,
                num_method=manifeste["methode_numerique"],
                threshold=seuil,
            ),
            RegressionPreset(),
        ]
    )
    snapshot = rapport.run(
        to_dataset(courant, definition, colonnes),
        to_dataset(reference, definition, colonnes),
    )
    resume = summarize(snapshot, colonnes_derive)
    for colonne in resume["colonnes"].values():
        colonne["derive"] = colonne["score"] >= seuil
    resume["colonnes_derivees"] = [
        c for c, v in resume["colonnes"].items() if v["derive"]
    ]
    return snapshot, resume


def main():
    setup_logging()
    try:
        cfg = load_config("drift")["drift"]
        dossier = PROJECT_ROOT / cfg["dossier_donnees"]
        rapports = PROJECT_ROOT / cfg["dossier_rapports"]
        rapports.mkdir(parents=True, exist_ok=True)
        manifeste = json.loads((dossier / "manifeste.json").read_text(encoding="utf-8"))
        reference = pd.read_parquet(dossier / f"{manifeste['reference']}.parquet")

        resumes = {}
        for jeu in manifeste["jeux"]:
            if jeu["role"] == "reference":
                continue
            if jeu["lignes"] == 0:
                logger.warning("jeu_vide nom=%s", jeu["nom"])
                continue
            courant = pd.read_parquet(dossier / f"{jeu['nom']}.parquet")
            snapshot, resume = run_comparison(reference, courant, manifeste)
            fichier = rapports / f"derive_{jeu['nom']}.html"
            snapshot.save_html(str(fichier))
            resumes[jeu["nom"]] = {
                "role": jeu["role"],
                "lignes": jeu["lignes"],
                **resume,
            }
            logger.info(
                "rapport_ecrit nom=%s colonnes_derivees=%s mape_pct=%.2f fichier=%s",
                jeu["nom"],
                resume["colonnes_derivees"],
                resume.get("mape_pct", float("nan")),
                fichier.name,
            )

        Path(rapports / "derive_resume.json").write_text(
            json.dumps(
                {"reference": manifeste["reference"], "comparaisons": resumes},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info("derive_fin comparaisons=%d", len(resumes))
    except Exception:
        logger.exception("derive_echec")
        raise


if __name__ == "__main__":
    main()
