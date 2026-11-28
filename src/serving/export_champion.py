import json
import logging
import shutil
from datetime import datetime, timezone

import mlflow
from mlflow import MlflowClient

from src.common import PROJECT_ROOT, load_config, resolve_tracking_uri, setup_logging

logger = logging.getLogger("serving.export_champion")

FICHIER_INFO = "champion.json"


def export_champion(cfg_mlflow, alias, dossier, racine=PROJECT_ROOT):
    mlflow.set_tracking_uri(resolve_tracking_uri(cfg_mlflow["tracking_uri"], racine))
    client = MlflowClient()
    nom = cfg_mlflow["nom_modele"]
    version = client.get_model_version_by_alias(nom, alias)
    run = client.get_run(version.run_id)

    cible = racine / dossier
    tmp = cible.with_name(cible.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{nom}/{version.version}", dst_path=str(tmp)
    )
    info = {
        "nom": nom,
        "alias": alias,
        "version": str(version.version),
        "run_id": version.run_id,
        "modele": run.data.params.get("modele"),
        "val_mae": run.data.metrics.get("val_mae"),
        "val_mape": run.data.metrics.get("val_mape"),
        "exporte_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (tmp / FICHIER_INFO).write_text(json.dumps(info, indent=2), encoding="utf-8")
    shutil.rmtree(cible, ignore_errors=True)
    tmp.replace(cible)
    logger.info(
        "export_fin dossier=%s version=%s modele=%s",
        cible,
        info["version"],
        info["modele"],
    )
    return info


def load_exported(dossier, racine=PROJECT_ROOT):
    chemin = racine / dossier
    info = json.loads((chemin / FICHIER_INFO).read_text(encoding="utf-8"))
    modele = mlflow.pyfunc.load_model(str(chemin))
    logger.info("modele_charge source=export version=%s", info["version"])
    return modele, info["version"]


def main():
    setup_logging()
    try:
        cfg = load_config("prediction")["prediction"]
        cfg_tr = load_config("training")["training"]
        export_champion(cfg_tr["mlflow"], cfg["model_alias"], cfg["export_dir"])
    except Exception:
        logger.exception("export_echec")
        raise


if __name__ == "__main__":
    main()
