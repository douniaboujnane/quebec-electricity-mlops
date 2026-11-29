import json
import logging
import sys

import numpy as np
import pandas as pd

from src.common import PROJECT_ROOT, load_config, setup_logging
from src.serving.export_champion import FICHIER_INFO, load_exported
from src.serving.schema import align_to_schema

logger = logging.getLogger("serving.check_champion")


def check_champion(dossier, barriere, racine=PROJECT_ROOT):
    erreurs = []
    chemin = racine / dossier
    info = json.loads((chemin / FICHIER_INFO).read_text(encoding="utf-8"))

    mape = info.get("val_mape")
    if mape is None or mape > barriere["mape_max_pct"]:
        erreurs.append(
            f"val_mape={mape} au-dessus du seuil {barriere['mape_max_pct']} %"
        )

    modele, version = load_exported(dossier, racine)
    exemple = json.loads((chemin / "input_example.json").read_text(encoding="utf-8"))
    X = align_to_schema(
        modele, pd.DataFrame(exemple["data"], columns=exemple["columns"])
    )
    predictions = np.asarray(modele.predict(X), dtype=float)
    if not np.isfinite(predictions).all():
        erreurs.append("prédictions non finies")
    elif (predictions < barriere["demande_min_mw"]).any() or (
        predictions > barriere["demande_max_mw"]
    ).any():
        erreurs.append(
            f"prédictions hors de [{barriere['demande_min_mw']}, {barriere['demande_max_mw']}] MW"
        )

    logger.info(
        "verification_champion version=%s val_mape=%s erreurs=%d",
        version,
        mape,
        len(erreurs),
    )
    return erreurs


def main():
    setup_logging()
    cfg = load_config("prediction")["prediction"]
    barriere = load_config("training")["training"]["barriere"]
    erreurs = check_champion(cfg["export_dir"], barriere)
    for erreur in erreurs:
        logger.error("barriere_qualite_echec %s", erreur)
    sys.exit(1 if erreurs else 0)


if __name__ == "__main__":
    main()
