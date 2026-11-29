import logging

import mlflow
import mlflow.lightgbm
import mlflow.sklearn
import pandas as pd
from lightgbm import LGBMRegressor
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.common import PROJECT_ROOT, load_config, resolve_tracking_uri, setup_logging

logger = logging.getLogger("training.train")


class NaifSaisonnier(BaseEstimator, RegressorMixin):
    def __init__(self, colonne="lag_24h"):
        self.colonne = colonne

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return X[self.colonne].to_numpy()


def split(df, fin_train, fin_validation):
    debut_validation = pd.Timestamp(fin_train, tz="UTC") + pd.Timedelta(days=1)
    debut_test = pd.Timestamp(fin_validation, tz="UTC") + pd.Timedelta(days=1)
    train = df.loc[df.index < debut_validation]
    val = df.loc[(df.index >= debut_validation) & (df.index < debut_test)]
    test = df.loc[df.index >= debut_test]
    return train, val, test


def build_models(cfg):
    preparation = ColumnTransformer(
        [
            ("onehot", OneHotEncoder(handle_unknown="ignore"), cfg["categorielles"]),
            ("garder", "passthrough", cfg["numeriques"]),
        ]
    )
    return {
        "naif_saisonnier": NaifSaisonnier(colonne=cfg["naif_colonne"]),
        "ridge": Pipeline(
            [("preparation", preparation), ("ridge", Ridge(**cfg["ridge"]))]
        ),
        "lightgbm": LGBMRegressor(**cfg["lightgbm"], verbose=-1),
    }


def evaluate(y_reel, y_pred):
    return {
        "val_mae": float(mean_absolute_error(y_reel, y_pred)),
        "val_mape": float(mean_absolute_percentage_error(y_reel, y_pred) * 100),
    }


def setup_mlflow(cfg_mlflow, racine=PROJECT_ROOT):
    mlflow.set_tracking_uri(resolve_tracking_uri(cfg_mlflow["tracking_uri"], racine))
    nom = cfg_mlflow["experience"]
    if mlflow.get_experiment_by_name(nom) is None:
        artefacts = (racine / cfg_mlflow["artifacts_dir"]).resolve().as_uri()
        mlflow.create_experiment(nom, artifact_location=artefacts)
    mlflow.set_experiment(nom)


def log_model(modele, exemple):
    if isinstance(modele, LGBMRegressor):
        return mlflow.lightgbm.log_model(modele, name="model", input_example=exemple)
    options = {}
    if isinstance(modele, NaifSaisonnier):
        options["skops_trusted_types"] = [
            f"{NaifSaisonnier.__module__}.{NaifSaisonnier.__qualname__}"
        ]
    return mlflow.sklearn.log_model(
        modele, name="model", input_example=exemple, **options
    )


def train_and_log(nom, modele, train, val, cfg):
    variables = cfg["categorielles"] + cfg["numeriques"]
    X_train, y_train = train[variables], train[cfg["cible"]]
    X_val, y_val = val[variables], val[cfg["cible"]]

    with mlflow.start_run(run_name=nom) as run:
        mlflow.log_params(
            {
                "modele": nom,
                "fin_train": cfg["fin_train"],
                "fin_validation": cfg["fin_validation"],
                "variables": ",".join(variables),
                "lignes_train": len(train),
                "lignes_validation": len(val),
            }
        )
        if nom in cfg:
            mlflow.log_params({f"{nom}_{k}": v for k, v in cfg[nom].items()})

        modele.fit(X_train, y_train)
        metriques = evaluate(y_val, modele.predict(X_val))
        mlflow.log_metrics(metriques)
        info = log_model(modele, X_val.head(5))

    logger.info(
        "entrainement_fin modele=%s val_mae=%.1f val_mape=%.2f",
        nom,
        metriques["val_mae"],
        metriques["val_mape"],
    )
    return {
        "nom": nom,
        "run_id": run.info.run_id,
        "model_uri": info.model_uri,
        **metriques,
    }


def doit_promouvoir(
    candidat_nom, candidat_mae, champion_mae, nom_naif="naif_saisonnier"
):
    if candidat_nom == nom_naif:
        return False, "aucun modèle ne bat le naïf"
    if champion_mae is not None and candidat_mae >= champion_mae:
        return False, f"pas meilleur que le champion actuel ({champion_mae:.1f} MW)"
    return True, "meilleur que le naïf et que le champion actuel"


def champion_mae(client, nom_modele, alias="champion"):
    try:
        version = client.get_model_version_by_alias(nom_modele, alias)
    except MlflowException:
        return None
    return client.get_run(version.run_id).data.metrics.get("val_mae")


def register_champion(resultats, nom_modele):
    meilleur = min(resultats, key=lambda r: r["val_mae"])
    client = MlflowClient()
    actuel = champion_mae(client, nom_modele)
    version = mlflow.register_model(meilleur["model_uri"], nom_modele)
    promu, raison = doit_promouvoir(meilleur["nom"], meilleur["val_mae"], actuel)
    if promu:
        client.set_registered_model_alias(nom_modele, "champion", version.version)
    logger.info(
        "barriere_qualite modele=%s version=%s val_mae=%.1f promu=%s raison=%s",
        meilleur["nom"],
        version.version,
        meilleur["val_mae"],
        promu,
        raison,
    )
    return meilleur, version.version, promu


def run_training(df, cfg, racine=PROJECT_ROOT):
    setup_mlflow(cfg["mlflow"], racine)
    train, val, _ = split(df, cfg["fin_train"], cfg["fin_validation"])
    logger.info("decoupage train=%d validation=%d", len(train), len(val))
    resultats = [
        train_and_log(nom, modele, train, val, cfg)
        for nom, modele in build_models(cfg).items()
    ]
    return register_champion(resultats, cfg["mlflow"]["nom_modele"])


def main():
    setup_logging()
    try:
        cfg = load_config("training")["training"]
        df = pd.read_parquet(PROJECT_ROOT / cfg["input_path"])
        meilleur, version, promu = run_training(df, cfg)
        logger.info(
            "training_fin meilleur=%s version=%s promu=%s",
            meilleur["nom"],
            version,
            promu,
        )
    except Exception:
        logger.exception("training_echec")
        raise


if __name__ == "__main__":
    main()
