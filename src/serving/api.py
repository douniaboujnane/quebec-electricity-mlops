import logging
from contextlib import asynccontextmanager
from datetime import datetime

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from src.common import PROJECT_ROOT, load_config, setup_logging
from src.features.build_features import add_calendar
from src.serving.export_champion import load_exported
from src.serving.predict_daily import model_variables
from src.serving.schema import align_to_schema

logger = logging.getLogger("serving.api")


class Heure(BaseModel):
    date: datetime = Field(description="Heure visée, avec son fuseau horaire")
    lag_24h: float = Field(gt=0, lt=60000, description="Demande (MW) 24 h avant")
    temperature_ponderee: float = Field(ge=-50, le=45, description="Température (°C)")

    @field_validator("date")
    @classmethod
    def fuseau_obligatoire(cls, valeur):
        if valeur.tzinfo is None:
            raise ValueError("la date doit inclure un fuseau horaire")
        return valeur


class RequetePrevision(BaseModel):
    heures: list[Heure] = Field(min_length=1, max_length=168)


class Prevision(BaseModel):
    date: datetime
    prediction_mw: float


class ReponsePrevision(BaseModel):
    version_modele: str
    previsions: list[Prevision]


def build_features(heures, timezone_locale, province):
    index = pd.DatetimeIndex(
        pd.to_datetime([h.date for h in heures], utc=True), name="date"
    )
    X = add_calendar(pd.DataFrame(index=index), timezone_locale, province)
    X["lag_24h"] = [h.lag_24h for h in heures]
    X["temperature_ponderee"] = [h.temperature_ponderee for h in heures]
    return X


def create_app(dossier_modele=None, racine=PROJECT_ROOT):
    etat = {}

    @asynccontextmanager
    async def lifespan(app):
        setup_logging()
        cfg_ft = load_config("features")["features"]
        cfg_tr = load_config("training")["training"]
        dossier = (
            dossier_modele or load_config("prediction")["prediction"]["export_dir"]
        )
        modele, version = load_exported(dossier, racine)
        etat.update(
            modele=modele,
            version=str(version),
            variables=model_variables(
                modele, cfg_tr["categorielles"] + cfg_tr["numeriques"]
            ),
            timezone_locale=cfg_ft["timezone_locale"],
            province=cfg_ft["province"],
        )
        logger.info("api_demarrage version=%s variables=%s", version, etat["variables"])
        yield
        logger.info("api_arret")

    app = FastAPI(
        title="Prévision de la demande d'électricité au Québec",
        version="1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health():
        return {"status": "ok", "version_modele": etat["version"]}

    @app.get("/model")
    def model():
        return {"version_modele": etat["version"], "variables": etat["variables"]}

    @app.post("/predict", response_model=ReponsePrevision)
    def predict(requete: RequetePrevision):
        X = build_features(requete.heures, etat["timezone_locale"], etat["province"])
        modele = etat["modele"]
        predictions = modele.predict(align_to_schema(modele, X[etat["variables"]]))
        logger.info(
            "prediction heures=%d version=%s", len(requete.heures), etat["version"]
        )
        return ReponsePrevision(
            version_modele=etat["version"],
            previsions=[
                Prevision(date=date, prediction_mw=float(valeur))
                for date, valeur in zip(X.index, predictions)
            ],
        )

    return app


app = create_app()
