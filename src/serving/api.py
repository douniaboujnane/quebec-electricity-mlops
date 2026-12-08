import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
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


class Metriques:
    def __init__(self):
        self.registre = CollectorRegistry()
        self.requetes = Counter(
            "api_requetes_total",
            "Requêtes HTTP traitées",
            ["route", "methode", "code"],
            registry=self.registre,
        )
        self.latence = Histogram(
            "api_latence_secondes",
            "Durée de traitement HTTP",
            ["route"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
            registry=self.registre,
        )
        self.en_cours = Gauge(
            "api_requetes_en_cours", "Requêtes simultanées", registry=self.registre
        )
        self.inference = Histogram(
            "api_inference_secondes",
            "Durée de la prédiction seule",
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
            registry=self.registre,
        )
        self.heures = Counter(
            "api_heures_predites_total", "Heures prédites", registry=self.registre
        )
        self.prediction = Histogram(
            "api_prediction_mw",
            "Demande prédite (MW)",
            buckets=(10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000),
            registry=self.registre,
        )
        self.rejets = Counter(
            "api_rejets_validation_total",
            "Entrées refusées par champ",
            ["champ"],
            registry=self.registre,
        )
        self.modele = Gauge(
            "api_modele_info",
            "Modèle actuellement servi",
            ["version"],
            registry=self.registre,
        )


def route_de(requete):
    route = requete.scope.get("route")
    return getattr(route, "path", "non_trouvee")


def champ_de(erreur):
    chemin = [str(e) for e in erreur.get("loc", ()) if not isinstance(e, int)]
    return chemin[-1] if chemin else "inconnu"


def create_app(dossier_modele=None, racine=PROJECT_ROOT):
    etat = {}
    metriques = Metriques()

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
        metriques.modele.labels(version=str(version)).set(1)
        logger.info("api_demarrage version=%s variables=%s", version, etat["variables"])
        yield
        logger.info("api_arret")

    app = FastAPI(
        title="Prévision de la demande d'électricité au Québec",
        version="1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def mesurer(requete: Request, suivant):
        metriques.en_cours.inc()
        debut = time.perf_counter()
        code = 500
        try:
            reponse = await suivant(requete)
            code = reponse.status_code
            return reponse
        finally:
            route = route_de(requete)
            metriques.en_cours.dec()
            metriques.latence.labels(route=route).observe(time.perf_counter() - debut)
            metriques.requetes.labels(
                route=route, methode=requete.method, code=str(code)
            ).inc()

    @app.exception_handler(RequestValidationError)
    async def compter_rejets(requete: Request, exc: RequestValidationError):
        for champ in sorted({champ_de(e) for e in exc.errors()}):
            metriques.rejets.labels(champ=champ).inc()
        logger.warning("rejet_validation erreurs=%d", len(exc.errors()))
        return await request_validation_exception_handler(requete, exc)

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(
            generate_latest(metriques.registre), media_type=CONTENT_TYPE_LATEST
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
        debut = time.perf_counter()
        predictions = modele.predict(align_to_schema(modele, X[etat["variables"]]))
        metriques.inference.observe(time.perf_counter() - debut)
        metriques.heures.inc(len(predictions))
        for valeur in predictions:
            metriques.prediction.observe(float(valeur))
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
