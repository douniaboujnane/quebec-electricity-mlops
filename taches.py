import os
import subprocess
import sys
import venv
from pathlib import Path

RACINE = Path(__file__).resolve().parent
VENV = RACINE / ".venv"
WINDOWS = os.name == "nt"


def python_projet():
    chemin = VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")
    return str(chemin) if chemin.exists() else sys.executable


def lancer(*commande):
    print("+ " + " ".join(commande), flush=True)
    resultat = subprocess.run(commande, check=False, cwd=RACINE)
    if resultat.returncode != 0:
        sys.exit(resultat.returncode)


def module(nom, *args):
    return lancer(python_projet(), "-m", nom, *args)


def compose(*args):
    return lancer("docker", "compose", *args)


def installer(args):
    if sys.version_info[:2] != (3, 12):
        sys.exit(
            "Python 3.12 requis : python3.12 taches.py installer (Windows : py -3.12)"
        )
    if not VENV.exists():
        print(f"+ création de {VENV}", flush=True)
        venv.create(VENV, with_pip=True)
    module("pip", "install", "--upgrade", "pip")
    module("pip", "install", "-r", "requirements.txt")
    module("pip", "check")
    env = RACINE / ".env"
    if not env.exists():
        env.write_text((RACINE / ".env.example").read_text())
        print("+ .env créé à partir de .env.example", flush=True)


def donnees(args):
    module("src.ingestion.hq_demand")
    module("src.ingestion.meteo")
    module("src.ingestion.meteo", "--normales")
    module("src.preprocessing.clean_demand")
    module("src.features.build_features")


def entrainer(args):
    module("src.training.train")
    module("src.serving.export_champion")
    module("src.serving.check_champion")


def tests(args):
    module("ruff", "check", "src", "tests", "taches.py")
    module("ruff", "format", "--check", "src", "tests", "taches.py")
    module("pytest", "--cov=src", "--cov-fail-under=70", *args)


def pipeline(args):
    donnees(args)
    entrainer(args)
    tests([])


def mlflow(args):
    module("mlflow", "ui", "--backend-store-uri", "sqlite:///mlflow.db", *args)


def api(args):
    compose("up", "-d", "--build", "api")
    print("API : http://localhost:8000/docs", flush=True)


def api_locale(args):
    module("uvicorn", "src.serving.api:app", "--port", "8000", "--reload", *args)


def production(args):
    module("src.ingestion.hq_realtime")
    module("src.serving.predict_daily", "--source", "export")


def supervision(args):
    compose("up", "-d", "--build", "api", "postgres", "prometheus", "grafana")
    module("src.monitoring.load_metrics")
    print(
        "Grafana : http://localhost:3000   Prometheus : http://localhost:9090",
        flush=True,
    )


def metriques(args):
    module("src.monitoring.load_metrics")


def trafic(args):
    module("src.monitoring.generateur_trafic", *args)


def derive(args):
    module("src.monitoring.drift_data")
    compose("--profile", "outils", "build", "drift")
    compose("run", "--rm", "drift")
    print("Rapports : dossier reports/", flush=True)


def arreter(args):
    compose("down")


TACHES = {
    "installer": (
        installer,
        "Crée .venv (Python 3.12), installe les dépendances et .env",
    ),
    "donnees": (
        donnees,
        "Télécharge et prépare les données (demande, météo, variables)",
    ),
    "entrainer": (entrainer, "Entraîne, exporte et vérifie le champion"),
    "tests": (tests, "Ruff et pytest avec couverture"),
    "pipeline": (pipeline, "donnees + entrainer + tests"),
    "mlflow": (mlflow, "Interface MLflow sur http://localhost:5000"),
    "api": (api, "API dans Docker sur http://localhost:8000"),
    "api-locale": (api_locale, "API sans Docker (uvicorn --reload)"),
    "production": (
        production,
        "Archive le temps réel et prédit le lendemain, en local",
    ),
    "supervision": (supervision, "API, PostgreSQL, Prometheus et Grafana"),
    "metriques": (metriques, "Recharge les métriques de production dans PostgreSQL"),
    "trafic": (
        trafic,
        "Envoie du trafic à l'API (--duree, --par-seconde, --invalides)",
    ),
    "derive": (derive, "Rapports de dérive Evidently dans reports/"),
    "arreter": (arreter, "Arrête les conteneurs"),
}


def aide():
    print("Usage : python taches.py <tâche> [arguments]\n")
    for nom, (_, description) in TACHES.items():
        print(f"  {nom:<12} {description}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in TACHES:
        aide()
        return 0 if not argv or argv[0] == "aide" else 1
    TACHES[argv[0]][0](argv[1:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
