# Prévision de la demande d'électricité au Québec (J+1)

## Prérequis

- Python 3.12 et Git
- Docker avec Docker Compose

## Installation

```bash
git clone https://github.com/douniaboujnane/quebec-electricity-mlops.git
cd quebec-electricity-mlops
python3.12 taches.py installer      # Windows : py -3.12 taches.py installer
```

Crée `.venv`, installe les dépendances et copie `.env.example` en `.env`. Ensuite, `python taches.py <tâche>` utilise automatiquement le Python de `.venv`, sans activer l'environnement.

`python taches.py aide` liste toutes les tâches.

## Ordre conseillé

Pour lancer le projet la première fois, de bout en bout :

```bash
python3.12 taches.py installer      # 1. .venv, dépendances et .env
python taches.py pipeline           # 2. données, entraînement du champion et tests
python taches.py mlflow             # 3. dans un autre terminal : expériences et registre
python taches.py supervision        # 4. API, PostgreSQL, Prometheus et Grafana
python taches.py trafic             # 5. trafic vers l'API pour remplir les graphiques
python taches.py derive             # 6. rapports de dérive Evidently dans reports/
python taches.py arreter            # 7. arrête les conteneurs
```

`supervision` démarre déjà l'API. `api` sert seulement à lancer l'API seule, et `api-locale` à la lancer sans Docker pendant le développement.

En production, GitHub Actions archive les données réelles et publie la prévision J+1 tout seul. `production` puis `metriques` refont la même chose en local.

## Tâches

Une flèche veut dire « à lancer après ».

```mermaid
flowchart TD
    installer["installer<br/>.venv, dépendances, .env"]

    subgraph pipeline["pipeline"]
        donnees["donnees<br/>demande, météo, variables"]
        entrainer["entrainer<br/>entraîne, exporte et vérifie le champion"]
        tests["tests<br/>Ruff et pytest, couverture 70 %"]
        donnees --> entrainer --> tests
    end

    installer --> donnees

    entrainer --> mlflow["mlflow<br/>localhost:5000"]
    entrainer --> api["api<br/>Docker, localhost:8000/docs"]
    entrainer --> apilocale["api-locale<br/>uvicorn --reload"]
    entrainer --> supervision["supervision<br/>API, PostgreSQL, Prometheus, Grafana"]
    entrainer --> production["production<br/>archive le temps réel, prévision J+1"]
    entrainer --> derive["derive<br/>rapports Evidently dans reports/"]

    supervision --> trafic["trafic<br/>requêtes vers /predict"]
    supervision --> metriques["metriques<br/>recharge PostgreSQL"]
    production --> metriques

    api --> arreter["arreter<br/>docker compose down"]
    trafic --> arreter
    metriques --> arreter
```

| Commande | Action |
|---|---|
| `python taches.py installer` | Crée `.venv` (Python 3.12), installe les dépendances et `.env` |
| `python taches.py pipeline` | Données, entraînement et tests, de bout en bout |
| `python taches.py donnees` | Télécharge et prépare les données |
| `python taches.py entrainer` | Entraîne, exporte et vérifie le champion |
| `python taches.py tests` | Ruff et pytest avec couverture |
| `python taches.py mlflow` | MLflow sur http://localhost:5000 |
| `python taches.py api` | API dans Docker, http://localhost:8000/docs |
| `python taches.py api-locale` | API sans Docker (uvicorn `--reload`) |
| `python taches.py supervision` | API, PostgreSQL, Prometheus et Grafana |
| `python taches.py trafic` | Envoie du trafic à l'API (`--duree`, `--par-seconde`, `--invalides`) |
| `python taches.py production` | Archive le temps réel et prédit le lendemain, en local |
| `python taches.py metriques` | Recharge les métriques de production dans PostgreSQL |
| `python taches.py derive` | Rapports Evidently dans `reports/` |
| `python taches.py arreter` | Arrête les conteneurs |

## Interfaces

| Interface | URL |
|---|---|
| API | http://localhost:8000/docs |
| Métriques de l'API | http://localhost:8000/metrics |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (admin / admin) |
| MLflow | http://localhost:5000 |
