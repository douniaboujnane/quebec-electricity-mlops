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

## Exécution

| Commande | Action |
|---|---|
| `python taches.py pipeline` | Données, entraînement et tests, de bout en bout |
| `python taches.py donnees` | Télécharge et prépare les données |
| `python taches.py entrainer` | Entraîne, exporte et vérifie le champion |
| `python taches.py tests` | Ruff et pytest avec couverture |
| `python taches.py mlflow` | MLflow sur http://localhost:5000 |
| `python taches.py api` | API dans Docker, http://localhost:8000/docs |
| `python taches.py supervision` | API, PostgreSQL, Prometheus et Grafana |
| `python taches.py trafic` | Envoie du trafic à l'API pour remplir les graphiques |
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
