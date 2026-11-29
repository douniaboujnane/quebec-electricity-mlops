import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from src.training import train as tr


def jeu_horaire(debut, n):
    index = pd.date_range(debut, periods=n, freq="h", tz="UTC", name="date")
    rng = np.random.default_rng(0)
    heure = index.hour
    demande = 20000 + 3000 * np.sin(2 * np.pi * heure / 24) + rng.normal(0, 100, n)
    df = pd.DataFrame(
        {
            "demande_mw": demande,
            "heure": heure,
            "jour_semaine": index.day_of_week,
            "mois": index.month,
            "ferie": 0,
        },
        index=index,
    )
    df["lag_24h"] = df["demande_mw"].shift(24)
    df["lag_168h"] = df["demande_mw"].shift(168)
    return df.dropna()


def config(tmp_path):
    return {
        "cible": "demande_mw",
        "categorielles": ["heure", "jour_semaine", "mois"],
        "numeriques": ["ferie", "lag_24h"],
        "naif_colonne": "lag_24h",
        "fin_train": "2023-01-31",
        "fin_validation": "2023-02-28",
        "mlflow": {
            "tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}",
            "artifacts_dir": str(tmp_path / "mlruns"),
            "experience": "test-experience",
            "nom_modele": "test-modele",
        },
        "ridge": {"alpha": 1.0},
        "lightgbm": {"n_estimators": 20, "learning_rate": 0.1, "random_state": 42},
    }


def test_split_respecte_l_ordre_du_temps_sans_chevauchement():
    df = jeu_horaire("2023-01-01", 24 * 90)

    train, val, test = tr.split(df, "2023-01-31", "2023-02-28")

    assert train.index.max() < val.index.min()
    assert val.index.max() < test.index.min()
    assert len(train) + len(val) + len(test) == len(df)
    assert train.index.max() == pd.Timestamp("2023-01-31 23:00", tz="UTC")
    assert val.index.min() == pd.Timestamp("2023-02-01 00:00", tz="UTC")


def test_naif_saisonnier_predit_la_demande_de_la_veille():
    X = pd.DataFrame({"lag_168h": [100.0, 200.0], "lag_24h": [1.0, 2.0]})

    prediction = tr.NaifSaisonnier(colonne="lag_24h").fit(X).predict(X)

    assert list(prediction) == [1.0, 2.0]


def test_build_models_naif_utilise_la_colonne_de_la_config(tmp_path):
    modeles = tr.build_models(config(tmp_path))

    assert modeles["naif_saisonnier"].colonne == "lag_24h"


def test_evaluate_calcule_mae_et_mape():
    metriques = tr.evaluate([100.0, 200.0], [110.0, 180.0])

    assert metriques["val_mae"] == pytest.approx(15.0)
    assert metriques["val_mape"] == pytest.approx(10.0)


def test_build_models_contient_les_trois_modeles(tmp_path):
    modeles = tr.build_models(config(tmp_path))

    assert set(modeles) == {"naif_saisonnier", "ridge", "lightgbm"}


def test_run_training_enregistre_trois_runs_et_un_champion(tmp_path):
    df = jeu_horaire("2023-01-01", 24 * 70)
    cfg = config(tmp_path)

    meilleur, version, promu = tr.run_training(df, cfg, racine=tmp_path)

    client = MlflowClient()
    experience = client.get_experiment_by_name("test-experience")
    runs = client.search_runs([experience.experiment_id])
    assert len(runs) == 3
    assert all("val_mae" in r.data.metrics for r in runs)

    assert promu
    champion = client.get_model_version_by_alias("test-modele", "champion")
    assert champion.version == version
    assert meilleur["val_mae"] == min(r.data.metrics["val_mae"] for r in runs)


def test_doit_promouvoir_premier_champion():
    assert tr.doit_promouvoir("lightgbm", 900.0, None)[0]


def test_doit_promouvoir_meilleur_que_le_champion():
    assert tr.doit_promouvoir("lightgbm", 500.0, 900.0)[0]


def test_doit_promouvoir_refuse_si_pas_meilleur_que_le_champion():
    promu, raison = tr.doit_promouvoir("lightgbm", 950.0, 900.0)

    assert not promu
    assert "champion" in raison


def test_doit_promouvoir_refuse_le_naif():
    assert not tr.doit_promouvoir("naif_saisonnier", 100.0, None)[0]


def test_reentrainer_sans_amelioration_garde_l_ancien_champion(tmp_path):
    df = jeu_horaire("2023-01-01", 24 * 70)
    cfg = config(tmp_path)

    _, version_1, _ = tr.run_training(df, cfg, racine=tmp_path)
    _, version_2, promu = tr.run_training(df, cfg, racine=tmp_path)

    assert not promu
    champion = MlflowClient().get_model_version_by_alias("test-modele", "champion")
    assert champion.version == version_1 != version_2
