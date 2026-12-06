import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("evidently", exc_type=ImportError)

from src.monitoring import drift_report as dr

MANIFESTE = {
    "reference": "reference",
    "variables": ["heure", "lag_24h", "temperature_ponderee"],
    "colonnes_derive": ["lag_24h", "temperature_ponderee"],
    "cible": "demande_mw",
    "prediction": "prediction_mw",
    "methode_numerique": "wasserstein",
    "seuil": 0.1,
}


def jeu(decalage_temperature=0.0, graine=0):
    rng = np.random.default_rng(graine)
    n = 500
    return pd.DataFrame(
        {
            "heure": rng.integers(0, 24, n),
            "lag_24h": rng.normal(20000, 1000, n),
            "temperature_ponderee": rng.normal(-3, 4, n) + decalage_temperature,
            "demande_mw": rng.normal(20000, 1000, n),
            "prediction_mw": rng.normal(20000, 1000, n),
        }
    )


def test_run_comparison_detecte_une_temperature_decalee():
    _, resume = dr.run_comparison(jeu(graine=1), jeu(6.0, graine=2), MANIFESTE)

    assert "temperature_ponderee" in resume["colonnes_derivees"]
    assert "lag_24h" not in resume["colonnes_derivees"]
    assert resume["colonnes"]["temperature_ponderee"]["score"] > 1.0


def test_run_comparison_sans_decalage_ne_signale_rien():
    _, resume = dr.run_comparison(jeu(graine=1), jeu(graine=2), MANIFESTE)

    assert resume["colonnes_derivees"] == []
    assert resume["mae_mw"] > 0


def test_main_ecrit_les_rapports_et_le_resume(tmp_path, monkeypatch):
    donnees = tmp_path / "data/drift"
    donnees.mkdir(parents=True)
    jeu(graine=1).to_parquet(donnees / "reference.parquet")
    jeu(6.0, graine=2).to_parquet(donnees / "simulation.parquet")
    manifeste = {
        **MANIFESTE,
        "jeux": [
            {"nom": "reference", "role": "reference", "lignes": 500},
            {"nom": "simulation", "role": "simulation", "lignes": 500},
            {"nom": "production", "role": "production", "lignes": 0},
        ],
    }
    (donnees / "manifeste.json").write_text(json.dumps(manifeste), encoding="utf-8")
    monkeypatch.setattr(dr, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        dr,
        "load_config",
        lambda nom: {
            "drift": {"dossier_donnees": "data/drift", "dossier_rapports": "reports"}
        },
    )

    dr.main()

    resume = json.loads(
        (tmp_path / "reports/derive_resume.json").read_text(encoding="utf-8")
    )
    assert list(resume["comparaisons"]) == ["simulation"]
    assert (tmp_path / "reports/derive_simulation.html").exists()
