import json

from src.serving import export_champion as ec
from src.training import train as tr
from tests.test_training import config, jeu_horaire


def test_export_puis_chargement_donne_le_meme_champion(tmp_path):
    cfg = config(tmp_path)
    df = jeu_horaire("2023-01-01", 24 * 70)
    meilleur, version, _ = tr.run_training(df, cfg, racine=tmp_path)

    info = ec.export_champion(
        cfg["mlflow"], "champion", "models/champion", racine=tmp_path
    )
    modele, version_chargee = ec.load_exported("models/champion", racine=tmp_path)

    assert info["version"] == str(version) == version_chargee
    assert info["modele"] == meilleur["nom"]
    assert json.loads((tmp_path / "models/champion/champion.json").read_text())[
        "val_mae"
    ]
    variables = cfg["categorielles"] + cfg["numeriques"]
    assert len(modele.predict(df[variables].head(3))) == 3


def test_reexporter_remplace_l_ancien_dossier_sans_tmp(tmp_path):
    cfg = config(tmp_path)
    tr.run_training(jeu_horaire("2023-01-01", 24 * 70), cfg, racine=tmp_path)

    ec.export_champion(cfg["mlflow"], "champion", "models/champion", racine=tmp_path)
    ec.export_champion(cfg["mlflow"], "champion", "models/champion", racine=tmp_path)

    assert (tmp_path / "models/champion/MLmodel").exists()
    assert not (tmp_path / "models/champion.tmp").exists()
