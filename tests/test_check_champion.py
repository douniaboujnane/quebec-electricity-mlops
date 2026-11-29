import json

from src.serving import check_champion as cc
from src.serving import export_champion as ec
from src.training import train as tr
from tests.test_training import config, jeu_horaire

BARRIERE = {"mape_max_pct": 50.0, "demande_min_mw": 0, "demande_max_mw": 100000}


def champion_exporte(tmp_path):
    cfg = config(tmp_path)
    tr.run_training(jeu_horaire("2023-01-01", 24 * 70), cfg, racine=tmp_path)
    ec.export_champion(cfg["mlflow"], "champion", "models/champion", racine=tmp_path)


def test_check_champion_valide_passe(tmp_path):
    champion_exporte(tmp_path)

    assert cc.check_champion("models/champion", BARRIERE, racine=tmp_path) == []


def test_check_champion_mape_trop_elevee_echoue(tmp_path):
    champion_exporte(tmp_path)
    info_path = tmp_path / "models/champion/champion.json"
    info = json.loads(info_path.read_text())
    info["val_mape"] = 99.0
    info_path.write_text(json.dumps(info))

    erreurs = cc.check_champion("models/champion", BARRIERE, racine=tmp_path)

    assert any("val_mape" in e for e in erreurs)


def test_check_champion_predictions_hors_plage_echoue(tmp_path):
    champion_exporte(tmp_path)
    barriere = {**BARRIERE, "demande_min_mw": 90000}

    erreurs = cc.check_champion("models/champion", barriere, racine=tmp_path)

    assert any("hors de" in e for e in erreurs)
