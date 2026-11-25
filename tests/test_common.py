from src.common import PROJECT_ROOT, load_config


def test_project_root_est_la_racine_du_depot():
    assert (PROJECT_ROOT / "src" / "common.py").exists()
    assert (PROJECT_ROOT / "configs").is_dir()


def test_load_config_lit_le_yaml_par_son_nom(tmp_path):
    (tmp_path / "exemple.yaml").write_text(
        "section:\n  cle: valeur\n", encoding="utf-8"
    )

    config = load_config("exemple", config_dir=tmp_path)

    assert config == {"section": {"cle": "valeur"}}


def test_load_config_lit_les_vraies_configs_du_projet():
    assert "ingestion" in load_config("ingestion")
    assert "preprocessing" in load_config("preprocessing")
