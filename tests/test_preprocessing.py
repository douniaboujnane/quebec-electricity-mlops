import pandas as pd
import pytest

from src.preprocessing import clean_demand


def heures(*textes):
    return pd.to_datetime(list(textes), utc=True)


def test_deduplicate_moyenne_les_doublons_du_changement_d_heure():
    df = pd.DataFrame(
        {
            "date": heures("2019-11-03 06:00", "2019-11-03 06:00", "2019-11-03 07:00"),
            "moyenne_mw": [18301.79, 17963.20, 17500.00],
        }
    )

    serie = clean_demand.deduplicate(df)

    assert len(serie) == 2
    assert serie.loc[pd.Timestamp("2019-11-03 06:00", tz="UTC")] == pytest.approx(
        18132.495
    )


def test_deduplicate_trie_par_date():
    df = pd.DataFrame(
        {
            "date": heures("2024-01-01 10:00", "2024-01-01 07:00", "2024-01-01 08:00"),
            "moyenne_mw": [3.0, 1.0, 2.0],
        }
    )

    serie = clean_demand.deduplicate(df)

    assert serie.index.is_monotonic_increasing
    assert list(serie) == [1.0, 2.0, 3.0]


def test_fill_missing_hours_ajoute_l_heure_absente_vide():
    serie = pd.Series(
        [100.0, 300.0], index=heures("2019-11-03 04:00", "2019-11-03 06:00")
    )

    resultat = clean_demand.fill_missing_hours(serie)

    assert len(resultat) == 3
    assert pd.isna(resultat.loc[pd.Timestamp("2019-11-03 05:00", tz="UTC")])


def test_clean_coupe_avant_la_date_de_debut():
    serie = pd.Series(
        [1.0, 2.0, 3.0],
        index=heures("2019-06-30 23:00", "2019-07-01 00:00", "2019-07-01 01:00"),
    )

    resultat = clean_demand.clean(serie, start_date="2019-07-01")

    assert resultat.index.min() == pd.Timestamp("2019-07-01 00:00", tz="UTC")
    assert len(resultat) == 2


def test_clean_comble_un_trou_court_par_la_moyenne_des_voisines():
    serie = pd.Series(
        [100.0, None, 300.0],
        index=heures("2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 02:00"),
    )

    resultat = clean_demand.clean(serie, start_date="2020-01-01", limit=4)

    assert resultat.loc[pd.Timestamp("2020-01-01 01:00", tz="UTC")] == pytest.approx(
        200.0
    )
    assert resultat.isna().sum() == 0


def test_clean_trou_trop_long_leve_valueerror():
    index = pd.date_range("2020-01-01 00:00", periods=7, freq="h", tz="UTC")
    serie = pd.Series([100.0, None, None, None, None, None, 700.0], index=index)

    with pytest.raises(ValueError):
        clean_demand.clean(serie, start_date="2020-01-01", limit=4)


def test_save_processed_ecrit_un_parquet_relisible_sans_tmp(tmp_path):
    serie = pd.Series([1.0, 2.0], index=heures("2020-01-01 00:00", "2020-01-01 01:00"))
    serie.index.name = "date"
    sortie = tmp_path / "processed" / "demande_propre.parquet"

    fichier = clean_demand.save_processed(serie, sortie)

    relu = pd.read_parquet(fichier)
    assert list(relu.columns) == ["demande_mw"]
    assert list(relu["demande_mw"]) == [1.0, 2.0]
    assert list(tmp_path.rglob("*.tmp")) == []


def test_pipeline_complet_sans_trou_ni_doublon():
    df = pd.DataFrame(
        {
            "date": heures(
                "2019-11-03 04:00",
                "2019-11-03 06:00",
                "2019-11-03 06:00",
                "2019-11-03 07:00",
            ),
            "moyenne_mw": [100.0, 300.0, 310.0, None],
        }
    )
    df.loc[len(df)] = [pd.Timestamp("2019-11-03 08:00", tz="UTC"), 500.0]

    serie = clean_demand.deduplicate(df)
    serie = clean_demand.fill_missing_hours(serie)
    serie = clean_demand.clean(serie, start_date="2019-11-03", limit=4)

    assert len(serie) == 5
    assert serie.isna().sum() == 0
    assert not serie.index.duplicated().any()
