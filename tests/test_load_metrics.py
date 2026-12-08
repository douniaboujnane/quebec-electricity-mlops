from datetime import UTC, date, datetime

import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from src.monitoring import load_metrics as lm
from src.serving.predict_daily import heures_du_jour

TZ = "America/Toronto"


def predictions_du_jour(jour, valeur=20000.0, source="prevision"):
    heures = heures_du_jour(jour, TZ)
    return pd.DataFrame(
        {
            "prediction_mw": valeur,
            "jour_cible": str(jour),
            "version_modele": "3",
            "cree_le": "2026-12-04T05:38:00+00:00",
            "source_temperature": source,
        },
        index=heures,
    )


def reel_horaire(jour, valeur=21000.0, heures=None):
    index = heures_du_jour(jour, TZ)
    if heures is not None:
        index = index[:heures]
    return pd.Series(valeur, index=index, name="demande_mw")


def test_hourly_comparison_calcule_l_ecart():
    comparaison = lm.hourly_comparison(
        predictions_du_jour(date(2026, 12, 4)), reel_horaire(date(2026, 12, 4))
    )

    assert len(comparaison) == 24
    assert (comparaison["ecart_mw"] == -1000.0).all()
    assert list(comparaison.columns) == lm.COLONNES_COMPARAISON


def test_hourly_comparison_garde_les_heures_pas_encore_mesurees():
    comparaison = lm.hourly_comparison(
        predictions_du_jour(date(2026, 12, 4)),
        reel_horaire(date(2026, 12, 4), heures=5),
    )

    assert len(comparaison) == 24
    assert comparaison["reel_mw"].notna().sum() == 5


def test_hourly_comparison_accepte_les_anciennes_predictions_sans_source():
    anciennes = predictions_du_jour(date(2026, 11, 29)).drop(
        columns="source_temperature"
    )

    comparaison = lm.hourly_comparison(anciennes, reel_horaire(date(2026, 11, 29)))

    assert comparaison["source_temperature"].isna().all()
    assert comparaison["temperature_ponderee"].isna().all()


def test_hourly_comparison_garde_la_temperature_donnee_au_modele():
    predictions = predictions_du_jour(date(2026, 12, 7)).assign(
        temperature_ponderee=-14.0, lag_24h=22000.0
    )

    comparaison = lm.hourly_comparison(predictions, reel_horaire(date(2026, 12, 7)))

    assert (comparaison["temperature_ponderee"] == -14.0).all()
    assert (comparaison["lag_24h"] == 22000.0).all()


def test_daily_evaluation_ignore_les_jours_partiels():
    predictions = pd.concat(
        [predictions_du_jour(date(2026, 12, 4)), predictions_du_jour(date(2026, 12, 5))]
    )
    reel = pd.concat(
        [reel_horaire(date(2026, 12, 4)), reel_horaire(date(2026, 12, 5), heures=1)]
    )

    evaluation = lm.daily_evaluation(lm.hourly_comparison(predictions, reel), TZ)

    assert evaluation["jour"].tolist() == [date(2026, 12, 4)]
    ligne = evaluation.iloc[0]
    assert ligne["mae_mw"] == 1000.0
    assert ligne["biais_mw"] == -1000.0
    assert ligne["mape_pct"] == pytest.approx(100 * 1000 / 21000)
    assert ligne["heures"] == 24


def test_daily_evaluation_accepte_un_jour_de_changement_d_heure():
    jour = date(2026, 11, 1)
    comparaison = lm.hourly_comparison(predictions_du_jour(jour), reel_horaire(jour))

    evaluation = lm.daily_evaluation(comparaison, TZ)

    assert evaluation["heures"].tolist() == [25]


def test_daily_evaluation_sans_mesure_renvoie_un_tableau_vide():
    comparaison = lm.hourly_comparison(
        predictions_du_jour(date(2026, 12, 6)),
        reel_horaire(date(2026, 12, 6)).iloc[0:0],
    )

    assert lm.daily_evaluation(comparaison, TZ).empty


def test_pipeline_status_resume_l_etat():
    archive = pd.DataFrame(
        {"demande_mw": [20000.0, None]},
        index=pd.DatetimeIndex(["2026-12-06 05:00", "2026-12-06 05:15"], tz="UTC"),
    )
    predictions = pd.concat(
        [predictions_du_jour(date(2026, 12, 5)), predictions_du_jour(date(2026, 12, 6))]
    )
    maintenant = datetime(2026, 12, 6, 6, 0, tzinfo=UTC)

    etat = lm.pipeline_status(archive, predictions, maintenant).iloc[0]

    assert etat["derniere_mesure"] == pd.Timestamp("2026-12-06 05:00", tz="UTC")
    assert etat["dernier_jour_cible"] == date(2026, 12, 6)
    assert etat["maj_le"] == pd.Timestamp(maintenant)


def test_write_tables_remplace_le_contenu():
    engine = create_engine("sqlite://")
    lm.write_tables(engine, {"t": pd.DataFrame({"a": [1, 2]})})
    lm.write_tables(engine, {"t": pd.DataFrame({"a": [3]})})

    with engine.connect() as connexion:
        lignes = connexion.execute(text("SELECT a FROM t")).fetchall()

    assert lignes == [(3,)]


class ModeleTemperature:
    metadata = None

    def predict(self, X):
        return (X["lag_24h"] - 100 * X["temperature_ponderee"]).to_numpy()


def test_past_days_needed_couvre_depuis_la_premiere_prevision():
    predictions = predictions_du_jour(date(2026, 11, 29))
    maintenant = datetime(2026, 12, 6, 15, 0, tzinfo=UTC)

    assert lm.past_days_needed(predictions, maintenant) == 9


def test_attribution_isole_l_erreur_due_a_la_temperature():
    jour = date(2026, 12, 5)
    veille = reel_horaire(date(2026, 12, 4), valeur=20000.0)
    heures = heures_du_jour(jour, TZ)
    reel = pd.concat([veille, pd.Series(21500.0, index=heures)])
    temperatures = pd.DataFrame(
        {"temperature_observee": -15.0, "temperature_prevue_veille": -8.0}, index=heures
    )
    evaluation = pd.DataFrame({"jour": [jour], "mae_mw": [800.0], "mape_pct": [3.7]})

    resultat = lm.attribution(
        evaluation,
        reel,
        temperatures,
        ModeleTemperature(),
        ["lag_24h", "temperature_ponderee"],
        TZ,
        "QC",
    ).iloc[0]

    assert resultat["mae_temperature_observee"] == 0.0
    assert resultat["mae_temperature_prevue"] == 700.0
    assert resultat["ecart_temperature"] == 7.0
    assert resultat["mae_publiee"] == 800.0
    assert resultat["mape_publiee"] == 3.7
    assert resultat["mape_temperature_observee"] == 0.0
    assert resultat["mape_temperature_prevue"] == pytest.approx(700 / 21500 * 100)


def test_attribution_sans_temperature_laisse_le_rejeu_vide():
    jour = date(2026, 12, 5)
    reel = pd.concat([reel_horaire(date(2026, 12, 4)), reel_horaire(jour)])
    temperatures = pd.DataFrame(
        {"temperature_observee": [], "temperature_prevue_veille": []},
        index=pd.DatetimeIndex([], tz="UTC"),
    )
    evaluation = pd.DataFrame({"jour": [jour], "mae_mw": [800.0], "mape_pct": [3.7]})

    resultat = lm.attribution(
        evaluation, reel, temperatures, ModeleTemperature(), ["lag_24h"], TZ, "QC"
    ).iloc[0]

    assert pd.isna(resultat["mae_temperature_observee"])
    assert pd.isna(resultat["mape_temperature_observee"])
    assert pd.isna(resultat["ecart_temperature"])
