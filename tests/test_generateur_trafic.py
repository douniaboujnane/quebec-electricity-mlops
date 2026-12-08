from datetime import UTC, datetime
from random import Random

import requests

from src.monitoring import generateur_trafic as gt

MAINTENANT = datetime(2026, 12, 7, 12, tzinfo=UTC)


class Reponse:
    def __init__(self, code):
        self.status_code = code


def test_requete_valide_respecte_le_contrat_de_l_api():
    corps = gt.requete_valide(Random(1), MAINTENANT)

    assert 1 <= len(corps["heures"]) <= 24
    for heure in corps["heures"]:
        assert datetime.fromisoformat(heure["date"]).tzinfo is not None
        assert 0 < heure["lag_24h"] < 60000
        assert -50 <= heure["temperature_ponderee"] <= 45


def test_requete_invalide_viole_une_regle():
    for graine in range(20):
        corps = gt.requete_invalide(Random(graine), MAINTENANT)
        heures = corps["heures"]
        assert (
            not heures
            or datetime.fromisoformat(heures[0]["date"]).tzinfo is None
            or heures[0]["temperature_ponderee"] > 45
            or heures[0]["lag_24h"] <= 0
        )


def test_envoyer_compte_les_codes_et_les_erreurs_reseau():
    reponses = iter([Reponse(200), Reponse(422), requests.ConnectionError()])

    def poster(url, json, timeout):
        reponse = next(reponses, Reponse(200))
        if isinstance(reponse, Exception):
            raise reponse
        return reponse

    codes = gt.envoyer("http://x", 0.05, 1000, 0.5, graine=3, poster=poster)

    assert codes.get(200, 0) >= 1
    assert codes[422] == 1
    assert codes["erreur"] == 1
