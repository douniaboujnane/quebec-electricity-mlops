import pandas as pd
import pytest
import requests

from src.ingestion import hq_realtime as rt


def payload(*points):
    return {
        "details": [
            {"date": d, "valeurs": {"demandeTotal": v}}
            if v is not None
            else {"date": d}
            for d, v in points
        ]
    }


def utc(texte):
    return pd.Timestamp(texte, tz="UTC")


def test_parse_convertit_l_heure_du_quebec_en_utc():
    df = rt.parse(payload(("2026-11-27T00:00:00", 23489.0)), "America/Toronto")

    assert df.index[0] == utc("2026-11-27 05:00")
    assert df["demande_mw"].iloc[0] == 23489.0


def test_parse_heure_d_ete_utc_moins_4():
    df = rt.parse(payload(("2026-07-01T00:00:00", 18000.0)), "America/Toronto")

    assert df.index[0] == utc("2026-07-01 04:00")


def test_parse_ignore_les_points_sans_valeur():
    df = rt.parse(
        payload(("2026-11-28T17:30:00", 25000.0), ("2026-11-28T17:45:00", None)),
        "America/Toronto",
    )

    assert len(df) == 1


def test_parse_ignore_l_heure_ambigue_du_recul_de_l_heure():
    df = rt.parse(
        payload(("2026-11-01T00:45:00", 1.0), ("2026-11-01T01:15:00", 2.0)),
        "America/Toronto",
    )

    assert list(df["demande_mw"]) == [1.0]


def test_merge_sans_doublon_et_trie():
    archive = rt.parse(
        payload(("2026-11-27T00:00:00", 1.0), ("2026-11-27T00:15:00", 2.0)),
        "America/Toronto",
    )
    nouveau = rt.parse(
        payload(("2026-11-27T00:15:00", 2.5), ("2026-11-27T00:30:00", 3.0)),
        "America/Toronto",
    )

    resultat = rt.merge(archive, nouveau)

    assert list(resultat["demande_mw"]) == [1.0, 2.5, 3.0]
    assert not resultat.index.duplicated().any()
    assert resultat.index.is_monotonic_increasing


def test_merge_est_idempotent():
    nouveau = rt.parse(payload(("2026-11-27T00:00:00", 1.0)), "America/Toronto")

    une_fois = rt.merge(rt.load_archive("inexistant.parquet"), nouveau)
    deux_fois = rt.merge(une_fois, nouveau)

    pd.testing.assert_frame_equal(une_fois, deux_fois)


class FakeResponse:
    def __init__(self, data, status_code=200):
        self._data = data
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Server Error")

    def json(self):
        return self._data


def config():
    return {
        "url": "https://exemple.test/demande.json",
        "timeout_s": 60,
        "timezone_source": "America/Toronto",
        "archive_path": "data/archive/demande.parquet",
    }


def test_run_archive_deux_executions_ne_creent_pas_de_doublon(tmp_path, monkeypatch):
    data = payload(("2026-11-27T00:00:00", 1.0), ("2026-11-27T00:15:00", 2.0))
    monkeypatch.setattr(rt.requests, "get", lambda url, timeout: FakeResponse(data))

    rt.run_archive(config(), racine=tmp_path)
    resultat = rt.run_archive(config(), racine=tmp_path)

    assert len(resultat) == 2
    assert (tmp_path / "data" / "archive" / "demande.parquet").exists()


def test_run_archive_erreur_serveur_leve_httperror(tmp_path, monkeypatch):
    monkeypatch.setattr(
        rt.requests, "get", lambda url, timeout: FakeResponse({}, status_code=503)
    )

    with pytest.raises(requests.HTTPError):
        rt.run_archive(config(), racine=tmp_path)
