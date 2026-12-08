import argparse
import logging
import random
import time
from datetime import UTC, datetime, timedelta

import requests

from src.common import setup_logging

logger = logging.getLogger("monitoring.trafic")


def requete_valide(aleatoire, maintenant):
    debut = maintenant + timedelta(hours=aleatoire.randint(1, 48))
    return {
        "heures": [
            {
                "date": (debut + timedelta(hours=i)).isoformat(),
                "lag_24h": round(aleatoire.uniform(18000, 38000), 1),
                "temperature_ponderee": round(aleatoire.uniform(-30, 10), 1),
            }
            for i in range(aleatoire.randint(1, 24))
        ]
    }


def requete_invalide(aleatoire, maintenant):
    heure = {
        "date": maintenant.isoformat(),
        "lag_24h": 25000.0,
        "temperature_ponderee": -10.0,
    }
    defaut = aleatoire.choice(["fuseau", "temperature", "lag", "vide"])
    if defaut == "fuseau":
        heure["date"] = maintenant.replace(tzinfo=None).isoformat()
    elif defaut == "temperature":
        heure["temperature_ponderee"] = 80.0
    elif defaut == "lag":
        heure["lag_24h"] = -1.0
    else:
        return {"heures": []}
    return {"heures": [heure]}


def envoyer(url, duree_s, par_seconde, part_invalide, graine=None, poster=None):
    poster = poster or requests.post
    aleatoire = random.Random(graine)
    codes = {}
    fin = time.monotonic() + duree_s
    while time.monotonic() < fin:
        maintenant = datetime.now(UTC)
        if aleatoire.random() < part_invalide:
            corps = requete_invalide(aleatoire, maintenant)
        else:
            corps = requete_valide(aleatoire, maintenant)
        try:
            code = poster(f"{url}/predict", json=corps, timeout=5).status_code
        except requests.RequestException:
            code = "erreur"
        codes[code] = codes.get(code, 0) + 1
        time.sleep(1 / par_seconde)
    logger.info("trafic_termine codes=%s", codes)
    return codes


def main(argv=None):
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--duree", type=float, default=120)
    parser.add_argument("--par-seconde", type=float, default=5)
    parser.add_argument("--invalides", type=float, default=0.05)
    args = parser.parse_args(argv)
    envoyer(args.url, args.duree, args.par_seconde, args.invalides)


if __name__ == "__main__":
    main()
