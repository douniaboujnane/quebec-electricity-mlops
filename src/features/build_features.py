import logging

import holidays
import pandas as pd

from src.common import PROJECT_ROOT, load_config, save_parquet, setup_logging

logger = logging.getLogger("features.build_features")


def load_processed(path):
    df = pd.read_parquet(path)
    logger.info("lecture_fin fichier=%s lignes=%d", path, len(df))
    return df


def add_calendar(df, timezone_locale, province):
    df = df.copy()
    heure_locale = df.index.tz_convert(timezone_locale)
    df["heure"] = heure_locale.hour
    df["jour_semaine"] = heure_locale.day_of_week
    df["mois"] = heure_locale.month
    annees = range(heure_locale.year.min(), heure_locale.year.max() + 1)
    feries = holidays.Canada(subdiv=province, years=annees)
    df["ferie"] = [int(d in feries) for d in heure_locale.date]
    return df


def add_lags(df, lags_heures, horizon_heures, colonne="demande_mw"):
    trop_courts = [lag for lag in lags_heures if lag < horizon_heures]
    if trop_courts:
        raise ValueError(
            f"lags {trop_courts} plus courts que l'horizon de {horizon_heures} h : fuite de données"
        )
    df = df.copy()
    for lag in lags_heures:
        df[f"lag_{lag}h"] = df[colonne].shift(lag)
    return df


def add_temperature(df, meteo, colonne="temperature_ponderee"):
    df = df.copy()
    temperature = meteo[colonne].copy()
    temperature.index = pd.DatetimeIndex(temperature.index).as_unit("ns")
    df.index = pd.DatetimeIndex(df.index).as_unit("ns")
    df[colonne] = temperature.reindex(df.index)
    return df


def build_features(
    df, timezone_locale, province, lags_heures, horizon_heures, meteo=None
):
    df = add_calendar(df, timezone_locale, province)
    df = add_lags(df, lags_heures, horizon_heures)
    if meteo is not None:
        df = add_temperature(df, meteo)
    avant = len(df)
    df = df.dropna()
    logger.info(
        "variables_fin colonnes=%s lignes_retirees=%d",
        list(df.columns),
        avant - len(df),
    )
    return df


def main():
    setup_logging()
    try:
        cfg = load_config("features")["features"]
        df = load_processed(PROJECT_ROOT / cfg["input_path"])
        meteo = None
        if cfg.get("meteo_path"):
            meteo = pd.read_parquet(PROJECT_ROOT / cfg["meteo_path"])
        df = build_features(
            df,
            timezone_locale=cfg["timezone_locale"],
            province=cfg["province"],
            lags_heures=cfg["lags_heures"],
            horizon_heures=cfg["horizon_heures"],
            meteo=meteo,
        )
        fichier = save_parquet(df, PROJECT_ROOT / cfg["output_path"])
        logger.info("features_fin fichier=%s lignes=%d", fichier, len(df))
    except Exception:
        logger.exception("features_echec")
        raise


if __name__ == "__main__":
    main()
