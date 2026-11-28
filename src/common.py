import logging
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def load_config(nom, config_dir=None):
    config_dir = Path(config_dir) if config_dir else PROJECT_ROOT / "configs"
    with open(config_dir / f"{nom}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format=LOG_FORMAT)


def save_parquet(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp)
    tmp.replace(path)
    return path


def resolve_tracking_uri(uri, racine=PROJECT_ROOT):
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        return f"sqlite:///{Path(racine) / uri.removeprefix('sqlite:///')}"
    return uri
