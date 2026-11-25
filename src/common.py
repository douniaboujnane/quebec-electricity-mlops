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
