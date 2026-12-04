"""Shared helpers: configuration, logging and safe file writing."""
import logging
import os
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None, base_dir=None):
    """Read config.yaml and turn its folder names into full paths."""
    path = Path(path or ROOT / "config.yaml")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = Path(base_dir or path.resolve().parent)
    config["paths"] = {name: base / value for name, value in config["paths"].items()}
    return config


def get_logger(log_dir):
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.INFO)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.StreamHandler(),
                    logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def write_csv(df, path):
    """Write to a temporary file first, so a crash never leaves half a CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    df.to_csv(temp, index=False, date_format="%Y-%m-%d %H:%M:%S")
    os.replace(temp, path)


def read_text_csv(path):
    """Read every column as text, so cleaning decides the data types."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)
