"""Load the project settings from config.yaml."""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Read config.yaml and return it as a dictionary."""
    with open(config_path, encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def project_path(relative_path: str) -> Path:
    """Turn a path written relative to the project root into an absolute path."""
    return PROJECT_ROOT / relative_path
