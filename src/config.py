from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "config.yaml"


def load_config(path=CONFIG_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def repo_path(p):
    # resolve a config path relative to the repo root
    p = Path(p)
    return p if p.is_absolute() else ROOT / p
