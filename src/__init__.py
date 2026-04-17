# src/__init__.py
__version__ = "0.3.0"

from pathlib import Path
import yaml

_CONFIG_PATH = Path(__file__).parent.parent / "config" / "default.yaml"


def load_config(path: Path = _CONFIG_PATH) -> dict:
    """Load YAML config. Raises FileNotFoundError if path is missing."""
    with open(path, "r") as f:
        return yaml.safe_load(f)