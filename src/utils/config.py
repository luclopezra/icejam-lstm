"""
Configuration loading.

"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file as a Python dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    logger.info(f"Loaded configuration from {path}")
    return cfg
