"""
YAML configuration loader with inheritance support.

Supports a `_base_` key that loads a parent config and merges overrides.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import yaml


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge override into base dict."""
    merged = base.copy()
    for key, value in override.items():
        if key == "_base_":
            continue
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML config file, resolving `_base_` inheritance.

    Args:
        path: Path to the YAML config file.

    Returns:
        Merged configuration dictionary.
    """
    with open(path, "r") as f:
        cfg = yaml.safe_load(f) or {}

    if "_base_" in cfg:
        base_path = os.path.join(os.path.dirname(path), cfg["_base_"])
        base_cfg = load_config(base_path)
        cfg = _deep_merge(base_cfg, cfg)

    return cfg


def merge_configs(base: Dict, overrides: Dict) -> Dict:
    """Merge CLI overrides into a config dict."""
    return _deep_merge(base, overrides)
