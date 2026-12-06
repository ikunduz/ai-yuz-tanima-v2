"""Loads the exhibit settings shared by the Python server and the browser.

config/varsayilan.json holds every default (maintained with the code).
config/deney.json holds only what this site changes (texts, durations, camera).
Keys in deney.json override the defaults, section by section.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    from .config import PROJECT_ROOT, AppConfig
except ImportError:
    from config import PROJECT_ROOT, AppConfig

log = logging.getLogger(__name__)

DEFAULTS_PATH = PROJECT_ROOT / "config" / "varsayilan.json"
SITE_PATH = PROJECT_ROOT / "config" / "deney.json"


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key.startswith("_"):
            continue  # "_aciklama" style comments
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return data


def load_exhibit_config(
    defaults_path: Path = DEFAULTS_PATH, site_path: Path = SITE_PATH
) -> Tuple[Dict[str, Any], List[str]]:
    """Returns (merged settings, warnings). Never raises for a broken site file."""
    warnings: List[str] = []
    defaults = _read_json(defaults_path)
    if not site_path.exists():
        return defaults, warnings
    try:
        site = _read_json(site_path)
    except Exception as exc:  # a typo in deney.json must not stop the exhibit
        message = f"{site_path.name} okunamadi, varsayilan ayarlar kullaniliyor: {exc}"
        log.error(message)
        warnings.append(message)
        return defaults, warnings
    return deep_merge(defaults, site), warnings


def apply_perception_settings(base: AppConfig, settings: Dict[str, Any]) -> AppConfig:
    """Copies matching keys of the "perception" section onto AppConfig."""
    known = {field.name: field for field in fields(AppConfig)}
    changes: Dict[str, Any] = {}
    for key, value in (settings.get("perception") or {}).items():
        if key.startswith("_"):
            continue
        if key not in known:
            log.warning("Bilinmeyen perception ayari yok sayildi: %s", key)
            continue
        current = getattr(base, key)
        try:
            if isinstance(current, bool):
                value = bool(value)
            elif isinstance(current, int):
                value = int(value)
            elif isinstance(current, float):
                value = float(value)
        except (TypeError, ValueError):
            log.warning("Gecersiz perception ayari yok sayildi: %s=%r", key, value)
            continue
        changes[key] = value
    return replace(base, **changes)
