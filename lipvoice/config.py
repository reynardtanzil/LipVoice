"""Load konfigurasi YAML + override dari command line (key.sub=value)."""
from __future__ import annotations

import copy

import yaml


def _set(d: dict, dotted: str, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(value) if isinstance(value, str) else value


def load_config(path: str = "configs/default.yaml", overrides: list[str] | None = None) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"Override harus berbentuk key=value, dapat: {ov}")
        k, v = ov.split("=", 1)
        _set(cfg, k, v)
    return cfg
