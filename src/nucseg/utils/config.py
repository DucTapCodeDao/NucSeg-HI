"""YAML configuration loading with inheritance and command-line overrides.

STATUS: implemented (repo setup). Owner for future changes: M2.

Every experiment is described by ONE YAML file. A file may inherit from other
files through the ``_base_`` key (paths are relative to the file itself):

    _base_:
      - ../../base.yaml
      - ../../model/unet.yaml
    train:
      max_steps: 10000

Bases are merged left-to-right, then the file's own keys are merged on top.
Dictionaries are merged recursively; every other value (including lists) is
replaced. Overrides from the command line use dotted keys::

    python scripts/train.py --config X.yaml --set train.optimizer.lr=3e-4 seed=1
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml

BASE_KEY = "_base_"


class Config(dict):
    """A ``dict`` that also allows attribute access (``cfg.train.lr``)."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def to_dict(self) -> dict:
        return _to_plain(self)


def _to_config(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Config({k: _to_config(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_config(v) for v in obj]
    return obj


def _to_plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_plain(v) for v in obj]
    return obj


def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict: ``override`` merged recursively onto ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_raw(path: Path, _stack: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in _stack:
        chain = " -> ".join(str(p) for p in (*_stack, path))
        raise ValueError(f"Circular _base_ inheritance: {chain}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must contain a mapping at top level")

    bases = data.pop(BASE_KEY, [])
    if isinstance(bases, str):
        bases = [bases]
    merged: dict = {}
    for base in bases:
        merged = deep_merge(merged, _load_raw(path.parent / base, (*_stack, path)))
    return deep_merge(merged, data)


def parse_value(text: str) -> Any:
    """Parse a CLI override value with YAML rules (``1e-3`` -> float, ``true`` -> bool)."""
    value = yaml.safe_load(text)
    if isinstance(value, str):  # PyYAML reads "3e-4" (no dot) as a string
        try:
            return float(value)
        except ValueError:
            pass
    return value


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Apply ``key.sub=value`` strings to ``cfg`` (returns a new dict)."""
    out = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"Cannot set {key}: {part} is not a mapping")
        node[parts[-1]] = parse_value(raw)
    return out


_PLACEHOLDER = re.compile(r"\$\{([A-Za-z0-9_.]+)\}")


def _lookup(cfg: dict, dotted: str) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"Placeholder ${{{dotted}}} not found in config")
        node = node[part]
    return node


def resolve_placeholders(cfg: dict) -> dict:
    """Replace ``${key.sub}`` inside string values with other config values.

    Example: ``init_from: outputs/pretrain/seed${seed}/checkpoints/best.pt``.
    Called by load_config after the overrides, so ``--set seed=2`` is respected.
    """

    def walk(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: walk(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [walk(v) for v in obj]
        if isinstance(obj, str):
            return _PLACEHOLDER.sub(lambda m: str(_lookup(cfg, m.group(1))), obj)
        return obj

    return walk(cfg)


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load a YAML config (resolving ``_base_``), apply CLI overrides, fill ``${...}``."""
    path = Path(path)
    cfg = _load_raw(path)
    cfg = apply_overrides(cfg, overrides)
    cfg = resolve_placeholders(cfg)
    cfg.setdefault("experiment", {})
    cfg["experiment"].setdefault("name", path.stem)
    cfg["experiment"]["config_path"] = str(path).replace("\\", "/")
    return _to_config(cfg)


def save_config(cfg: dict, path: str | Path) -> None:
    """Write the fully-resolved config next to the run outputs (reproducibility)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_to_plain(cfg), f, sort_keys=False, allow_unicode=True)
