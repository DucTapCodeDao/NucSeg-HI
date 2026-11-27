"""Tiny name -> class/function registry used for models and losses.

STATUS: implemented (repo setup).

Adding a new architecture = one file with ``@MODELS.register("name")`` + one YAML
file with ``model.name: name``. No change to the training loop (Mục 4.1).
"""

from __future__ import annotations

from typing import Any, Callable


class Registry:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, Callable[..., Any]] = {}

    def register(self, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def deco(obj: Callable[..., Any]) -> Callable[..., Any]:
            key = name.lower()
            if key in self._items:
                raise KeyError(f"{self.kind} '{name}' is already registered")
            self._items[key] = obj
            return obj

        return deco

    def get(self, name: str) -> Callable[..., Any]:
        key = name.lower()
        if key not in self._items:
            raise KeyError(f"Unknown {self.kind} '{name}'. Available: {sorted(self._items)}")
        return self._items[key]

    def build(self, name: str, **kwargs: Any) -> Any:
        return self.get(name)(**kwargs)

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: str) -> bool:
        return name.lower() in self._items
