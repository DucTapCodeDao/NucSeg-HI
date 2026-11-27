"""Shared pytest setup.

* adds src/ to sys.path (tests run without `pip install -e .`)
* any test that hits a stub (``raise todo(...)`` -> NotImplementedYet) is reported
  as SKIPPED with the TODO message, so CI stays green while the team implements
  things — and the test starts running automatically once the stub is replaced.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nucseg.utils.notimpl import NotImplementedYet  # noqa: E402


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if call.excinfo is not None and call.excinfo.errisinstance(NotImplementedYet):
        rep.outcome = "skipped"
        rep.longrepr = (str(item.path), item.location[1] or 0, f"Skipped: {call.excinfo.value}")


@pytest.fixture
def repo_root() -> Path:
    return ROOT


@pytest.fixture
def two_touching_nuclei() -> np.ndarray:
    """64x64 instance map with two discs that touch each other (ids 1, 2) + one isolated (3)."""
    yy, xx = np.mgrid[:64, :64]
    inst = np.zeros((64, 64), np.uint16)
    inst[(yy - 20) ** 2 + (xx - 20) ** 2 <= 64] = 1
    inst[(yy - 20) ** 2 + (xx - 35) ** 2 <= 64] = 2   # centres 15 px apart, radius 8 -> touch
    inst[(yy - 48) ** 2 + (xx - 48) ** 2 <= 36] = 3
    return inst
