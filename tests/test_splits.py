"""Split rules (guard runs now; split checks run once M1 commits data/splits/monuseg_split.json)."""

import pytest

from nucseg.data import splits


def test_test_set_is_locked(monkeypatch):
    monkeypatch.delenv(splits.ALLOW_TEST_ENV, raising=False)
    with pytest.raises(splits.TestSetLockedError):
        splits.load_split("monuseg", "test")


def _split_or_skip():
    path = splits.split_path("monuseg")
    if not path.exists():
        pytest.skip(f"TODO(M1): {path} not created yet (scripts/make_splits.py)")
    from nucseg.utils.io import read_json

    return read_json(path)


def test_monuseg_split_sizes():
    s = _split_or_skip()
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == (24, 6, 14)


def test_monuseg_split_no_leakage():
    s = _split_or_skip()
    tr, va, te = set(s["train"]), set(s["val"]), set(s["test"])
    assert not (tr & va) and not (tr & te) and not (va & te)


def test_val_covers_several_organs():
    s = _split_or_skip()
    organs = {s["organs"][i] for i in s["val"]} if "organs" in s else set()
    assert len(organs) >= 4, "val should cover as many organs as possible (plan Mục 3B)"
