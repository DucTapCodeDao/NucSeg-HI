"""Split rules (guard runs now; split checks run once M1 commits data/splits/monuseg_split.json)."""

import csv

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
    # Full MoNuSeg 2018 training release has 37 images -> 30 train / 7 val + 14 test.
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == (30, 7, 14)


def test_monuseg_split_no_leakage():
    s = _split_or_skip()
    tr, va, te = set(s["train"]), set(s["val"]), set(s["test"])
    assert not (tr & va) and not (tr & te) and not (va & te)


def test_val_covers_several_organs():
    s = _split_or_skip()
    organs = {s["organs"][i] for i in s["val"]} if "organs" in s else set()
    assert len(organs) >= 4, "val should cover as many organs as possible (plan Mục 3B)"


def test_monuseg_split_val_and_train_organ_coverage():
    s = _split_or_skip()
    val_organs = {s["organs"][i] for i in s["val"]}
    train_organs = {s["organs"][i] for i in s["train"]}
    assert len(val_organs) == 7
    assert len(train_organs) == 10


def test_make_monuseg_split_deterministic_and_stratified(tmp_path, monkeypatch):
    meta_path = tmp_path / "meta.csv"
    rows = [
        {"id": "img_k1", "subset": "train", "organ": "kidney"},
        {"id": "img_k2", "subset": "train", "organ": "kidney"},
        {"id": "img_k3", "subset": "train", "organ": "kidney"},
        {"id": "img_b1", "subset": "train", "organ": "breast"},
        {"id": "img_b2", "subset": "train", "organ": "breast"},
        {"id": "img_l1", "subset": "train", "organ": "lung"},
        {"id": "img_l2", "subset": "train", "organ": "lung"},
        {"id": "img_brain", "subset": "train", "organ": "brain"},  # singleton stays in train
        {"id": "img_t1", "subset": "test", "organ": "bladder"},
        {"id": "img_t2", "subset": "test", "organ": "colon"},
    ]
    with open(meta_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "subset", "organ"])
        writer.writeheader()
        writer.writerows(rows)

    out1 = tmp_path / "split1"
    out2 = tmp_path / "split2"
    p1 = splits.make_monuseg_split(meta_path, n_val=3, seed=42, out_dir=out1)
    p2 = splits.make_monuseg_split(meta_path, n_val=3, seed=42, out_dir=out2)
    assert p1.read_text(encoding="utf-8") == p2.read_text(encoding="utf-8")

    monkeypatch.delenv(splits.ALLOW_TEST_ENV, raising=False)
    tr = splits.load_split("monuseg", "train", split_dir=out1)
    va = splits.load_split("monuseg", "val", split_dir=out1)
    assert len(tr) == 5 and len(va) == 3
    assert set(tr).isdisjoint(va)
    assert "img_brain" in tr
    assert {r["organ"] for r in rows if r["id"] in va} == {"kidney", "breast", "lung"}
    with pytest.raises(splits.TestSetLockedError):
        splits.load_split("monuseg", "test", split_dir=out1)
