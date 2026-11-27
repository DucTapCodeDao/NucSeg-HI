"""Config system + fairness rules (runs now)."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from nucseg.utils.config import apply_overrides, deep_merge, load_config  # noqa: E402

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
EXPERIMENTS = sorted((CONFIG_DIR / "experiments").rglob("*.yaml"))


def test_deep_merge_nested():
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}


def test_overrides_parse_types():
    cfg = apply_overrides({"train": {"lr": 1}}, ["train.lr=3e-4", "amp=false", "new.key=[1, 2]"])
    assert cfg["train"]["lr"] == pytest.approx(3e-4)
    assert cfg["amp"] is False and cfg["new"]["key"] == [1, 2]


def test_inheritance_and_placeholders(tmp_path):
    (tmp_path / "base.yaml").write_text("seed: 0\na: {b: 1}\n")
    (tmp_path / "child.yaml").write_text("_base_: [base.yaml]\na: {c: 2}\np: run${seed}\n")
    cfg = load_config(tmp_path / "child.yaml", ["seed=2"])
    assert cfg.a.b == 1 and cfg.a.c == 2 and cfg.p == "run2"
    assert cfg.experiment.name == "child"


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.stem)
def test_every_experiment_config_loads(path):
    cfg = load_config(path)
    for key in ("data", "model", "loss", "train", "inference", "experiment"):
        assert key in cfg, f"{path.name} missing section {key}"
    assert cfg.data.num_classes == cfg.model.num_classes == 3


@pytest.mark.parametrize("step", ["step1_loss", "step2_arch"])
def test_fair_comparison_same_training_setup(step):
    """Plan Mục 4.1: same split, crop, augmentation, optimizer, schedule, steps, selection."""
    cfgs = [load_config(p) for p in sorted((CONFIG_DIR / "experiments" / step).glob("*.yaml"))]
    assert len(cfgs) == 4
    ref = cfgs[0]
    for cfg in cfgs[1:]:
        assert cfg.train == ref.train, f"{cfg.experiment.name}: train section differs"
        assert cfg.data == ref.data
        assert cfg.augment == ref.augment
        assert cfg.inference == ref.inference


def test_step2_models_share_capacity_settings():
    cfgs = [load_config(p) for p in sorted((CONFIG_DIR / "experiments/step2_arch").glob("*.yaml"))]
    keys = {(c.model.base_channels, c.model.depth, c.model.norm) for c in cfgs}
    assert len(keys) == 1, f"models use different base_channels/depth/norm: {keys}"
