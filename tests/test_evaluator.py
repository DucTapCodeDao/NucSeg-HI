"""Full-image prediction through the evaluator's tiling entry point."""

import numpy as np
import pytest

from nucseg.engine import evaluator
from nucseg.engine.evaluator import predict_full_image
from nucseg.utils.config import load_config
from nucseg.utils.io import read_label

torch = pytest.importorskip("torch")


def test_full_image_prediction_has_no_tile_seams(repo_root):
    cfg = load_config(repo_root / "configs" / "base.yaml")
    axis = torch.linspace(-1, 1, 1000)
    x = axis.expand(1000, -1)
    y = x.T
    image = torch.stack((x, y, x + y))

    def predict_logits(tiles):
        assert tiles.shape[-2:] == (cfg.inference.tile_size, cfg.inference.tile_size)
        return tiles

    actual = predict_full_image(predict_logits, image, cfg)
    torch.testing.assert_close(actual, image.softmax(dim=0), atol=1e-6, rtol=0)


def test_full_image_prediction_aligns_flip_augmentation(repo_root):
    cfg = load_config(
        repo_root / "configs" / "base.yaml",
        [
            "inference.tile_size=32",
            "inference.overlap=8",
            "inference.blend=uniform",
            "inference.tta=true",
        ],
    )
    image = torch.arange(32 * 32, dtype=torch.float32).reshape(1, 32, 32) / (32 * 32)

    def predict_logits(tiles):
        return torch.cat((tiles.roll((1, 2), dims=(-2, -1)), tiles), dim=1)

    views = ((), (-1,), (-2,), (-2, -1))
    expected = torch.stack(
        [predict_logits(image.unsqueeze(0).flip(dims)).softmax(dim=1).flip(dims) for dims in views]
    ).mean(dim=0)[0]

    torch.testing.assert_close(predict_full_image(predict_logits, image, cfg), expected)


@pytest.fixture
def eval_config(repo_root, tmp_path):
    cfg = load_config(repo_root / "configs" / "base.yaml")
    cfg.paths.data_root = tmp_path
    cfg.inference.tile_size = 8
    cfg.inference.overlap = 2
    cfg.postprocess.min_size = 1
    return cfg


def _sample(image_id, labels, target):
    logits = torch.nn.functional.one_hot(labels, num_classes=3).permute(2, 0, 1).float()
    return {
        "id": image_id,
        "image": logits * 5,
        "mask": target,
        "ignore": torch.zeros_like(target, dtype=torch.bool),
    }


def test_evaluate_macro_scores_metadata_and_exports(eval_config, tmp_path):
    meta = tmp_path / "processed" / "monuseg" / "meta.csv"
    meta.parent.mkdir(parents=True)
    meta.write_text("id,organ\n002,liver\n001,kidney\n", encoding="utf-8")
    labels = torch.tensor([[2, 1, 1]])
    first = _sample("001", labels, torch.tensor([[1, 0, 0]]))
    first["ignore"][0, 2] = True
    second = _sample("002", torch.zeros(10, 11, dtype=torch.long), torch.zeros(10, 11))
    output = tmp_path / "predictions"
    model = torch.nn.Dropout(p=1)
    result = evaluator.evaluate(model, [first, second], eval_config, save_dir=output)

    assert model.training
    assert result["per_image"] == [
        {"id": "001", "organ": "kidney", "dice": 2 / 3, "iou": 0.5},
        {"id": "002", "organ": "liver", "dice": 1.0, "iou": 1.0},
    ]
    assert result["dice"] == pytest.approx(5 / 6)
    assert result["iou"] == 0.75
    np.testing.assert_array_equal(read_label(output / "001_sem3.png"), labels.numpy())
    np.testing.assert_allclose(
        np.load(output / "002_probs.npy"), second["image"].softmax(0).numpy(), atol=1e-6
    )


def test_evaluate_instances_excludes_ignored_bridge(eval_config, tmp_path, monkeypatch):
    labels = torch.tensor([[1, 1, 2]])
    sample = _sample("a", labels, labels)
    sample["ignore"][0, 1] = True
    sample["inst"] = torch.tensor([[1, 1, 2]])

    def check_aji(pred, truth):
        np.testing.assert_array_equal(pred, [[1, 0, 2]])
        np.testing.assert_array_equal(pred, truth)
        return 1.0

    monkeypatch.setattr(evaluator, "aggregated_jaccard_index", check_aji)
    monkeypatch.setattr(
        evaluator, "panoptic_quality", lambda pred, truth: dict(pq=1.0, dq=1.0, sq=1.0, tp=2)
    )
    result = evaluator.evaluate(torch.nn.Identity(), [sample], eval_config, tmp_path, instance=True)
    for metric in ("aji", "pq", "dq", "sq"):
        assert result[metric] == result["per_image"][0][metric] == 1.0
    np.testing.assert_array_equal(read_label(tmp_path / "a_inst.png"), [[1, 0, 2]])


def test_evaluate_restores_training_on_error(eval_config):
    model = torch.nn.Identity()
    with pytest.raises(ValueError, match="empty dataset"):
        evaluator.evaluate(model, [], eval_config)
    eval_config.postprocess.method = "invalid"
    labels = torch.tensor([[1]])
    with pytest.raises(ValueError, match="invalid"):
        evaluator.evaluate(model, [_sample("a", labels, labels)], eval_config, instance=True)
    assert model.training
