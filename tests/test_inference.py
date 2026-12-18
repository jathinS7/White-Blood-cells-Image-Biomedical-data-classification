"""Unit tests for dataset discovery, configuration portability, and Keras/TFLite inference."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest

from bloodcell_clf.config import Settings
from bloodcell_clf.data import compute_balanced_class_weights, discover_class_counts, split_dataset
from bloodcell_clf.inference import BloodCellPredictor


def test_dataset_discovery_and_stratified_split(tmp_path: Path) -> None:
    classes = ["basophil", "eosinophil", "neutrophil"]
    for idx, cls in enumerate(classes):
        cls_dir = tmp_path / cls
        cls_dir.mkdir()
        for j in range(10):
            Image.new("RGB", (24, 24), color=(idx * 50, j * 10, 100)).save(cls_dir / f"{cls}_{j}.jpg")

    # Ignored directory should not be counted as a class
    (tmp_path / "artifacts").mkdir()
    Image.new("RGB", (24, 24)).save(tmp_path / "artifacts" / "ignored.jpg")

    counts = discover_class_counts(tmp_path)
    assert counts == {"basophil": 10, "eosinophil": 10, "neutrophil": 10}

    split = split_dataset(tmp_path, val_ratio=0.2, test_ratio=0.2, seed=42)
    assert split.class_names == classes
    assert len(split.train_paths) == 18
    assert len(split.val_paths) == 6
    assert len(split.test_paths) == 6
    assert set(split.train_paths).isdisjoint(split.val_paths)
    assert set(split.train_paths).isdisjoint(split.test_paths)
    assert set(split.val_paths).isdisjoint(split.test_paths)

    weights = compute_balanced_class_weights(split.train_labels)
    assert set(weights.keys()) == {0, 1, 2}


def test_predictor_keras_and_tflite_backends(
    trained_test_artifacts: dict[str, object],
    sample_image_bytes: bytes,
    rgba_png_bytes: bytes,
) -> None:
    artifacts_dir = Path(trained_test_artifacts["artifacts_dir"])
    keras_settings = Settings(artifacts_dir=artifacts_dir, prefer_tflite=False)
    keras_predictor = BloodCellPredictor.from_settings(keras_settings)
    assert keras_predictor.backend == "keras"

    res_jpg = keras_predictor.predict_bytes(sample_image_bytes, filename="cell.jpg", top_k=2)
    assert res_jpg.predicted_class in trained_test_artifacts["class_names"]
    assert len(res_jpg.top_k) == 2
    assert pytest.approx(sum(res_jpg.probabilities.values()), abs=1e-4) == 1.0

    batch_res = keras_predictor.predict_batch_bytes(
        [("one.jpg", sample_image_bytes), ("two.png", rgba_png_bytes)],
        top_k=3,
    )
    assert batch_res.count == 2
    assert len(batch_res.predictions) == 2

    tflite_settings = Settings(artifacts_dir=artifacts_dir, prefer_tflite=True)
    tflite_predictor = BloodCellPredictor.from_settings(tflite_settings)
    assert tflite_predictor.backend == "tflite"

    res_tflite = tflite_predictor.predict_bytes(rgba_png_bytes, filename="cell.png", top_k=2)
    assert res_tflite.predicted_class in trained_test_artifacts["class_names"]
    assert pytest.approx(sum(res_tflite.probabilities.values()), abs=1e-3) == 1.0


def test_predictor_rejects_corrupt_bytes(trained_test_artifacts: dict[str, object]) -> None:
    settings = Settings(artifacts_dir=Path(trained_test_artifacts["artifacts_dir"]))
    predictor = BloodCellPredictor.from_settings(settings)
    with pytest.raises(ValueError, match="Invalid or unsupported image"):
        predictor.predict_bytes(b"not-an-image", filename="bad.jpg")
