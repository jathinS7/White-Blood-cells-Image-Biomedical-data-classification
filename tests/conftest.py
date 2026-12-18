"""Shared pytest fixtures for unit, API, and Streamlit tests."""

from __future__ import annotations

from io import BytesIO
import json
import os
from pathlib import Path

from PIL import Image
import pytest

# Ensure Keras writes cache inside workspace/temp even under restricted environments.
os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parents[1] / ".cache" / "keras"))


@pytest.fixture()
def sample_image_bytes() -> bytes:
    """Create a valid RGB JPEG image in memory."""
    img = Image.new("RGB", (64, 64), color=(180, 90, 140))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture()
def rgba_png_bytes() -> bytes:
    """Create an RGBA PNG image in memory to verify channel normalization."""
    img = Image.new("RGBA", (48, 48), color=(90, 120, 200, 255))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="session")
def trained_test_artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Build tiny deterministic Keras + TFLite artifacts for fast offline testing."""
    import tensorflow as tf
    from tensorflow import keras

    from bloodcell_clf.model import export_tflite

    root = tmp_path_factory.mktemp("bloodcell_artifacts")
    artifacts_dir = root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = root / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    class_names = ["basophil", "eosinophil", "neutrophil"]
    img_size = 32

    inputs = keras.Input(shape=(img_size, img_size, 3), dtype="float32", name="image")
    x = keras.layers.Rescaling(1.0 / 255.0)(inputs)
    x = keras.layers.Conv2D(8, 3, activation="relu")(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(len(class_names), activation="softmax")(x)
    model = keras.Model(inputs=inputs, outputs=outputs)

    keras_path = artifacts_dir / "bloodcell_classifier.keras"
    model.save(keras_path)

    tflite_path = artifacts_dir / "bloodcell_classifier.tflite"
    export_tflite(model, tflite_path, quantize_float16=True)

    class_names_path = artifacts_dir / "class_names.json"
    class_names_path.write_text(
        json.dumps({"class_names": class_names, "img_size": img_size, "backbone": "tiny_cnn"}),
        encoding="utf-8",
    )

    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "trained_at_utc": "2026-01-01T00:00:00+00:00",
                "backbone": "tiny_cnn",
                "img_size": img_size,
                "test_accuracy": 0.95,
                "macro_f1": 0.94,
                "weighted_f1": 0.95,
                "keras_model_mb": 0.1,
                "tflite_model_mb": 0.05,
                "split": {"class_names": class_names, "train_count": 24, "val_count": 6, "test_count": 6, "total_count": 36},
                "classification_report": {
                    name: {"precision": 0.95, "recall": 0.95, "f1-score": 0.95, "support": 2}
                    for name in class_names
                },
                "confusion_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                "history": {"accuracy": [0.7, 0.95], "val_accuracy": [0.65, 0.93]},
            }
        ),
        encoding="utf-8",
    )

    for idx, cls in enumerate(class_names):
        img = Image.new("RGB", (64, 64), color=(40 * (idx + 1), 80, 140))
        img.save(samples_dir / f"{cls}.jpg", format="JPEG")

    return {
        "root": root,
        "artifacts_dir": artifacts_dir,
        "samples_dir": samples_dir,
        "class_names": class_names,
        "img_size": img_size,
        "keras_path": keras_path,
        "tflite_path": tflite_path,
        "class_names_path": class_names_path,
        "metrics_path": metrics_path,
        "tf_version": tf.__version__,
    }
