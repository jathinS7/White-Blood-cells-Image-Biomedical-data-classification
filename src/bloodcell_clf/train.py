"""CLI training, evaluation, and portable artifact export script."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Optional

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras

from bloodcell_clf.config import Settings, get_settings
from bloodcell_clf.data import (
    build_tf_dataset,
    compute_balanced_class_weights,
    split_dataset,
)
from bloodcell_clf.model import BackboneName, build_classifier, configure_fine_tuning, export_tflite


def _save_sample_images(
    class_names: list[str],
    test_paths: list[str],
    test_labels: list[int],
    samples_dir: Path,
) -> None:
    """Copy one representative test image per class into `samples/` for portable demo use."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    seen: set[int] = set()
    for path_str, label in zip(test_paths, test_labels):
        if label in seen:
            continue
        seen.add(label)
        src = Path(path_str)
        cls_name = class_names[label]
        dst = samples_dir / f"{cls_name}{src.suffix.lower()}"
        if not dst.exists():
            shutil.copy2(src, dst)
        if len(seen) == len(class_names):
            break


def train_and_evaluate(
    data_dir: Path,
    artifacts_dir: Path,
    samples_dir: Path,
    backbone: BackboneName = "mobilenet_v3_large",
    img_size: int = 224,
    batch_size: int = 32,
    epochs: int = 8,
    fine_tune_epochs: int = 5,
    fine_tune_layers: int = 30,
    learning_rate: float = 1e-3,
    fine_tune_lr: float = 1e-4,
    max_per_class: Optional[int] = None,
    cache_in_memory: bool = False,
    export_tflite_model: bool = True,
    seed: int = 42,
) -> dict[str, object]:
    """Train, fine-tune, evaluate, and export Keras + TFLite artifacts."""
    tf.keras.utils.set_random_seed(seed)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    split = split_dataset(
        data_dir=data_dir,
        val_ratio=0.1,
        test_ratio=0.1,
        max_per_class=max_per_class,
        seed=seed,
    )
    print("Dataset split summary:", json.dumps(split.summary(), indent=2))

    class_weights = compute_balanced_class_weights(split.train_labels)

    train_ds = build_tf_dataset(
        split.train_paths,
        split.train_labels,
        img_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        augment=True,
        cache_in_memory=cache_in_memory,
        seed=seed,
    )
    val_ds = build_tf_dataset(
        split.val_paths,
        split.val_labels,
        img_size=img_size,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        cache_in_memory=cache_in_memory,
        seed=seed,
    )
    test_ds = build_tf_dataset(
        split.test_paths,
        split.test_labels,
        img_size=img_size,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        cache_in_memory=False,
        seed=seed,
    )

    model, base_model = build_classifier(
        num_classes=len(split.class_names),
        img_size=img_size,
        backbone=backbone,
    )

    model_path = artifacts_dir / "bloodcell_classifier.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=3,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        ),
    ]

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(f"Phase 1/2: Training classification head ({epochs} epochs, backbone={backbone})...")
    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    combined_history: dict[str, list[float]] = {
        k: [float(v) for v in vals] for k, vals in history_head.history.items()
    }

    if fine_tune_epochs > 0:
        print(f"Phase 2/2: Fine-tuning last {fine_tune_layers} layers ({fine_tune_epochs} epochs)...")
        configure_fine_tuning(base_model, unfreeze_last_n=fine_tune_layers)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=fine_tune_lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        history_ft = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )
        for k, vals in history_ft.history.items():
            combined_history.setdefault(k, []).extend(float(v) for v in vals)

    if model_path.is_file():
        model = keras.models.load_model(model_path, compile=False)

    print("Evaluating best checkpoint on held-out test set...")
    y_true = np.array(split.test_labels, dtype=np.int64)
    y_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    test_acc = float(accuracy_score(y_true, y_pred))
    report = classification_report(
        y_true,
        y_pred,
        target_names=split.class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred).tolist()

    class_names_path = artifacts_dir / "class_names.json"
    class_names_path.write_text(
        json.dumps(
            {
                "class_names": split.class_names,
                "img_size": img_size,
                "backbone": backbone,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    tflite_size_mb: Optional[float] = None
    if export_tflite_model:
        tflite_path = artifacts_dir / "bloodcell_classifier.tflite"
        export_tflite(model, tflite_path, quantize_float16=True)
        tflite_size_mb = round(tflite_path.stat().st_size / (1024 * 1024), 2)

    keras_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)

    metrics_payload = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "backbone": backbone,
        "img_size": img_size,
        "test_accuracy": round(test_acc, 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "keras_model_mb": keras_size_mb,
        "tflite_model_mb": tflite_size_mb,
        "split": split.summary(),
        "classification_report": report,
        "confusion_matrix": cm,
        "history": combined_history,
    }
    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    _save_sample_images(split.class_names, split.test_paths, split.test_labels, samples_dir)

    print(f"Training complete! Test accuracy: {test_acc:.4f}, Macro F1: {metrics_payload['macro_f1']:.4f}")
    return metrics_payload


def main() -> None:
    settings: Settings = get_settings()
    parser = argparse.ArgumentParser(description="Train portable blood cell classifier.")
    parser.add_argument("--data-dir", type=Path, default=settings.resolve_data_dir())
    parser.add_argument("--artifacts-dir", type=Path, default=settings.resolve_artifacts_dir())
    parser.add_argument("--samples-dir", type=Path, default=settings.resolve_samples_dir())
    parser.add_argument(
        "--backbone",
        choices=["mobilenet_v3_large", "mobilenet_v2", "efficientnet_b0"],
        default="mobilenet_v3_large",
    )
    parser.add_argument("--img-size", type=int, default=settings.img_size)
    parser.add_argument("--batch-size", type=int, default=settings.batch_size)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--fine-tune-epochs", type=int, default=4)
    parser.add_argument("--fine-tune-layers", type=int, default=30)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--cache-in-memory", action="store_true")
    parser.add_argument("--no-tflite", action="store_true")
    parser.add_argument("--seed", type=int, default=settings.seed)
    args = parser.parse_args()

    train_and_evaluate(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        samples_dir=args.samples_dir,
        backbone=args.backbone,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        fine_tune_layers=args.fine_tune_layers,
        max_per_class=args.max_per_class,
        cache_in_memory=args.cache_in_memory,
        export_tflite_model=not args.no_tflite,
        seed=args.seed,
    )
