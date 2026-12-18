"""Efficient and portable tf.data pipeline for blood cell image classification."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Optional

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf

from bloodcell_clf.config import IGNORED_DIRS, IMAGE_EXTENSIONS


@dataclass(frozen=True)
class DatasetSplit:
    class_names: list[str]
    train_paths: list[str]
    train_labels: list[int]
    val_paths: list[str]
    val_labels: list[int]
    test_paths: list[str]
    test_labels: list[int]

    def summary(self) -> dict[str, object]:
        return {
            "num_classes": len(self.class_names),
            "class_names": self.class_names,
            "train_count": len(self.train_paths),
            "val_count": len(self.val_paths),
            "test_count": len(self.test_paths),
            "total_count": len(self.train_paths) + len(self.val_paths) + len(self.test_paths),
            "train_distribution": {
                self.class_names[idx]: count for idx, count in sorted(Counter(self.train_labels).items())
            },
        }


def discover_class_counts(data_dir: Path) -> dict[str, int]:
    """Scan `data_dir` and return image counts per valid class folder without reading image bytes."""
    root = Path(data_dir)
    if not root.is_dir():
        return {}

    counts: dict[str, int] = {}
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir():
            continue
        if entry.name.startswith(".") or entry.name in IGNORED_DIRS:
            continue
        image_count = sum(
            1
            for item in entry.iterdir()
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
        )
        if image_count > 0:
            counts[entry.name] = image_count
    return counts


def discover_dataset(
    data_dir: Path,
    max_per_class: Optional[int] = None,
    seed: int = 42,
) -> tuple[list[str], list[str], list[int]]:
    """Discover class names, image file paths, and integer labels under `data_dir`."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    rng = random.Random(seed)
    class_dirs = [
        entry
        for entry in sorted(root.iterdir(), key=lambda p: p.name.lower())
        if entry.is_dir() and not entry.name.startswith(".") and entry.name not in IGNORED_DIRS
    ]

    class_names: list[str] = []
    filepaths: list[str] = []
    labels: list[int] = []

    for class_dir in class_dirs:
        files = sorted(
            str(p)
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            continue
        if max_per_class is not None and len(files) > max_per_class:
            files = sorted(rng.sample(files, max_per_class))
        class_idx = len(class_names)
        class_names.append(class_dir.name)
        filepaths.extend(files)
        labels.extend([class_idx] * len(files))

    if len(class_names) < 2:
        raise ValueError(
            f"Expected at least 2 class subdirectories with images in {root}, found {len(class_names)}."
        )
    return class_names, filepaths, labels


def split_dataset(
    data_dir: Path,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    max_per_class: Optional[int] = None,
    seed: int = 42,
) -> DatasetSplit:
    """Create a deterministic stratified train/validation/test split from `data_dir`."""
    if not (0.0 < val_ratio < 0.5 and 0.0 < test_ratio < 0.5 and val_ratio + test_ratio < 0.8):
        raise ValueError("val_ratio and test_ratio must be in (0, 0.5) and sum to < 0.8")

    class_names, filepaths, labels = discover_dataset(
        data_dir=data_dir,
        max_per_class=max_per_class,
        seed=seed,
    )

    holdout_ratio = val_ratio + test_ratio
    train_paths, holdout_paths, train_labels, holdout_labels = train_test_split(
        filepaths,
        labels,
        test_size=holdout_ratio,
        stratify=labels,
        random_state=seed,
    )

    relative_test_ratio = test_ratio / holdout_ratio
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        holdout_paths,
        holdout_labels,
        test_size=relative_test_ratio,
        stratify=holdout_labels,
        random_state=seed,
    )

    return DatasetSplit(
        class_names=class_names,
        train_paths=train_paths,
        train_labels=train_labels,
        val_paths=val_paths,
        val_labels=val_labels,
        test_paths=test_paths,
        test_labels=test_labels,
    )


def compute_balanced_class_weights(labels: list[int]) -> dict[int, float]:
    """Compute balanced class weights to counter class frequency skew."""
    unique_classes = np.unique(labels)
    weights = compute_class_weight(class_weight="balanced", classes=unique_classes, y=np.array(labels))
    return {int(cls): float(w) for cls, w in zip(unique_classes, weights)}


def _load_and_preprocess(path: tf.Tensor, label: tf.Tensor, img_size: int) -> tuple[tf.Tensor, tf.Tensor]:
    raw = tf.io.read_file(path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [img_size, img_size], antialias=True)
    image = tf.cast(image, tf.float32)
    return image, label


def _augment_batch(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Fast vectorized batch augmentation compatible with CPU and GPU."""
    images = tf.image.random_flip_left_right(images)
    images = tf.image.random_flip_up_down(images)
    k = tf.random.uniform([], minval=0, maxval=4, dtype=tf.int32)
    images = tf.image.rot90(images, k=k)
    images = tf.image.random_brightness(images, max_delta=12.0)
    images = tf.image.random_contrast(images, lower=0.9, upper=1.1)
    images = tf.clip_by_value(images, 0.0, 255.0)
    return images, labels


def build_tf_dataset(
    filepaths: list[str],
    labels: list[int],
    img_size: int = 224,
    batch_size: int = 32,
    shuffle: bool = False,
    augment: bool = False,
    cache_in_memory: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Build a high-throughput tf.data.Dataset yielding `(float32 [0..255] image, int32 label)` batches."""
    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(filepaths), 4096), seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(
        lambda p, y: _load_and_preprocess(p, y, img_size),
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=not shuffle,
    )
    if cache_in_memory:
        ds = ds.cache()

    ds = ds.batch(batch_size, drop_remainder=False)
    if augment:
        ds = ds.map(_augment_batch, num_parallel_calls=tf.data.AUTOTUNE)

    return ds.prefetch(tf.data.AUTOTUNE)
