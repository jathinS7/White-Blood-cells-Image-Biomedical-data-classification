"""Transfer-learning model builder and TFLite exporter for blood cell classification."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

BackboneName = Literal["mobilenet_v3_large", "mobilenet_v2", "efficientnet_b0"]


def build_classifier(
    num_classes: int,
    img_size: int = 224,
    backbone: BackboneName = "mobilenet_v3_large",
    dropout_rate: float = 0.3,
    weights: str | None = "imagenet",
) -> tuple[keras.Model, keras.Model]:
    """Build a Keras image classifier accepting `[0, 255]` float32 RGB tensors.

    Returns `(full_model, base_model)` so callers can freeze/unfreeze `base_model`.
    """
    inputs = keras.Input(shape=(img_size, img_size, 3), dtype="float32", name="image")

    if backbone == "mobilenet_v3_large":
        base_model = keras.applications.MobileNetV3Large(
            input_shape=(img_size, img_size, 3),
            include_top=False,
            weights=weights,
            include_preprocessing=True,
        )
        x = base_model(inputs, training=False)
    elif backbone == "mobilenet_v2":
        x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_rescale")(inputs)
        base_model = keras.applications.MobileNetV2(
            input_shape=(img_size, img_size, 3),
            include_top=False,
            weights=weights,
        )
        x = base_model(x, training=False)
    elif backbone == "efficientnet_b0":
        base_model = keras.applications.EfficientNetB0(
            input_shape=(img_size, img_size, 3),
            include_top=False,
            weights=weights,
        )
        x = base_model(inputs, training=False)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    base_model.trainable = False

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name=f"bloodcell_{backbone}")
    return model, base_model


def configure_fine_tuning(
    base_model: keras.Model,
    unfreeze_last_n: int = 30,
) -> None:
    """Unfreeze the top `unfreeze_last_n` layers of `base_model`, keeping BatchNorm frozen."""
    base_model.trainable = True
    cutoff = max(0, len(base_model.layers) - unfreeze_last_n)
    for idx, layer in enumerate(base_model.layers):
        if idx < cutoff or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True


def export_tflite(
    model: keras.Model,
    output_path: Path,
    quantize_float16: bool = True,
) -> Path:
    """Export a trained Keras model to TFLite for lightweight portable inference."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if quantize_float16:
        converter.target_spec.supported_types = [tf.float16]

    tflite_bytes = converter.convert()
    output_path.write_bytes(tflite_bytes)
    return output_path
