"""Portable inference engine supporting both Keras `.keras` and TFLite `.tflite` models."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import threading
import time
from typing import Optional

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from bloodcell_clf.config import CLASS_METADATA, Settings, get_settings
from bloodcell_clf.schemas import BatchPredictionResponse, ClassProbability, PredictionResponse


def _load_tflite_interpreter(tflite_path: Path):
    """Load a TFLite interpreter from TensorFlow or lightweight `tflite_runtime` / `ai_edge_litert`."""
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter  # type: ignore
        except ImportError:
            import tensorflow as tf

            Interpreter = tf.lite.Interpreter

    interpreter = Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    return interpreter


def _load_keras_model(model_path: Path):
    import tensorflow as tf

    return tf.keras.models.load_model(model_path, compile=False)


def _format_class_metadata(class_name: str) -> tuple[str, str, str]:
    meta = CLASS_METADATA.get(class_name.lower())
    if meta:
        return meta["display_name"], meta["lineage"], meta["summary"]
    readable = class_name.replace("_", " ").title()
    return readable, "Blood cell", f"Predicted class: {readable}."


class BloodCellPredictor:
    """Thread-safe, portable blood cell image predictor."""

    def __init__(
        self,
        class_names: list[str],
        img_size: int = 224,
        keras_model=None,
        tflite_interpreter=None,
    ) -> None:
        if not class_names:
            raise ValueError("class_names must be non-empty")
        if keras_model is None and tflite_interpreter is None:
            raise ValueError("Provide either keras_model or tflite_interpreter")

        self.class_names = list(class_names)
        self.img_size = int(img_size)
        self._keras_model = keras_model
        self._tflite = tflite_interpreter
        self._lock = threading.Lock()

        if self._tflite is not None:
            self._tflite_input_idx = self._tflite.get_input_details()[0]["index"]
            self._tflite_output_idx = self._tflite.get_output_details()[0]["index"]
            self.backend = "tflite"
        else:
            self.backend = "keras"

    @classmethod
    def from_settings(cls, settings: Optional[Settings] = None) -> "BloodCellPredictor":
        cfg = settings or get_settings()
        class_names_path = cfg.resolve_class_names_path()
        if not class_names_path.is_file():
            raise FileNotFoundError(
                f"Class names file not found at {class_names_path}. Train the model first with `bloodcell-train`."
            )

        payload = json.loads(class_names_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            class_names = payload["class_names"]
            img_size = int(payload.get("img_size", cfg.img_size))
        else:
            class_names = list(payload)
            img_size = cfg.img_size

        model_path = cfg.resolve_model_path()
        tflite_path = cfg.resolve_tflite_path()

        if cfg.prefer_tflite and tflite_path.is_file():
            return cls(
                class_names=class_names,
                img_size=img_size,
                tflite_interpreter=_load_tflite_interpreter(tflite_path),
            )
        if model_path.is_file():
            return cls(
                class_names=class_names,
                img_size=img_size,
                keras_model=_load_keras_model(model_path),
            )
        if tflite_path.is_file():
            return cls(
                class_names=class_names,
                img_size=img_size,
                tflite_interpreter=_load_tflite_interpreter(tflite_path),
            )

        raise FileNotFoundError(
            f"No trained model found at {model_path} or {tflite_path}. Run `bloodcell-train` first."
        )

    def preprocess_pil(self, image: Image.Image) -> np.ndarray:
        """Normalize orientation, convert to RGB, and resize to `(img_size, img_size, 3)` float32."""
        image = ImageOps.exif_transpose(image)
        if image.mode != "RGB":
            image = image.convert("RGB")
        if image.size != (self.img_size, self.img_size):
            image = image.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        arr = np.asarray(image, dtype=np.float32)
        return arr

    def decode_bytes(self, image_bytes: bytes) -> Image.Image:
        """Decode raw image bytes safely, raising ValueError on invalid content."""
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                img.load()
                return img.copy()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError("Invalid or unsupported image file.") from exc

    def predict_batch_arrays(self, batch: np.ndarray) -> np.ndarray:
        """Run forward pass on a `(N, H, W, 3)` float32 array in `[0, 255]`."""
        if batch.ndim != 4 or batch.shape[1:] != (self.img_size, self.img_size, 3):
            raise ValueError(
                f"Expected batch shape (N, {self.img_size}, {self.img_size}, 3), got {batch.shape}"
            )

        if self._keras_model is not None:
            probs = self._keras_model.predict(batch, verbose=0)
            return np.asarray(probs, dtype=np.float32)

        outputs = []
        with self._lock:
            for item in batch:
                sample = np.expand_dims(item, axis=0)
                self._tflite.set_tensor(self._tflite_input_idx, sample)
                self._tflite.invoke()
                out = self._tflite.get_tensor(self._tflite_output_idx)[0]
                outputs.append(np.asarray(out, dtype=np.float32))
        return np.stack(outputs, axis=0)

    def _build_response(
        self,
        probs: np.ndarray,
        inference_ms: float,
        filename: Optional[str] = None,
        top_k: int = 3,
    ) -> PredictionResponse:
        probs = np.asarray(probs, dtype=np.float64)
        total = float(np.sum(probs))
        if total > 0:
            probs = probs / total

        top_idx = int(np.argmax(probs))
        predicted_class = self.class_names[top_idx]
        display_name, lineage, summary = _format_class_metadata(predicted_class)
        confidence = float(probs[top_idx])

        k = max(1, min(int(top_k), len(self.class_names)))
        sorted_indices = np.argsort(probs)[::-1]
        top_k_list = []
        for idx in sorted_indices[:k]:
            cls_name = self.class_names[int(idx)]
            cls_display, _, _ = _format_class_metadata(cls_name)
            top_k_list.append(
                ClassProbability(
                    class_name=cls_name,
                    display_name=cls_display,
                    probability=round(float(probs[int(idx)]), 6),
                )
            )

        prob_map = {
            self.class_names[int(idx)]: round(float(probs[int(idx)]), 6)
            for idx in sorted_indices
        }

        return PredictionResponse(
            filename=filename,
            predicted_class=predicted_class,
            display_name=display_name,
            lineage=lineage,
            summary=summary,
            confidence=round(confidence, 6),
            inference_ms=round(inference_ms, 2),
            backend=self.backend,
            top_k=top_k_list,
            probabilities=prob_map,
        )

    def predict_image(
        self,
        image: Image.Image,
        filename: Optional[str] = None,
        top_k: int = 3,
    ) -> PredictionResponse:
        start = time.perf_counter()
        arr = self.preprocess_pil(image)
        batch = np.expand_dims(arr, axis=0)
        probs = self.predict_batch_arrays(batch)[0]
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return self._build_response(probs=probs, inference_ms=elapsed_ms, filename=filename, top_k=top_k)

    def predict_bytes(
        self,
        image_bytes: bytes,
        filename: Optional[str] = None,
        top_k: int = 3,
    ) -> PredictionResponse:
        img = self.decode_bytes(image_bytes)
        return self.predict_image(img, filename=filename, top_k=top_k)

    def predict_batch_bytes(
        self,
        items: list[tuple[Optional[str], bytes]],
        top_k: int = 3,
    ) -> BatchPredictionResponse:
        if not items:
            return BatchPredictionResponse(count=0, total_inference_ms=0.0, predictions=[])

        start = time.perf_counter()
        arrays = []
        filenames: list[Optional[str]] = []
        for fname, raw in items:
            img = self.decode_bytes(raw)
            arrays.append(self.preprocess_pil(img))
            filenames.append(fname)

        batch = np.stack(arrays, axis=0)
        probs_batch = self.predict_batch_arrays(batch)
        total_ms = (time.perf_counter() - start) * 1000.0
        per_item_ms = total_ms / len(items)

        predictions = [
            self._build_response(
                probs=probs_batch[i],
                inference_ms=per_item_ms,
                filename=filenames[i],
                top_k=top_k,
            )
            for i in range(len(items))
        ]
        return BatchPredictionResponse(
            count=len(predictions),
            total_inference_ms=round(total_ms, 2),
            predictions=predictions,
        )


def main_cli() -> None:
    parser = argparse.ArgumentParser(description="Run blood cell classification on a local image.")
    parser.add_argument("image_path", type=Path, help="Path to the blood cell image file.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions to show.")
    parser.add_argument("--tflite", action="store_true", help="Prefer TFLite model if available.")
    args = parser.parse_args()

    settings = get_settings()
    if args.tflite:
        settings = settings.model_copy(update={"prefer_tflite": True})

    predictor = BloodCellPredictor.from_settings(settings)
    result = predictor.predict_bytes(args.image_path.read_bytes(), filename=args.image_path.name, top_k=args.top_k)
    print(json.dumps(result.model_dump(), indent=2))
