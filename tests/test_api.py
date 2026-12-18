"""Integration tests for FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from bloodcell_clf.api import create_app
from bloodcell_clf.config import Settings
from bloodcell_clf.inference import BloodCellPredictor


def _make_client(artifacts_dir: Path, max_upload_mb: int = 10) -> TestClient:
    settings = Settings(artifacts_dir=artifacts_dir, max_upload_mb=max_upload_mb)
    predictor = BloodCellPredictor.from_settings(settings)
    app = create_app(settings=settings, predictor=predictor)
    return TestClient(app)


def test_health_classes_and_metrics(trained_test_artifacts: dict[str, object]) -> None:
    artifacts_dir = Path(trained_test_artifacts["artifacts_dir"])
    with _make_client(artifacts_dir) as client:
        root = client.get("/")
        assert root.status_code == 200

        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["num_classes"] == 3

        classes = client.get("/classes")
        assert classes.status_code == 200
        assert len(classes.json()) == 3

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert metrics.json()["test_accuracy"] == 0.95


def test_predict_single_and_batch(
    trained_test_artifacts: dict[str, object],
    sample_image_bytes: bytes,
    rgba_png_bytes: bytes,
) -> None:
    artifacts_dir = Path(trained_test_artifacts["artifacts_dir"])
    with _make_client(artifacts_dir) as client:
        resp = client.post(
            "/predict",
            params={"top_k": 2},
            files={"file": ("sample.jpg", sample_image_bytes, "image/jpeg")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["filename"] == "sample.jpg"
        assert len(data["top_k"]) == 2

        batch_resp = client.post(
            "/predict/batch",
            params={"top_k": 2},
            files=[
                ("files", ("a.jpg", sample_image_bytes, "image/jpeg")),
                ("files", ("b.png", rgba_png_bytes, "image/png")),
            ],
        )
        assert batch_resp.status_code == 200
        batch_data = batch_resp.json()
        assert batch_data["count"] == 2
        assert len(batch_data["predictions"]) == 2


def test_predict_validation_errors(trained_test_artifacts: dict[str, object]) -> None:
    artifacts_dir = Path(trained_test_artifacts["artifacts_dir"])
    with _make_client(artifacts_dir) as client:
        empty = client.post("/predict", files={"file": ("empty.jpg", b"", "image/jpeg")})
        assert empty.status_code == 400

        bad = client.post("/predict", files={"file": ("bad.jpg", b"invalid-bytes", "image/jpeg")})
        assert bad.status_code == 400

        too_big = client.post("/predict", files={"file": ("big.jpg", b"x" * (11 * 1024 * 1024), "image/jpeg")})
        assert too_big.status_code == 413


def test_degraded_health_when_model_missing(tmp_path: Path) -> None:
    settings = Settings(artifacts_dir=tmp_path / "missing_artifacts")
    app = create_app(settings=settings, predictor=None)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False
