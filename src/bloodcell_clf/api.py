"""FastAPI REST service for single and batched peripheral blood cell classification."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from bloodcell_clf import __version__
from bloodcell_clf.config import CLASS_METADATA, Settings, get_settings
from bloodcell_clf.inference import BloodCellPredictor
from bloodcell_clf.schemas import (
    BatchPredictionResponse,
    ClassInfo,
    HealthResponse,
    PredictionResponse,
)


def _get_predictor(request: Request) -> BloodCellPredictor:
    predictor: Optional[BloodCellPredictor] = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Ensure trained artifacts exist or run `bloodcell-train`.",
        )
    return predictor


def create_app(
    settings: Optional[Settings] = None,
    predictor: Optional[BloodCellPredictor] = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if predictor is not None:
            app.state.predictor = predictor
        else:
            try:
                app.state.predictor = BloodCellPredictor.from_settings(cfg)
            except FileNotFoundError:
                app.state.predictor = None
        yield

    app = FastAPI(
        title="Blood Cell Classification API",
        description="High-throughput peripheral blood cell classifier powered by TensorFlow/Keras and TFLite.",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.predictor = predictor

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    max_bytes = cfg.max_upload_mb * 1024 * 1024

    @app.get("/", tags=["system"])
    def root() -> dict[str, str]:
        return {
            "service": "Blood Cell Classification API",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        loaded: Optional[BloodCellPredictor] = getattr(request.app.state, "predictor", None)
        if loaded is None:
            return HealthResponse(
                status="degraded",
                model_loaded=False,
                backend="none",
                img_size=cfg.img_size,
                num_classes=0,
                classes=[],
                version=__version__,
            )
        return HealthResponse(
            status="ok",
            model_loaded=True,
            backend=loaded.backend,
            img_size=loaded.img_size,
            num_classes=len(loaded.class_names),
            classes=loaded.class_names,
            version=__version__,
        )

    @app.get("/classes", response_model=list[ClassInfo], tags=["metadata"])
    def list_classes(request: Request) -> list[ClassInfo]:
        loaded: Optional[BloodCellPredictor] = getattr(request.app.state, "predictor", None)
        names = loaded.class_names if loaded is not None else sorted(CLASS_METADATA.keys())
        items: list[ClassInfo] = []
        for name in names:
            meta = CLASS_METADATA.get(name.lower(), {})
            items.append(
                ClassInfo(
                    name=name,
                    display_name=meta.get("display_name", name.replace("_", " ").title()),
                    lineage=meta.get("lineage", "Blood cell"),
                    summary=meta.get("summary", ""),
                )
            )
        return items

    @app.get("/metrics", tags=["metadata"])
    def get_metrics() -> dict[str, object]:
        metrics_path = cfg.resolve_metrics_path()
        if not metrics_path.is_file():
            raise HTTPException(status_code=404, detail="Evaluation metrics file not found.")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    @app.post("/predict", response_model=PredictionResponse, tags=["inference"])
    async def predict(
        request: Request,
        file: UploadFile = File(...),
        top_k: int = Query(default=3, ge=1, le=20),
    ) -> PredictionResponse:
        active_predictor = _get_predictor(request)
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum size of {cfg.max_upload_mb} MB.",
            )
        try:
            return active_predictor.predict_bytes(raw, filename=file.filename, top_k=top_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
    async def predict_batch(
        request: Request,
        files: list[UploadFile] = File(...),
        top_k: int = Query(default=3, ge=1, le=20),
    ) -> BatchPredictionResponse:
        active_predictor = _get_predictor(request)
        if not files:
            raise HTTPException(status_code=400, detail="At least one file is required.")
        if len(files) > 64:
            raise HTTPException(status_code=400, detail="Maximum 64 files per batch request.")

        items: list[tuple[Optional[str], bytes]] = []
        for upload in files:
            raw = await upload.read()
            if not raw:
                raise HTTPException(status_code=400, detail=f"Uploaded file '{upload.filename}' is empty.")
            if len(raw) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"File '{upload.filename}' exceeds maximum size of {cfg.max_upload_mb} MB.",
                )
            items.append((upload.filename, raw))

        try:
            return active_predictor.predict_batch_bytes(items, top_k=top_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()


def run_server() -> None:
    cfg = get_settings()
    uvicorn.run(
        "bloodcell_clf.api:app",
        host=cfg.api_host,
        port=cfg.api_port,
        reload=False,
    )
