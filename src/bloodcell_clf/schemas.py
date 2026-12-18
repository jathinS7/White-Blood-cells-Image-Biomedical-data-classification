"""Pydantic schemas for FastAPI endpoints and inference results."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ClassProbability(BaseModel):
    class_name: str
    display_name: str
    probability: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    filename: Optional[str] = None
    predicted_class: str
    display_name: str
    lineage: str
    summary: str
    confidence: float = Field(ge=0.0, le=1.0)
    inference_ms: float = Field(ge=0.0)
    backend: str
    top_k: list[ClassProbability]
    probabilities: dict[str, float]


class BatchPredictionResponse(BaseModel):
    count: int
    total_inference_ms: float = Field(ge=0.0)
    predictions: list[PredictionResponse]


class ClassInfo(BaseModel):
    name: str
    display_name: str
    lineage: str
    summary: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    backend: str
    img_size: int
    num_classes: int
    classes: list[str]
    version: str
