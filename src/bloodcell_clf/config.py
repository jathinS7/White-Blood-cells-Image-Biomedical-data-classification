"""Configuration and path-resolution utilities that work across local, Docker, and cloud deployments."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

IGNORED_DIRS = {
    ".git",
    ".github",
    ".ipynb_checkpoints",
    ".pytest_cache",
    ".streamlit",
    ".venv",
    ".vscode",
    "__pycache__",
    "app_pages",
    "artifacts",
    "build",
    "dist",
    "samples",
    "src",
    "tests",
    "venv",
}

CLASS_METADATA: dict[str, dict[str, str]] = {
    "basophil": {
        "display_name": "Basophil",
        "lineage": "Granulocyte (leukocyte)",
        "summary": "Rare white blood cell with dense dark-purple cytoplasmic granules involved in allergic and inflammatory responses.",
    },
    "eosinophil": {
        "display_name": "Eosinophil",
        "lineage": "Granulocyte (leukocyte)",
        "summary": "Bi-lobed granulocyte with bright reddish-orange eosinophilic granules active in parasitic defense and allergy.",
    },
    "erythroblast": {
        "display_name": "Erythroblast",
        "lineage": "Nucleated erythroid precursor",
        "summary": "Immature nucleated red blood cell precursor normally confined to bone marrow during erythropoiesis.",
    },
    "ig": {
        "display_name": "Immature granulocyte (IG)",
        "lineage": "Myeloid precursor (promyelocyte / myelocyte / metamyelocyte)",
        "summary": "Developing granulocyte precursor released into peripheral blood during infection, inflammation, or marrow stress.",
    },
    "lymphocyte": {
        "display_name": "Lymphocyte",
        "lineage": "Agranulocyte (leukocyte)",
        "summary": "Round mononuclear leukocyte with a high nuclear-to-cytoplasmic ratio mediating adaptive immunity (T, B, NK cells).",
    },
    "monocyte": {
        "display_name": "Monocyte",
        "lineage": "Agranulocyte (leukocyte)",
        "summary": "Largest circulating leukocyte with a kidney- or horseshoe-shaped nucleus that differentiates into macrophages.",
    },
    "neutrophil": {
        "display_name": "Neutrophil",
        "lineage": "Granulocyte (leukocyte)",
        "summary": "Most abundant leukocyte featuring a multi-lobed (2–5 lobes) nucleus, acting as a first responder to bacterial infection.",
    },
    "platelet": {
        "display_name": "Platelet (thrombocyte)",
        "lineage": "Megakaryocyte fragment",
        "summary": "Small anucleate cytoplasmic fragment essential for hemostasis and blood clot formation.",
    },
}


def find_project_root(start: Optional[Path] = None) -> Path:
    """Walk up from `start` (or this file) to locate the project root containing `pyproject.toml`."""
    current = (start or Path(__file__).resolve()).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


class Settings(BaseSettings):
    """Runtime settings configurable via environment variables (`BLOODCELL_*`) or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="BLOODCELL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = Field(default_factory=find_project_root)
    data_dir: Optional[Path] = None
    artifacts_dir: Optional[Path] = None
    samples_dir: Optional[Path] = None

    model_path: Optional[Path] = None
    tflite_path: Optional[Path] = None
    class_names_path: Optional[Path] = None
    metrics_path: Optional[Path] = None

    img_size: int = 224
    batch_size: int = 32
    seed: int = 42
    prefer_tflite: bool = False

    api_url: Optional[str] = None
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    max_upload_mb: int = 10
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    def resolve_data_dir(self) -> Path:
        """Return the dataset directory, checking `data_dir`, `project_root`, and `project_root/data`."""
        if self.data_dir is not None:
            return Path(self.data_dir).expanduser().resolve()
        nested = self.project_root / "data" / "bloodcells_dataset"
        if nested.is_dir():
            return nested.resolve()
        return self.project_root.resolve()

    def resolve_artifacts_dir(self) -> Path:
        base = self.artifacts_dir if self.artifacts_dir is not None else self.project_root / "artifacts"
        return Path(base).expanduser().resolve()

    def resolve_samples_dir(self) -> Path:
        base = self.samples_dir if self.samples_dir is not None else self.project_root / "samples"
        return Path(base).expanduser().resolve()

    def resolve_model_path(self) -> Path:
        if self.model_path is not None:
            return Path(self.model_path).expanduser().resolve()
        return self.resolve_artifacts_dir() / "bloodcell_classifier.keras"

    def resolve_tflite_path(self) -> Path:
        if self.tflite_path is not None:
            return Path(self.tflite_path).expanduser().resolve()
        return self.resolve_artifacts_dir() / "bloodcell_classifier.tflite"

    def resolve_class_names_path(self) -> Path:
        if self.class_names_path is not None:
            return Path(self.class_names_path).expanduser().resolve()
        return self.resolve_artifacts_dir() / "class_names.json"

    def resolve_metrics_path(self) -> Path:
        if self.metrics_path is not None:
            return Path(self.metrics_path).expanduser().resolve()
        return self.resolve_artifacts_dir() / "metrics.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
