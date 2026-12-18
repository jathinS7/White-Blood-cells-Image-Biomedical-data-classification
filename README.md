# Peripheral Blood Cell Classifier

Portable, end-to-end TensorFlow/Keras & TFLite classification system for peripheral blood smear images across 8 cell classes (`basophil`, `eosinophil`, `erythroblast`, `ig`, `lymphocyte`, `monocyte`, `neutrophil`, `platelet`), with a FastAPI inference service, Streamlit web dashboard, and Docker Compose deployment.

## Architecture

- `Blood cells biomedical image classification.ipynb`: Exploratory Colab/Jupyter notebook (CNN + MobileNetV2 baseline).
- `src/bloodcell_clf/config.py`: Path-agnostic settings (`BLOODCELL_*` env vars / `.env`) that work from any working directory or container.
- `src/bloodcell_clf/data.py`: Parallel `tf.data` pipeline with deterministic stratified train/val/test splits and balanced class weights.
- `src/bloodcell_clf/model.py`: Transfer learning (`MobileNetV3Large`, `MobileNetV2`, or `EfficientNetB0`) with built-in `[0, 255]` preprocessing and float16 TFLite export.
- `src/bloodcell_clf/inference.py`: Thread-safe `BloodCellPredictor` supporting both `.keras` and quantized `.tflite` runtimes, single & batch inference, and CLI usage.
- `src/bloodcell_clf/api.py`: FastAPI REST API (`/health`, `/classes`, `/metrics`, `/predict`, `/predict/batch`).
- `streamlit_app.py` + `app_pages/`: Multi-page Streamlit UI supporting both local in-process inference and remote FastAPI endpoint mode.

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

## Training & Evaluation

Train on the full dataset and export `.keras`, `.tflite`, `class_names.json`, and `metrics.json` to `artifacts/`:

```bash
bloodcell-train --backbone mobilenet_v3_large --epochs 6 --fine-tune-epochs 4
```

Quick smoke-test run on a smaller subset per class:

```bash
bloodcell-train --max-per-class 150 --epochs 3 --fine-tune-epochs 2
```

## Running Locally

### 1. CLI prediction
```bash
bloodcell-predict samples/neutrophil.jpg --tflite
```

### 2. FastAPI REST server
```bash
bloodcell-api
# or: uvicorn bloodcell_clf.api:app --host 0.0.0.0 --port 8000
```
Open interactive Swagger docs at `http://localhost:8000/docs`.

### 3. Streamlit UI
```bash
streamlit run streamlit_app.py
```
Open `http://localhost:8501`. Use the sidebar to switch between **Local model** (standalone) and **FastAPI endpoint** mode.

## Docker Deployment

Build and run both the FastAPI inference service (TFLite-backed) and Streamlit UI:

```bash
docker compose up --build -d
```

- FastAPI API: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`

To deploy only the API container (e.g., Cloud Run, Render, Fly.io):

```bash
docker build -f Dockerfile.api -t bloodcell-api .
docker run -p 8000:8000 -e BLOODCELL_PREFER_TFLITE=true bloodcell-api
```

To deploy only the standalone Streamlit container (e.g., Hugging Face Spaces, Streamlit Cloud):

```bash
docker build -f Dockerfile.ui -t bloodcell-ui .
docker run -p 8501:8501 bloodcell-ui
```

## CI/CD & Cloud Blueprints

- `render.yaml`: Render deployment blueprint for `bloodcell-api` + `bloodcell-ui`.
- `deploy/github-actions-ci.yml`: GitHub Actions CI/CD workflow template (move to `.github/workflows/ci.yml` after granting GitHub `workflow` scope via `gh auth refresh -s workflow`).

## Running Tests

```bash
pytest -v
```

## Author

Chillagattu Jathin · [LinkedIn](https://www.linkedin.com/in/jathins7)
