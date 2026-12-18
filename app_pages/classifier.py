"""Interactive single and batch blood cell image classification page."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import altair as alt
import httpx
import pandas as pd
from PIL import Image
import streamlit as st

from bloodcell_clf.config import IMAGE_EXTENSIONS, get_settings
from bloodcell_clf.inference import BloodCellPredictor


@st.cache_resource
def load_local_predictor(prefer_tflite: bool = False) -> BloodCellPredictor:
    settings = get_settings()
    if prefer_tflite:
        settings = settings.model_copy(update={"prefer_tflite": True})
    return BloodCellPredictor.from_settings(settings)


@st.cache_resource
def get_http_client() -> httpx.Client:
    return httpx.Client(timeout=30.0)


@st.cache_data(ttl="10m", max_entries=5)
def list_sample_images() -> list[dict[str, str]]:
    settings = get_settings()
    samples_dir = settings.resolve_samples_dir()
    items: list[dict[str, str]] = []
    if samples_dir.is_dir():
        for path in sorted(samples_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                items.append({"label": path.stem.replace("_", " ").title(), "path": str(path)})
        if items:
            return items

    data_dir = settings.resolve_data_dir()
    if data_dir.is_dir():
        for folder in sorted(data_dir.iterdir()):
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            for img in folder.iterdir():
                if img.is_file() and img.suffix.lower() in IMAGE_EXTENSIONS:
                    items.append({"label": folder.name.replace("_", " ").title(), "path": str(img)})
                    break
    return items


def run_remote_single(api_url: str, filename: str, raw: bytes, top_k: int) -> dict[str, Any]:
    client = get_http_client()
    response = client.post(
        f"{api_url}/predict",
        params={"top_k": top_k},
        files={"file": (filename, raw, "image/jpeg")},
    )
    response.raise_for_status()
    return response.json()


def run_remote_batch(api_url: str, items: list[tuple[str, bytes]], top_k: int) -> dict[str, Any]:
    client = get_http_client()
    files = [("files", (name, data, "image/jpeg")) for name, data in items]
    response = client.post(
        f"{api_url}/predict/batch",
        params={"top_k": top_k},
        files=files,
    )
    response.raise_for_status()
    return response.json()


def render_single_result(container: st.delta_generator.DeltaGenerator, result: dict[str, Any], image_bytes: bytes) -> None:
    col_img, col_meta = container.columns([1, 1.5], vertical_alignment="top")
    with col_img:
        with st.container(border=True):
            st.image(Image.open(BytesIO(image_bytes)), caption=result.get("filename") or "Input smear", width="stretch")

    with col_meta:
        with st.container(border=True):
            st.subheader(result["display_name"], icon=":material/check_circle:")
            st.caption(f"Lineage: {result['lineage']}")
            with st.container(horizontal=True):
                st.metric("Confidence", f"{result['confidence'] * 100:.1f}%", border=True)
                st.metric("Latency", f"{result['inference_ms']:.1f} ms", border=True)
                st.metric("Backend", result["backend"].upper(), border=True)
            st.write(result["summary"])

    prob_rows = [
        {"Class": name.replace("_", " ").title(), "Probability": float(prob) * 100.0}
        for name, prob in result["probabilities"].items()
    ]
    prob_df = pd.DataFrame(prob_rows)
    chart = (
        alt.Chart(prob_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Probability:Q", title="Probability (%)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Class:N", sort="-x", title=None),
            tooltip=["Class:N", alt.Tooltip("Probability:Q", format=".2f")],
        )
        .properties(height=240)
    )
    with container.container(border=True):
        st.subheader("Class probability breakdown", icon=":material/bar_chart:")
        st.altair_chart(chart, width="stretch")


st.title("Peripheral blood cell classifier", icon=":material/biotech:")
st.caption("Upload blood smear cell images or pick a bundled sample for automated morphological classification.")

api_url: str = st.session_state.get("api_url", "")
top_k: int = int(st.session_state.get("top_k", 4))

input_mode = st.segmented_control(
    "Input mode",
    options=["Single image", "Batch upload", "Sample gallery"],
    default="Single image",
    key="classifier_input_mode",
)

prefer_tflite = False
if not api_url:
    prefer_tflite = st.toggle("Use quantized TFLite runtime", value=False, key="prefer_tflite_toggle")

result_slot = st.container()

if input_mode == "Single image":
    uploaded = st.file_uploader(
        "Choose a blood cell image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="single_uploader",
    )
    if uploaded is not None:
        raw = uploaded.getvalue()
        with result_slot.skeleton(height=320):
            try:
                if api_url:
                    prediction = run_remote_single(api_url, uploaded.name, raw, top_k)
                else:
                    predictor = load_local_predictor(prefer_tflite=prefer_tflite)
                    prediction = predictor.predict_bytes(raw, filename=uploaded.name, top_k=top_k).model_dump()
                render_single_result(result_slot, prediction, raw)
            except FileNotFoundError as exc:
                result_slot.error(str(exc), icon=":material/error:")
            except Exception as exc:
                result_slot.error(f"Prediction failed: {exc}", icon=":material/error:")

elif input_mode == "Batch upload":
    uploaded_files = st.file_uploader(
        "Choose multiple blood cell images (up to 64)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
        key="batch_uploader",
    )
    if uploaded_files:
        items = [(f.name, f.getvalue()) for f in uploaded_files]
        with result_slot.skeleton(height=280):
            try:
                if api_url:
                    batch_res = run_remote_batch(api_url, items, top_k)
                else:
                    predictor = load_local_predictor(prefer_tflite=prefer_tflite)
                    batch_res = predictor.predict_batch_bytes(items, top_k=top_k).model_dump()

                rows = [
                    {
                        "Filename": pred.get("filename") or f"image_{i}",
                        "Prediction": pred["display_name"],
                        "Class": pred["predicted_class"],
                        "Confidence (%)": round(pred["confidence"] * 100.0, 2),
                        "Lineage": pred["lineage"],
                    }
                    for i, pred in enumerate(batch_res["predictions"])
                ]
                df = pd.DataFrame(rows)
                with result_slot.container(horizontal=True):
                    st.metric("Images processed", str(batch_res["count"]), border=True)
                    st.metric("Total latency", f"{batch_res['total_inference_ms']:.1f} ms", border=True)
                    avg_conf = df["Confidence (%)"].mean() if not df.empty else 0.0
                    st.metric("Mean confidence", f"{avg_conf:.1f}%", border=True)

                with result_slot.container(border=True):
                    st.subheader("Batch predictions", icon=":material/table_chart:")
                    st.dataframe(df, hide_index=True, width="stretch")
            except Exception as exc:
                result_slot.error(f"Batch prediction failed: {exc}", icon=":material/error:")

else:
    samples = list_sample_images()
    if not samples:
        result_slot.warning("No sample images found in `samples/` or dataset directory.", icon=":material/warning:")
    else:
        labels = [s["label"] for s in samples]
        chosen = st.selectbox("Select a sample blood cell", options=labels, key="sample_selector")
        chosen_path = Path(next(s["path"] for s in samples if s["label"] == chosen))
        raw = chosen_path.read_bytes()
        with result_slot.skeleton(height=320):
            try:
                if api_url:
                    prediction = run_remote_single(api_url, chosen_path.name, raw, top_k)
                else:
                    predictor = load_local_predictor(prefer_tflite=prefer_tflite)
                    prediction = predictor.predict_bytes(raw, filename=chosen_path.name, top_k=top_k).model_dump()
                render_single_result(result_slot, prediction, raw)
            except FileNotFoundError as exc:
                result_slot.error(str(exc), icon=":material/error:")
            except Exception as exc:
                result_slot.error(f"Prediction failed: {exc}", icon=":material/error:")
