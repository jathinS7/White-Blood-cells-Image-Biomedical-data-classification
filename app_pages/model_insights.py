"""Model evaluation metrics, confusion matrix, and dataset distribution page."""

from __future__ import annotations

import json
from typing import Any, Optional

import altair as alt
import httpx
import pandas as pd
import streamlit as st

from bloodcell_clf.config import CLASS_METADATA, get_settings
from bloodcell_clf.data import discover_class_counts


@st.cache_data(ttl="10m", max_entries=10)
def load_metrics_data(api_url: str) -> Optional[dict[str, Any]]:
    if api_url:
        try:
            resp = httpx.get(f"{api_url}/metrics", timeout=10.0)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass
    metrics_path = get_settings().resolve_metrics_path()
    if metrics_path.is_file():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    return None


@st.cache_data(ttl="15m", max_entries=4)
def load_dataset_counts() -> dict[str, int]:
    return discover_class_counts(get_settings().resolve_data_dir())


st.title("Model & dataset insights", icon=":material/analytics:")
st.caption("Evaluation metrics on the held-out test split and class distribution overview.")

api_url: str = st.session_state.get("api_url", "")
metrics = load_metrics_data(api_url)
dataset_counts = load_dataset_counts()

if metrics is None:
    st.warning(
        "No evaluation metrics found yet. Run `bloodcell-train` to train the model and generate `artifacts/metrics.json`.",
        icon=":material/warning:",
    )
else:
    with st.container(horizontal=True):
        st.metric("Test accuracy", f"{metrics['test_accuracy'] * 100:.2f}%", border=True)
        st.metric("Macro F1", f"{metrics['macro_f1'] * 100:.2f}%", border=True)
        st.metric("Backbone", str(metrics["backbone"]), border=True)
        tflite_mb = metrics.get("tflite_model_mb")
        size_label = f"{tflite_mb:.2f} MB" if tflite_mb is not None else f"{metrics.get('keras_model_mb', 0):.2f} MB"
        st.metric("Deploy model size", size_label, border=True)

    col_left, col_right = st.columns(2)

    history = metrics.get("history", {})
    if "accuracy" in history and "val_accuracy" in history:
        epochs = list(range(1, len(history["accuracy"]) + 1))
        hist_df = pd.DataFrame(
            {
                "Epoch": epochs + epochs,
                "Accuracy": [float(v) * 100 for v in history["accuracy"]]
                + [float(v) * 100 for v in history["val_accuracy"]],
                "Split": ["Train"] * len(epochs) + ["Validation"] * len(epochs),
            }
        )
        acc_chart = (
            alt.Chart(hist_df)
            .mark_line(point=True)
            .encode(
                x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("Accuracy:Q", title="Accuracy (%)"),
                color="Split:N",
                tooltip=["Epoch:Q", "Split:N", alt.Tooltip("Accuracy:Q", format=".2f")],
            )
            .properties(height=280)
        )
        with col_left.container(border=True):
            st.subheader("Training curve", icon=":material/show_chart:")
            st.altair_chart(acc_chart, width="stretch")

    class_names = metrics.get("split", {}).get("class_names", [])
    cm = metrics.get("confusion_matrix", [])
    if class_names and cm:
        cm_rows = []
        for i, actual in enumerate(class_names):
            for j, predicted in enumerate(class_names):
                cm_rows.append({"Actual": actual, "Predicted": predicted, "Count": int(cm[i][j])})
        cm_df = pd.DataFrame(cm_rows)
        cm_chart = (
            alt.Chart(cm_df)
            .mark_rect()
            .encode(
                x=alt.X("Predicted:N", title="Predicted class"),
                y=alt.Y("Actual:N", title="Actual class"),
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues")),
                tooltip=["Actual:N", "Predicted:N", "Count:Q"],
            )
            .properties(height=280)
        )
        with col_right.container(border=True):
            st.subheader("Test confusion matrix", icon=":material/grid_on:")
            st.altair_chart(cm_chart, width="stretch")

    report = metrics.get("classification_report", {})
    per_class_rows = []
    for name in class_names:
        if name in report:
            row = report[name]
            per_class_rows.append(
                {
                    "Class": CLASS_METADATA.get(name, {}).get("display_name", name),
                    "Precision": round(float(row["precision"]) * 100, 2),
                    "Recall": round(float(row["recall"]) * 100, 2),
                    "F1 score (%)": round(float(row["f1-score"]) * 100, 2),
                    "Test support": int(row["support"]),
                }
            )
    if per_class_rows:
        with st.container(border=True):
            st.subheader("Per-class test metrics", icon=":material/table_chart:")
            st.dataframe(pd.DataFrame(per_class_rows), hide_index=True, width="stretch")

if dataset_counts:
    counts_df = pd.DataFrame(
        [{"Class": k, "Images": v} for k, v in dataset_counts.items()]
    )
    dist_chart = (
        alt.Chart(counts_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Class:N", sort="-y", title=None),
            y=alt.Y("Images:Q", title="Image count"),
            tooltip=["Class:N", "Images:Q"],
        )
        .properties(height=260)
    )
    with st.container(border=True):
        st.subheader("Local dataset class distribution", icon=":material/dataset:")
        st.altair_chart(dist_chart, width="stretch")
