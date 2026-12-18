"""Main Streamlit entrypoint for the blood cell classifier application."""

import os

import streamlit as st

st.set_page_config(
    page_title="Blood cell classifier",
    page_icon=":material/biotech:",
    layout="wide",
)

st.session_state.setdefault("api_url", os.getenv("BLOODCELL_API_URL", "").strip())
st.session_state.setdefault("top_k", 4)

with st.sidebar:
    st.markdown("### Inference runtime")
    default_mode = "FastAPI endpoint" if st.session_state["api_url"] else "Local model"
    runtime_mode = st.segmented_control(
        "Backend mode",
        options=["Local model", "FastAPI endpoint"],
        default=default_mode,
        key="runtime_mode",
    )
    if runtime_mode == "FastAPI endpoint":
        api_url = st.text_input(
            "API base URL",
            value=st.session_state["api_url"] or "http://localhost:8000",
            key="api_url_input",
            placeholder="http://localhost:8000",
        )
        st.session_state["api_url"] = api_url.strip().rstrip("/")
    else:
        st.session_state["api_url"] = ""

    st.session_state["top_k"] = st.slider(
        "Top predictions shown",
        min_value=1,
        max_value=8,
        value=int(st.session_state["top_k"]),
        key="top_k_slider",
    )
    st.caption("Peripheral blood smear analysis across 8 cell lineages.")

page = st.navigation(
    [
        st.Page("app_pages/classifier.py", title="Classifier", icon=":material/biotech:"),
        st.Page("app_pages/model_insights.py", title="Model & dataset", icon=":material/analytics:"),
    ]
)
page.run()
