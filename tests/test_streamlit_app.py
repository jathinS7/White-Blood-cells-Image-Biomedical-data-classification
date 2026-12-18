"""Headless Streamlit UI tests using st.testing.v1.AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from bloodcell_clf.config import get_settings


def test_streamlit_navigation_and_sample_prediction(
    monkeypatch,
    trained_test_artifacts: dict[str, object],
) -> None:
    monkeypatch.setenv("BLOODCELL_ARTIFACTS_DIR", str(trained_test_artifacts["artifacts_dir"]))
    monkeypatch.setenv("BLOODCELL_SAMPLES_DIR", str(trained_test_artifacts["samples_dir"]))
    get_settings.cache_clear()

    repo_root = Path(__file__).resolve().parents[1]
    at = AppTest.from_file(str(repo_root / "streamlit_app.py"), default_timeout=20).run()
    assert not at.exception

    # Switch to sample gallery mode and run inference on a bundled test sample
    at.segmented_control(key="classifier_input_mode").set_value("Sample gallery").run(timeout=20)
    assert not at.exception
    assert len(at.metric) >= 3

    # Switch to Model & dataset page
    at.switch_page("app_pages/model_insights.py").run(timeout=20)
    assert not at.exception
    assert len(at.metric) >= 4

    get_settings.cache_clear()
