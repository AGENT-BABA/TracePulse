"""Streamlit UI Integration Tests for TracePulse Dashboard.

Uses streamlit.testing.v1.AppTest to execute the application headless,
test user interactions (sliders, toggles), and verify KPI metrics
and incident cards without opening a browser.
"""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _get_toggle(at: AppTest, label: str):
    for toggle in at.toggle:
        if toggle.label == label:
            return toggle
    raise AssertionError(f"Toggle with label {label!r} not found. Available: {[t.label for t in at.toggle]}")


class TestStreamlitApp:
    """Verifies that app.py boots, renders KPIs, and handles widget updates without exceptions."""

    def test_dashboard_initial_run(self):
        """Verify the app launches with default sample logs and renders KPIs."""
        at = AppTest.from_file(APP_PATH).run(timeout=30)
        assert not at.exception, f"App threw unexpected exception: {at.exception}"

        assert len(at.metric) >= 4
        labels = [m.label for m in at.metric]
        assert "Total Logs Ingested" in labels
        assert "Anomalies Flagged" in labels
        assert "Grouped Incidents" in labels
        assert "ML Inference Time" in labels

        total_logs_val = at.metric[0].value
        assert total_logs_val and total_logs_val != "0"

    def test_tune_contamination_slider(self):
        """Verify adjusting the contamination slider triggers recalculation without errors."""
        at = AppTest.from_file(APP_PATH).run(timeout=30)
        assert not at.exception

        contamination_slider = at.slider[0]
        contamination_slider.set_value(0.05).run(timeout=30)
        assert not at.exception
        assert len(at.metric) >= 4

    def test_toggle_heuristic_and_llm_mode(self):
        """Verify toggling between Heuristic and Live LLM mode does not crash."""
        at = AppTest.from_file(APP_PATH).run(timeout=30)
        assert not at.exception

        llm_toggle = _get_toggle(at, "Enable Live LLM RCA")
        current_val = llm_toggle.value
        llm_toggle.set_value(not current_val).run(timeout=30)
        assert not at.exception
        _get_toggle(at, "Enable Live LLM RCA").set_value(current_val).run(timeout=30)
        assert not at.exception

    def test_toggle_pii_redaction(self):
        """Verify toggling local PII/secret redaction and IP redaction runs cleanly."""
        at = AppTest.from_file(APP_PATH).run(timeout=30)
        assert not at.exception

        pii_toggle = _get_toggle(at, "Redact PII / Secrets before LLM")
        assert pii_toggle.value is True
        pii_toggle.set_value(False).run(timeout=30)
        assert not at.exception
        _get_toggle(at, "Redact PII / Secrets before LLM").set_value(True).run(timeout=30)
        assert not at.exception
