"""Headless Streamlit UI smoke test covering all pages and job submission."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from cluster_dashboard.database import Database


def find(elements, label):
    return next(element for element in elements if element.label == label)


def test_all_pages_load_and_a_job_can_be_submitted(monkeypatch, tmp_path):
    database_path = tmp_path / "app.db"
    monkeypatch.setenv("CHRIST_GPU_DB", str(database_path))
    app = AppTest.from_file(Path(__file__).resolve().parent.parent / "app.py", default_timeout=40)
    app.run()

    for page in ("Campus Overview", "Live Telemetry", "AI Job Scheduler", "Workload Analytics"):
        find(app.radio, "Workspace").set_value(page).run()
        assert not app.exception, f"{page} raised: {[exc.value for exc in app.exception]}"

    find(app.radio, "Workspace").set_value("AI Job Scheduler").run()
    find(app.text_input, "Project title").set_value("Automated UI verification job")
    find(app.selectbox, "Requested GPU model").set_value("NVIDIA A100 80GB")
    find(app.number_input, "Min VRAM per GPU (GB)").set_value(40.0)
    find(app.number_input, "GPU count").set_value(4)
    find(app.number_input, "Estimated runtime (min)").set_value(5.0)
    find(app.selectbox, "Priority").set_value("High · research deadline")
    find(app.button, "Submit to GPU queue →").click().run()

    assert not app.exception
    assert any("was added to the GPU queue" in message.value for message in app.success)
    jobs = Database(database_path).list_jobs()
    submitted = jobs[jobs["project_title"] == "Automated UI verification job"]
    assert len(submitted) == 1
    assert submitted.iloc[0]["status"] == "QUEUED"
    assert submitted.iloc[0]["priority"] == 1

    find(app.button, "Advance lab time +5 min").click().run()
    assert not app.exception

    find(app.button, "Refresh telemetry").click().run()
    assert not app.exception
