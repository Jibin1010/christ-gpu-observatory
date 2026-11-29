"""Persistence, reset, and input-validation tests."""
from datetime import datetime, timezone

from cluster_dashboard.database import Database
from cluster_dashboard.scheduler import validate_job

UTC = timezone.utc
NOW = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)
PAYLOAD = {
    "student_name": "Persistence Test",
    "register_number": "PERSIST1",
    "project_title": "Persistent GPU workload",
    "framework": "PyTorch",
    "gpu_model": "Any",
    "gpu_count": 1,
    "min_vram_gb": 16,
    "estimated_minutes": 20,
    "priority": 2,
}


def test_jobs_persist_across_database_instances(tmp_path):
    path = tmp_path / "persistent.db"
    first = Database(path)
    first.initialise(seed_demo=False)
    job_id = first.add_job(PAYLOAD, now=NOW)

    second = Database(path)
    jobs = second.list_jobs()
    assert list(jobs["job_id"]) == [job_id]
    assert jobs.iloc[0]["project_title"] == PAYLOAD["project_title"]


def test_demo_reset_restores_jobs_and_history(tmp_path):
    database = Database(tmp_path / "reset.db")
    database.initialise(seed_demo=True)
    assert not database.load_telemetry().empty
    original_count = len(database.list_jobs())

    database.reset_demo()
    assert len(database.list_jobs()) == original_count
    assert not database.load_telemetry().empty


def test_validation_rejects_invalid_payloads():
    errors = validate_job({**PAYLOAD, "student_name": "", "register_number": "!", "gpu_count": 9})
    assert any("Student name" in error for error in errors)
    assert any("Register number" in error for error in errors)
    assert any("GPU count" in error for error in errors)
    assert validate_job(PAYLOAD) == []
