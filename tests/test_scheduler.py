"""Behavioural tests for persistence and GPU queue scheduling."""
from datetime import datetime, timedelta, timezone

import pytest

from cluster_dashboard.database import Database
from cluster_dashboard.scheduler import GPUScheduler
from cluster_dashboard.telemetry import collect_cluster_snapshot

UTC = timezone.utc
NOW = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)


@pytest.fixture()
def database(tmp_path):
    db = Database(tmp_path / "scheduler.db")
    db.initialise(seed_demo=False)
    return db


@pytest.fixture()
def nodes():
    snapshot, _, _ = collect_cluster_snapshot(NOW, use_host_metrics=False, use_nvml=False)
    return snapshot


def payload(**overrides):
    values = {
        "student_name": "Test Student",
        "register_number": "TEST001",
        "project_title": "Scheduler behaviour test",
        "framework": "PyTorch",
        "gpu_model": "Any",
        "gpu_count": 1,
        "min_vram_gb": 16,
        "estimated_minutes": 10,
        "priority": 2,
    }
    values.update(overrides)
    return values


def test_priority_order_prefers_high_priority(database, nodes):
    low_id = database.add_job(
        payload(register_number="LOW001", priority=3, gpu_model="NVIDIA A100 80GB", gpu_count=4),
        now=NOW - timedelta(minutes=5),
    )
    high_id = database.add_job(
        payload(register_number="HIGH01", priority=1, gpu_model="NVIDIA A100 80GB", gpu_count=4),
        now=NOW,
    )
    scheduler = GPUScheduler(database)

    result = scheduler.tick(nodes, now=NOW)
    jobs = database.list_jobs().set_index("job_id")

    assert high_id in result["started"]
    assert low_id not in result["started"]
    assert jobs.loc[high_id, "status"] == "RUNNING"
    assert jobs.loc[low_id, "status"] == "QUEUED"


def test_waiting_time_ages_low_priority_past_new_normal(database, nodes):
    low_id = database.add_job(
        payload(register_number="AGED01", priority=3, gpu_model="NVIDIA A100 80GB", gpu_count=4),
        now=NOW - timedelta(hours=2),
    )
    normal_id = database.add_job(
        payload(register_number="NEW001", priority=2, gpu_model="NVIDIA A100 80GB", gpu_count=4),
        now=NOW,
    )
    result = GPUScheduler(database).tick(nodes, now=NOW)
    jobs = database.list_jobs().set_index("job_id")
    assert low_id in result["started"]
    assert normal_id not in result["started"]
    assert jobs.loc[low_id, "status"] == "RUNNING"


def test_job_completes_and_releases_capacity(database, nodes):
    first_id = database.add_job(payload(register_number="ONE001", estimated_minutes=10), now=NOW)
    second_id = database.add_job(payload(register_number="TWO001", estimated_minutes=10), now=NOW)
    scheduler = GPUScheduler(database)

    first_tick = scheduler.tick(nodes, now=NOW)
    assert set(first_tick["started"]) == {first_id, second_id}

    second_tick = scheduler.tick(nodes, simulated_minutes=11, now=NOW)
    assert set(second_tick["completed"]) == {first_id, second_id}
    jobs = database.list_jobs().set_index("job_id")
    assert (jobs.loc[[first_id, second_id], "status"] == "COMPLETED").all()
    assert (jobs.loc[[first_id, second_id], "progress"] == 100).all()


def test_incompatible_vram_remains_queued(database, nodes):
    job_id = database.add_job(payload(gpu_model="NVIDIA RTX 4090", min_vram_gb=80), now=NOW)
    result = GPUScheduler(database).tick(nodes, now=NOW)
    assert job_id not in result["started"]
    assert database.list_jobs().iloc[0]["status"] == "QUEUED"


def test_student_concurrency_limit(database, nodes):
    ids = [
        database.add_job(payload(register_number="SAME01", gpu_count=1), now=NOW + timedelta(seconds=index))
        for index in range(3)
    ]
    GPUScheduler(database).tick(nodes, now=NOW + timedelta(seconds=10))
    statuses = database.list_jobs().set_index("job_id")["status"]
    assert sum(statuses.loc[job_id] == "RUNNING" for job_id in ids) == 2
    assert sum(statuses.loc[job_id] == "QUEUED" for job_id in ids) == 1


def test_cancel_running_job_frees_resources(database, nodes):
    job_id = database.add_job(payload(gpu_model="NVIDIA A100 80GB", gpu_count=4), now=NOW)
    scheduler = GPUScheduler(database)
    scheduler.tick(nodes, now=NOW)
    assert database.list_jobs().iloc[0]["status"] == "RUNNING"

    previous = database.cancel_job(job_id, now=NOW + timedelta(minutes=1))
    scheduler.tick(nodes, now=NOW + timedelta(minutes=1))

    assert previous == "RUNNING"
    job = database.list_jobs().iloc[0]
    assert job["status"] == "CANCELLED"
    assert database.load_telemetry().empty


def test_best_fit_preserves_a100(database, nodes):
    job_id = database.add_job(payload(gpu_count=1, min_vram_gb=16), now=NOW)
    GPUScheduler(database).tick(nodes, now=NOW)
    job = database.list_jobs().set_index("job_id").loc[job_id]
    assert job["node_id"] != "christ-a100-01"
