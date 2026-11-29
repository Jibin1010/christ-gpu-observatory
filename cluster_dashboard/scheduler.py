"""Resource-aware, fair GPU queue scheduling over SQLite transactions."""
from __future__ import annotations

from datetime import datetime, timezone
import re

import pandas as pd

from .database import Database

UTC = timezone.utc
MAX_RUNNING_PER_STUDENT = 2
FRAMEWORKS = ("PyTorch", "TensorFlow", "Keras", "JAX", "Hugging Face", "MONAI", "Other")
PRIORITY_LABELS = {1: "High · research deadline", 2: "Normal · coursework", 3: "Low · exploration"}


def validate_job(payload: dict) -> list[str]:
    errors = []
    if not 2 <= len(payload.get("student_name", "").strip()) <= 60:
        errors.append("Student name must contain 2–60 characters.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{3,20}", payload.get("register_number", "").strip()):
        errors.append("Register number must be 3–20 letters, digits, underscores, or hyphens.")
    if not 4 <= len(payload.get("project_title", "").strip()) <= 100:
        errors.append("Project title must contain 4–100 characters.")
    if payload.get("framework") not in FRAMEWORKS:
        errors.append("Select a supported framework.")
    if not 1 <= int(payload.get("gpu_count", 0)) <= 4:
        errors.append("GPU count must be between 1 and 4.")
    if not 1 <= float(payload.get("min_vram_gb", 0)) <= 80:
        errors.append("VRAM requirement must be between 1 and 80 GB per GPU.")
    if not 1 <= float(payload.get("estimated_minutes", 0)) <= 240:
        errors.append("Estimated duration must be between 1 and 240 minutes.")
    if int(payload.get("priority", 0)) not in PRIORITY_LABELS:
        errors.append("Priority must be High, Normal, or Low.")
    return errors


def _time(value: str | None) -> datetime:
    if not value:
        return datetime.now(UTC)
    parsed = datetime.fromisoformat(value)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


class GPUScheduler:
    """Cooperative simulator: jobs occupy whole GPUs and never span nodes."""

    def __init__(self, database: Database):
        self.database = database

    def tick(self, nodes: pd.DataFrame, simulated_minutes: float = 0, now: datetime | None = None) -> dict:
        """Update running progress, finish due jobs, then dispatch eligible work."""
        now = now or datetime.now(UTC)
        completed: list[str] = []
        started: list[str] = []
        with self.database.transaction() as connection:
            running = connection.execute("SELECT * FROM jobs WHERE status = 'RUNNING'").fetchall()
            for job in running:
                last_update = _time(job["last_updated_at"] or job["started_at"])
                wall_minutes = max(0.0, (now - last_update).total_seconds() / 60)
                elapsed = float(job["elapsed_minutes"]) + wall_minutes + simulated_minutes
                progress = min(100.0, elapsed / float(job["estimated_minutes"]) * 100)
                if elapsed >= float(job["estimated_minutes"]):
                    connection.execute(
                        """UPDATE jobs SET status = 'COMPLETED', elapsed_minutes = estimated_minutes,
                           progress = 100, completed_at = ?, last_updated_at = ? WHERE job_id = ?""",
                        (now.isoformat(), now.isoformat(), job["job_id"]),
                    )
                    completed.append(job["job_id"])
                else:
                    connection.execute(
                        """UPDATE jobs SET elapsed_minutes = ?, progress = ?, last_updated_at = ?
                           WHERE job_id = ?""",
                        (elapsed, progress, now.isoformat(), job["job_id"]),
                    )
            started = self._dispatch(connection, nodes, now)
        return {"started": started, "completed": completed}

    def _dispatch(self, connection, nodes: pd.DataFrame, now: datetime) -> list[str]:
        if nodes.empty:
            return []
        online = nodes[nodes["status"] == "Online"].copy()
        if online.empty:
            return []

        running = connection.execute("SELECT * FROM jobs WHERE status = 'RUNNING'").fetchall()
        used_by_node: dict[str, int] = {}
        running_by_student: dict[str, int] = {}
        for job in running:
            used_by_node[job["node_id"]] = used_by_node.get(job["node_id"], 0) + int(job["gpu_count"])
            running_by_student[job["register_number"]] = running_by_student.get(job["register_number"], 0) + 1

        queued = connection.execute("SELECT * FROM jobs WHERE status = 'QUEUED'").fetchall()
        queued = sorted(queued, key=lambda job: self._queue_key(job, now))
        started = []
        for job in queued:
            register = job["register_number"]
            if running_by_student.get(register, 0) >= MAX_RUNNING_PER_STUDENT:
                continue
            candidates = []
            for _, node in online.iterrows():
                if job["gpu_model"] != "Any" and job["gpu_model"] != node["gpu_model"]:
                    continue
                if float(job["min_vram_gb"]) > float(node["vram_per_gpu_gb"]):
                    continue
                free_gpus = int(node["gpu_count"]) - used_by_node.get(node["node_id"], 0)
                if free_gpus < int(job["gpu_count"]):
                    continue
                # Best fit preserves high-VRAM nodes for resource-heavy requests.
                candidates.append((free_gpus, float(node["vram_per_gpu_gb"]), node["node_id"]))
            if not candidates:
                continue
            _, _, node_id = min(candidates)
            connection.execute(
                """UPDATE jobs SET status = 'RUNNING', node_id = ?, started_at = ?,
                   last_updated_at = ?, elapsed_minutes = 0, progress = 0 WHERE job_id = ?""",
                (node_id, now.isoformat(), now.isoformat(), job["job_id"]),
            )
            used_by_node[node_id] = used_by_node.get(node_id, 0) + int(job["gpu_count"])
            running_by_student[register] = running_by_student.get(register, 0) + 1
            started.append(job["job_id"])
        return started

    @staticmethod
    def _queue_key(job, now: datetime) -> tuple[float, str]:
        wait_minutes = max(0.0, (now - _time(job["submitted_at"])).total_seconds() / 60)
        # One priority level of aging per hour, capped at 1.5 levels.
        effective_priority = float(job["priority"]) - min(wait_minutes / 60, 1.5)
        return effective_priority, job["submitted_at"]

    @staticmethod
    def ranked_queue(jobs: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
        if jobs.empty:
            return jobs.copy()
        now = now or datetime.now(UTC)
        queued = jobs[jobs["status"] == "QUEUED"].copy()
        if queued.empty:
            return queued
        queued["wait_minutes"] = queued["submitted_at"].apply(
            lambda value: max(0, (now - _time(value)).total_seconds() / 60)
        )
        queued["effective_priority"] = queued.apply(
            lambda row: float(row["priority"]) - min(float(row["wait_minutes"]) / 60, 1.5), axis=1
        )
        queued = queued.sort_values(["effective_priority", "submitted_at"]).reset_index(drop=True)
        queued.insert(0, "queue_position", range(1, len(queued) + 1))
        return queued
