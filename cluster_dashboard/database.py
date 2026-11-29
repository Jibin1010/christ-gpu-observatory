"""SQLite persistence for jobs and time-series telemetry."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
import uuid

import pandas as pd

UTC = timezone.utc
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "christ_gpu.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    student_name TEXT NOT NULL,
    register_number TEXT NOT NULL,
    project_title TEXT NOT NULL,
    framework TEXT NOT NULL,
    gpu_model TEXT NOT NULL,
    gpu_count INTEGER NOT NULL CHECK(gpu_count BETWEEN 1 AND 4),
    min_vram_gb REAL NOT NULL CHECK(min_vram_gb > 0),
    estimated_minutes REAL NOT NULL CHECK(estimated_minutes > 0),
    priority INTEGER NOT NULL CHECK(priority BETWEEN 1 AND 3),
    submitted_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('QUEUED', 'RUNNING', 'COMPLETED', 'CANCELLED')),
    node_id TEXT,
    started_at TEXT,
    completed_at TEXT,
    elapsed_minutes REAL NOT NULL DEFAULT 0,
    progress REAL NOT NULL DEFAULT 0 CHECK(progress BETWEEN 0 AND 100),
    last_updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_student ON jobs(register_number);

CREATE TABLE IF NOT EXISTS telemetry (
    timestamp TEXT NOT NULL,
    node_id TEXT NOT NULL,
    gpu_util REAL NOT NULL,
    vram_used_gb REAL NOT NULL,
    vram_total_gb REAL NOT NULL,
    gpu_temp_c REAL NOT NULL,
    power_w REAL NOT NULL,
    cpu_util REAL NOT NULL,
    ram_util REAL NOT NULL,
    ups_status TEXT NOT NULL,
    PRIMARY KEY(timestamp, node_id)
);
CREATE INDEX IF NOT EXISTS idx_telemetry_time ON telemetry(timestamp);
"""


class Database:
    """Small repository using one short-lived SQLite connection per operation."""

    def __init__(self, path: str | Path | None = None):
        configured = os.getenv("CHRIST_GPU_DB")
        self.path = Path(path or configured or DEFAULT_DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    @contextmanager
    def transaction(self):
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialise(self, seed_demo: bool = True) -> None:
        with self.transaction() as connection:
            connection.executescript(SCHEMA)
            job_count = connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            if seed_demo and job_count == 0:
                self._seed_jobs(connection, datetime.now(UTC))
        if seed_demo:
            with self.transaction() as connection:
                sample_count = connection.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0]
                if sample_count == 0:
                    self._seed_telemetry(connection, datetime.now(UTC))

    def list_jobs(self) -> pd.DataFrame:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM jobs ORDER BY submitted_at DESC").fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def add_job(self, payload: dict, now: datetime | None = None) -> str:
        now = now or datetime.now(UTC)
        job_id = f"CHR-{now:%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO jobs (
                    job_id, student_name, register_number, project_title, framework,
                    gpu_model, gpu_count, min_vram_gb, estimated_minutes, priority,
                    submitted_at, status, last_updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', ?)
                """,
                (
                    job_id,
                    payload["student_name"].strip(),
                    payload["register_number"].strip().upper(),
                    payload["project_title"].strip(),
                    payload["framework"],
                    payload["gpu_model"],
                    int(payload["gpu_count"]),
                    float(payload["min_vram_gb"]),
                    float(payload["estimated_minutes"]),
                    int(payload["priority"]),
                    now.isoformat(),
                    now.isoformat(),
                ),
            )
        return job_id

    def cancel_job(self, job_id: str, now: datetime | None = None) -> str | None:
        now = now or datetime.now(UTC)
        with self.transaction() as connection:
            row = connection.execute("SELECT status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None or row["status"] not in {"QUEUED", "RUNNING"}:
                return None
            previous = row["status"]
            connection.execute(
                """UPDATE jobs SET status = 'CANCELLED', completed_at = ?,
                   last_updated_at = ? WHERE job_id = ?""",
                (now.isoformat(), now.isoformat(), job_id),
            )
            return previous

    def record_telemetry(self, snapshot: pd.DataFrame, minimum_interval_s: int = 15) -> bool:
        if snapshot.empty:
            return False
        latest_new = pd.to_datetime(snapshot["timestamp"], utc=True).max()
        with self.transaction() as connection:
            latest_saved = connection.execute("SELECT MAX(timestamp) FROM telemetry").fetchone()[0]
            if latest_saved:
                difference = (latest_new - pd.Timestamp(latest_saved)).total_seconds()
                if 0 <= difference < minimum_interval_s:
                    return False
            columns = [
                "timestamp", "node_id", "gpu_util", "vram_used_gb", "vram_total_gb",
                "gpu_temp_c", "power_w", "cpu_util", "ram_util", "ups_status",
            ]
            records = [tuple(row[column] for column in columns) for _, row in snapshot.iterrows()]
            connection.executemany(
                f"INSERT OR REPLACE INTO telemetry ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
                records,
            )
            connection.execute(
                """DELETE FROM telemetry WHERE rowid NOT IN
                   (SELECT rowid FROM telemetry ORDER BY timestamp DESC LIMIT 12000)"""
            )
        return True

    def load_telemetry(self, hours: int = 6) -> pd.DataFrame:
        cutoff = (datetime.now(UTC) - timedelta(hours=hours)).isoformat()
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM telemetry WHERE timestamp >= ? ORDER BY timestamp", (cutoff,)
            ).fetchall()
        frame = pd.DataFrame([dict(row) for row in rows])
        if not frame.empty:
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        return frame

    def reset_demo(self) -> None:
        now = datetime.now(UTC)
        with self.transaction() as connection:
            connection.execute("DELETE FROM jobs")
            connection.execute("DELETE FROM telemetry")
            self._seed_jobs(connection, now)
            self._seed_telemetry(connection, now)

    @staticmethod
    def _seed_jobs(connection: sqlite3.Connection, now: datetime) -> None:
        """Insert clearly identified fictional jobs for a repeatable demonstration."""
        jobs = [
            ("CHR-DEMO-001", "Ananya S", "DEMO001", "Campus Vision Transformer", "PyTorch", "NVIDIA A100 80GB", 4, 48, 90, 1, -70, "RUNNING", "christ-a100-01", 36),
            ("CHR-DEMO-002", "Rahul Nair", "DEMO002", "Multilingual LLM Fine-tuning", "TensorFlow", "NVIDIA RTX 4090", 3, 20, 45, 2, -55, "RUNNING", "christ-rtx-01", 18),
            ("CHR-DEMO-003", "Meera Joseph", "DEMO003", "Real-time Crowd Detection", "PyTorch", "NVIDIA L40S", 2, 24, 60, 1, -80, "RUNNING", "christ-l40s-01", 42),
            ("CHR-DEMO-004", "Aditya Rao", "DEMO004", "Neural Radiance Fields", "JAX", "NVIDIA RTX 3090", 4, 20, 120, 2, -130, "RUNNING", "christ-rtx-02", 75),
            ("CHR-DEMO-005", "Sara Mathew", "DEMO005", "Smart Attendance Model", "PyTorch", "Any", 1, 12, 25, 2, -9, "QUEUED", None, 0),
            ("CHR-DEMO-006", "Kevin George", "DEMO006", "Protein Structure Prediction", "PyTorch", "NVIDIA A100 80GB", 2, 40, 75, 1, -12, "QUEUED", None, 0),
            ("CHR-DEMO-007", "Nisha Thomas", "DEMO007", "Energy Demand Forecasting", "TensorFlow", "Any", 2, 16, 40, 2, -7, "QUEUED", None, 0),
            ("CHR-DEMO-008", "Joel Martin", "DEMO008", "Medical Image Segmentation", "MONAI", "NVIDIA L40S", 1, 32, 55, 1, -5, "QUEUED", None, 0),
            ("CHR-DEMO-009", "Diya Menon", "DEMO009", "Campus Chatbot", "Hugging Face", "NVIDIA RTX 4090", 1, 18, 35, 3, -3, "QUEUED", None, 0),
            ("CHR-DEMO-010", "Arjun Das", "DEMO010", "Diffusion Image Generator", "PyTorch", "NVIDIA A100 80GB", 4, 60, 150, 3, -2, "QUEUED", None, 0),
        ]
        for job in jobs:
            (job_id, name, register, title, framework, model, count, vram, duration,
             priority, submitted_offset, status, node_id, elapsed) = job
            submitted = now + timedelta(minutes=submitted_offset)
            started = submitted + timedelta(minutes=2) if status == "RUNNING" else None
            progress = min(100, elapsed / duration * 100)
            connection.execute(
                """INSERT INTO jobs (job_id, student_name, register_number, project_title,
                   framework, gpu_model, gpu_count, min_vram_gb, estimated_minutes, priority,
                   submitted_at, status, node_id, started_at, elapsed_minutes, progress,
                   last_updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (job_id, name, register, title, framework, model, count, vram, duration,
                 priority, submitted.isoformat(), status, node_id,
                 started.isoformat() if started else None, elapsed, progress,
                 now.isoformat() if status == "RUNNING" else submitted.isoformat()),
            )

        completed = [
            ("CHR-DEMO-011", "Irene Paul", "DEMO011", "Sign Language Recognition", "PyTorch", "NVIDIA RTX 4090", 1, 16, 30, 2, 260),
            ("CHR-DEMO-012", "Vishnu Prasad", "DEMO012", "Traffic Flow Prediction", "TensorFlow", "NVIDIA A100 80GB", 2, 32, 50, 1, 220),
            ("CHR-DEMO-013", "Anna James", "DEMO013", "Plant Disease Classifier", "Keras", "NVIDIA RTX 3090", 1, 12, 20, 3, 180),
            ("CHR-DEMO-014", "Sam Kurian", "DEMO014", "Document Layout Analysis", "Hugging Face", "NVIDIA L40S", 1, 24, 45, 2, 140),
            ("CHR-DEMO-015", "Riya Shah", "DEMO015", "Speech Emotion Recognition", "PyTorch", "NVIDIA RTX 4090", 1, 16, 35, 2, 100),
        ]
        for job in completed:
            job_id, name, register, title, framework, model, count, vram, duration, priority, ago = job
            submitted = now - timedelta(minutes=ago)
            started = submitted + timedelta(minutes=4)
            finished = started + timedelta(minutes=duration)
            connection.execute(
                """INSERT INTO jobs (job_id, student_name, register_number, project_title,
                   framework, gpu_model, gpu_count, min_vram_gb, estimated_minutes, priority,
                   submitted_at, status, node_id, started_at, completed_at, elapsed_minutes,
                   progress, last_updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMPLETED',
                   ?, ?, ?, ?, 100, ?)""",
                (job_id, name, register, title, framework, model, count, vram, duration, priority,
                 submitted.isoformat(), "christ-a100-01" if "A100" in model else "christ-rtx-01",
                 started.isoformat(), finished.isoformat(), duration, finished.isoformat()),
            )

    @staticmethod
    def _seed_telemetry(connection: sqlite3.Connection, now: datetime) -> None:
        from .telemetry import collect_cluster_snapshot

        records = []
        columns = [
            "timestamp", "node_id", "gpu_util", "vram_used_gb", "vram_total_gb",
            "gpu_temp_c", "power_w", "cpu_util", "ram_util", "ups_status",
        ]
        for minutes_ago in range(360, 0, -5):
            timestamp = now - timedelta(minutes=minutes_ago)
            snapshot, _, _ = collect_cluster_snapshot(timestamp, use_host_metrics=False, use_nvml=False)
            for _, row in snapshot.iterrows():
                records.append(tuple(row[column] for column in columns))
        connection.executemany(
            f"INSERT OR REPLACE INTO telemetry ({', '.join(columns)}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            records,
        )
