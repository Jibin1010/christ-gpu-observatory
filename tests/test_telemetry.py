"""Tests for deterministic synthetic telemetry and safe host fallback."""
from datetime import datetime, timezone

from cluster_dashboard.telemetry import NODE_PROFILES, collect_cluster_snapshot

UTC = timezone.utc
NOW = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)


def test_snapshot_shape_and_bounds():
    nodes, gpus, info = collect_cluster_snapshot(NOW, use_host_metrics=False, use_nvml=False)
    assert len(nodes) == len(NODE_PROFILES)
    assert len(gpus) == sum(node["gpu_count"] for node in NODE_PROFILES)
    assert nodes["gpu_util"].between(0, 100).all()
    assert gpus["utilization_pct"].between(0, 100).all()
    assert gpus["temperature_c"].between(20, 100).all()
    assert (gpus["vram_used_gb"] <= gpus["vram_total_gb"]).all()
    assert not info["host_live"] and not info["nvml_live"]
    assert "Synthetic" in info["message"]


def test_synthetic_snapshot_is_deterministic_within_bucket():
    first_nodes, first_gpus, _ = collect_cluster_snapshot(NOW, False, False)
    second_nodes, second_gpus, _ = collect_cluster_snapshot(NOW, False, False)
    assert first_nodes.equals(second_nodes)
    assert first_gpus.equals(second_gpus)


def test_all_nodes_have_scheduler_metadata():
    nodes, _, _ = collect_cluster_snapshot(NOW, False, False)
    required = {"node_id", "gpu_model", "gpu_count", "vram_per_gpu_gb", "status"}
    assert required.issubset(nodes.columns)
    assert (nodes["status"] == "Online").all()
    assert (nodes["gpu_count"] > 0).all()
