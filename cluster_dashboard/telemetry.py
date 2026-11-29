"""Host and synthetic telemetry for the CHRIST GPU cluster digital twin.

Synthetic values are deterministic within a two-second sampling bucket, so each
new refresh produces a new sensor sample. NVML and psutil are optional at
runtime; missing hardware/drivers never stop the demo.
"""
from __future__ import annotations

from datetime import datetime, timezone
import zlib

import numpy as np
import pandas as pd
import psutil

UTC = timezone.utc

NODE_PROFILES = (
    {
        "node_id": "christ-a100-01",
        "node_name": "AI Research Node",
        "location": "Central Block · AI Lab",
        "gpu_model": "NVIDIA A100 80GB",
        "gpu_count": 4,
        "vram_per_gpu_gb": 80,
        "power_limit_w": 400,
        "base_load": 67,
    },
    {
        "node_id": "christ-rtx-01",
        "node_name": "Deep Learning Node",
        "location": "Block I · Deep Learning Lab",
        "gpu_model": "NVIDIA RTX 4090",
        "gpu_count": 4,
        "vram_per_gpu_gb": 24,
        "power_limit_w": 450,
        "base_load": 54,
    },
    {
        "node_id": "christ-l40s-01",
        "node_name": "Computer Vision Node",
        "location": "Block II · Vision Lab",
        "gpu_model": "NVIDIA L40S",
        "gpu_count": 2,
        "vram_per_gpu_gb": 48,
        "power_limit_w": 350,
        "base_load": 73,
    },
    {
        "node_id": "christ-rtx-02",
        "node_name": "Student Project Node",
        "location": "Block III · Project Lab",
        "gpu_model": "NVIDIA RTX 3090",
        "gpu_count": 4,
        "vram_per_gpu_gb": 24,
        "power_limit_w": 350,
        "base_load": 43,
    },
)


def utc_now() -> datetime:
    return datetime.now(UTC)


def _normalise_time(value: datetime | None) -> datetime:
    if value is None:
        return utc_now()
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def host_metrics() -> dict:
    """Return a small, safe snapshot of local CPU and memory metrics."""
    memory = psutil.virtual_memory()
    return {
        "cpu_util": float(psutil.cpu_percent(interval=0.05)),
        "ram_util": float(memory.percent),
        "ram_used_gb": float(memory.used / 1024**3),
        "ram_total_gb": float(memory.total / 1024**3),
        "logical_cores": int(psutil.cpu_count(logical=True) or 0),
    }


def _synthetic_node(profile: dict, node_index: int, now: datetime) -> tuple[dict, list[dict]]:
    minute = now.timestamp() / 60
    bucket = int(now.timestamp() // 2)
    seed = zlib.crc32(profile["node_id"].encode()) + bucket
    rng = np.random.default_rng(seed)
    gpu_rows: list[dict] = []

    for gpu_index in range(profile["gpu_count"]):
        phase = node_index * 1.37 + gpu_index * 0.81
        utilisation = np.clip(
            profile["base_load"]
            + 24 * np.sin(minute / 17 + phase)
            + 10 * np.sin(minute / 5.3 + phase / 2)
            + rng.normal(0, 2.5),
            2,
            99,
        )
        memory_pct = np.clip(utilisation * 0.78 + 13 + rng.normal(0, 3), 4, 98)
        temperature = np.clip(31 + utilisation * 0.43 + node_index + rng.normal(0, 1), 30, 94)
        idle_power = profile["power_limit_w"] * 0.12
        power = idle_power + (profile["power_limit_w"] - idle_power) * utilisation / 100
        vram_total = float(profile["vram_per_gpu_gb"])
        gpu_rows.append(
            {
                "timestamp": now.isoformat(),
                "node_id": profile["node_id"],
                "gpu_index": gpu_index,
                "gpu_name": profile["gpu_model"],
                "utilization_pct": round(float(utilisation), 1),
                "vram_used_gb": round(vram_total * memory_pct / 100, 2),
                "vram_total_gb": vram_total,
                "temperature_c": round(float(temperature), 1),
                "power_w": round(float(power), 1),
                "power_limit_w": float(profile["power_limit_w"]),
                "fan_speed_pct": round(float(np.clip(24 + utilisation * 0.65, 20, 100)), 1),
                "source": "Synthetic",
            }
        )

    gpu_frame = pd.DataFrame(gpu_rows)
    ram_total = 128.0 if profile["vram_per_gpu_gb"] >= 48 else 64.0
    ram_util = float(np.clip(22 + gpu_frame["utilization_pct"].mean() * 0.58, 12, 96))
    on_battery = node_index == 3 and int(now.timestamp() // 300) % 12 == 0
    node = {
        "timestamp": now.isoformat(),
        "node_id": profile["node_id"],
        "node_name": profile["node_name"],
        "location": profile["location"],
        "gpu_model": profile["gpu_model"],
        "gpu_count": profile["gpu_count"],
        "vram_per_gpu_gb": float(profile["vram_per_gpu_gb"]),
        "vram_total_gb": float(gpu_frame["vram_total_gb"].sum()),
        "vram_used_gb": round(float(gpu_frame["vram_used_gb"].sum()), 2),
        "gpu_util": round(float(gpu_frame["utilization_pct"].mean()), 1),
        "gpu_temp_c": round(float(gpu_frame["temperature_c"].max()), 1),
        "power_w": round(float(gpu_frame["power_w"].sum()), 1),
        "power_limit_w": float(gpu_frame["power_limit_w"].sum()),
        "fan_speed_pct": round(float(gpu_frame["fan_speed_pct"].mean()), 1),
        "cpu_util": round(float(np.clip(14 + gpu_frame["utilization_pct"].mean() * 0.64, 5, 99)), 1),
        "ram_util": round(ram_util, 1),
        "ram_used_gb": round(ram_total * ram_util / 100, 2),
        "ram_total_gb": ram_total,
        "ups_status": "On Battery" if on_battery else "Utility Power",
        "ups_load_pct": round(float(np.clip(gpu_frame["power_w"].sum() / 18, 15, 88)), 1),
        "ups_runtime_min": int(np.clip(52 - gpu_frame["power_w"].sum() / 55, 12, 48)),
        "status": "Online",
        "data_source": "Synthetic node",
    }
    return node, gpu_rows


def read_nvidia_gpus(now: datetime) -> tuple[list[dict], str]:
    """Read local NVIDIA GPUs through NVML, returning a friendly status on failure."""
    try:
        import pynvml
    except ImportError:
        return [], "NVML package not installed; using synthetic GPU telemetry."

    handles = []
    initialised = False
    try:
        pynvml.nvmlInit()
        initialised = True
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        rows = []
        for index, handle in enumerate(handles):
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            utilisation = pynvml.nvmlDeviceGetUtilizationRates(handle)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            try:
                power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
            except Exception:
                power = 0.0
            try:
                power_limit = pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000
            except Exception:
                power_limit = 0.0
            try:
                fan = pynvml.nvmlDeviceGetFanSpeed(handle)
            except Exception:
                fan = 0.0
            rows.append(
                {
                    "timestamp": now.isoformat(),
                    "node_id": NODE_PROFILES[0]["node_id"],
                    "gpu_index": index,
                    "gpu_name": str(name),
                    "utilization_pct": float(utilisation.gpu),
                    "vram_used_gb": round(memory.used / 1024**3, 2),
                    "vram_total_gb": round(memory.total / 1024**3, 2),
                    "temperature_c": float(
                        pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                    ),
                    "power_w": round(float(power), 1),
                    "power_limit_w": round(float(power_limit), 1),
                    "fan_speed_pct": round(float(fan), 1),
                    "source": "Live NVML",
                }
            )
        return rows, f"NVML connected: {len(rows)} local NVIDIA GPU(s)." if rows else "No NVIDIA GPUs found; using synthetic telemetry."
    except Exception as exc:
        return [], f"NVML unavailable ({exc}); using synthetic GPU telemetry."
    finally:
        if initialised:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def collect_cluster_snapshot(
    now: datetime | None = None,
    use_host_metrics: bool = True,
    use_nvml: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return node aggregates, per-GPU readings, and data-source metadata.

    The first logical node reflects local psutil/NVML hardware when enabled.
    Peer nodes and every UPS reading remain explicitly simulated.
    """
    now = _normalise_time(now)
    node_rows: list[dict] = []
    gpu_rows: list[dict] = []
    for index, profile in enumerate(NODE_PROFILES):
        node, gpus = _synthetic_node(profile, index, now)
        node_rows.append(node)
        gpu_rows.extend(gpus)

    info = {
        "generated_at": now.isoformat(),
        "host_live": False,
        "nvml_live": False,
        "message": "Synthetic cluster demonstration",
        "ups_message": "UPS readings are simulated; no UPS device is connected.",
    }
    if use_host_metrics:
        try:
            host = host_metrics()
            node_rows[0].update(host)
            node_rows[0]["data_source"] = "Live host CPU/RAM + simulated GPU"
            info["host_live"] = True
            info["message"] = "Live host CPU/RAM + synthetic cluster GPU/UPS data"
        except Exception as exc:
            info["message"] = f"psutil unavailable ({exc}); synthetic telemetry active"

    if use_nvml:
        live_gpus, nvml_message = read_nvidia_gpus(now)
        info["message"] = nvml_message if not info["host_live"] else f"{info['message']}. {nvml_message}"
        if live_gpus:
            first_id = NODE_PROFILES[0]["node_id"]
            gpu_rows = [row for row in gpu_rows if row["node_id"] != first_id] + live_gpus
            live_frame = pd.DataFrame(live_gpus)
            models = live_frame["gpu_name"].unique()
            per_gpu_vram = float(live_frame["vram_total_gb"].max())
            node_rows[0].update(
                {
                    "gpu_model": models[0] if len(models) == 1 else "Mixed NVIDIA GPUs",
                    "gpu_count": len(live_gpus),
                    "vram_per_gpu_gb": per_gpu_vram,
                    "vram_total_gb": round(float(live_frame["vram_total_gb"].sum()), 2),
                    "vram_used_gb": round(float(live_frame["vram_used_gb"].sum()), 2),
                    "gpu_util": round(float(live_frame["utilization_pct"].mean()), 1),
                    "gpu_temp_c": round(float(live_frame["temperature_c"].max()), 1),
                    "power_w": round(float(live_frame["power_w"].sum()), 1),
                    "power_limit_w": round(float(live_frame["power_limit_w"].sum()), 1),
                    "fan_speed_pct": round(float(live_frame["fan_speed_pct"].mean()), 1),
                    "data_source": "Live NVML GPU + psutil CPU/RAM; simulated UPS",
                }
            )
            info["nvml_live"] = True

    nodes = pd.DataFrame(node_rows).sort_values("node_id").reset_index(drop=True)
    gpus = pd.DataFrame(gpu_rows).sort_values(["node_id", "gpu_index"]).reset_index(drop=True)
    return nodes, gpus, info
