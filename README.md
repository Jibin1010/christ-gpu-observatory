# CHRIST Campus GPU Cluster Utilization & Real-Time AI Job Scheduling Dashboard

**CHRIST University — CAIA Python Assignment**<br>
**Student:** JIBIN JIJO<br>
**Register Number:** 2647261
**Runtime:** Python 3.11

## Overview

This academic Streamlit project demonstrates GPU-cluster monitoring and resource-aware AI job scheduling. It combines local host telemetry with a **clearly labelled synthetic four-node GPU cluster**, allowing the system to be demonstrated without access to real campus infrastructure.

The sidebar provides four views:

1. **Campus Overview** — representative nodes, cluster status, and simulated UPS information.
2. **Live Telemetry** — local CPU/RAM, optional local NVIDIA GPU data, synthetic node readings, and refresh controls.
3. **AI Job Scheduler** — job submission, a persistent queue, fair priority/aging scheduling, GPU/VRAM allocation, cancellation, completion, and **+5 minute simulation**.
4. **Workload Analytics** — historical telemetry charts, a heatmap, workload charts, and CSV exports.

> **Scope:** This is a learning prototype, not a production campus system. It is not connected to CHRIST University's real cluster. The A100, RTX 4090, L40S, and RTX 3090 nodes are representative simulated profiles, not a statement of actual campus inventory. Local readings describe only the machine running the app. UPS state, load, and runtime are simulated. Scheduling changes dashboard/database state; it does not launch or control remote jobs. Seeded student names, register numbers, and projects are fictional demonstration data.

## Features

- Local CPU and RAM monitoring with `psutil`.
- Optional local NVIDIA temperature, power, fan, and related telemetry through `pynvml`/NVML, subject to hardware and driver support.
- Honest synthetic fallback for multi-node demonstrations; simulated data is not presented as hardware measurements.
- Four representative nodes: **A100, RTX 4090, L40S, and RTX 3090**.
- Simulated UPS state, load, and runtime for demonstration only.
- Persistent SQLite AI job queue at `data/christ_gpu.db`.
- Priority scheduling with waiting-time aging to reduce starvation.
- Resource-aware allocation using GPU and VRAM requests and availability.
- Job submission, cancellation, completion, and simulated time advancement.
- Plotly charts, historical telemetry views, heatmap, workload analytics, and CSV downloads.
- Optional automatic refresh with `streamlit-autorefresh`; manual refresh remains available when it is not installed.
- 14 automated tests covering persistence, fairness, resource fit, telemetry bounds, and the four-page UI flow.

## Assignment rubric map

| Rubric area | Evidence in this project |
|---|---|
| Topic selection | A campus GPU-cluster operations and AI queue scheduler, directly tied to shared CHRIST University AI compute. |
| Implementation | Modular Python application, four working views, persistent SQLite ledger, validated forms, interactive charts/tables, CSV exports, and 14 tests. |
| Innovation / real-time data | Hybrid local psutil/NVML telemetry, transparent synthetic digital twin, priority aging, per-student fairness, VRAM-aware best-fit placement, and simulated time. |
| Concept clarity / viva | `VIVA.md` explains the architecture, exact scheduling formula, data provenance, limitations, and likely questions. |

## Innovative aspects

1. **Hybrid telemetry with an explicit trust boundary:** real host measurements and synthetic cluster data coexist, while labels preserve their different meanings.
2. **Fairness beyond static priority:** aging increases the scheduling consideration of waiting jobs, reducing the risk that new high-priority jobs indefinitely postpone older ones.
3. **Two-dimensional resource fit:** both GPU and VRAM requirements are checked before allocation instead of treating every GPU as interchangeable.
4. **Safe cluster experimentation:** the +5 minute control supports repeatable scheduling demonstrations without controlling physical machines.
5. **Operational context:** temperature, power, fan, and simulated UPS indicators show why scheduling and infrastructure monitoring are related.
6. **Portable persistence and reproducibility:** SQLite preserves queue state locally without requiring a separate database server.

“Real-time” here means refresh-based, near-real-time visualisation. It does **not** mean hard-real-time control or guaranteed latency.

## Architecture

```mermaid
flowchart TB
    U[User browser] --> A[Streamlit app.py]
    A --> V1[Campus Overview]
    A --> V2[Live Telemetry]
    A --> V3[AI Job Scheduler]
    A --> V4[Workload Analytics]

    A --> T[cluster_dashboard.telemetry]
    P[psutil: local CPU and RAM] --> T
    N[Optional pynvml/NVML: local NVIDIA GPU] --> T
    S[Labelled synthetic four-node cluster and UPS] --> T
    T --> A

    A --> J[cluster_dashboard.scheduler]
    J --> D[cluster_dashboard.database]
    A --> D
    D --> Q[(SQLite: data/christ_gpu.db)]

    A --> C[Pandas, NumPy and Plotly analytics]
    C --> A
    A --> E[CSV exports]
    R[Optional streamlit-autorefresh or manual refresh] --> A
```

There are no distributed monitoring agents in this design. The arrows represent local Python calls, data access, and browser interaction.

## Project structure

```text
.
├── app.py                         # Streamlit entry point and four sidebar views
├── cluster_dashboard/
│   ├── __init__.py                # Package metadata
│   ├── charts.py                  # Reusable Plotly figures
│   ├── database.py                # SQLite persistence and queue data access
│   ├── telemetry.py               # Local, optional NVML, and synthetic telemetry
│   └── scheduler.py               # Priority/aging and resource-aware scheduling
├── .streamlit/config.toml         # Theme and server defaults
├── data/
│   ├── .gitkeep                   # Keeps the runtime data directory in Git
│   └── christ_gpu.db              # Runtime database (ignored by Git)
├── tests/
│   ├── test_app.py                # Headless four-page and submission test
│   ├── test_database.py           # Persistence, reset, and validation tests
│   ├── test_scheduler.py          # Fairness and allocation tests
│   └── test_telemetry.py          # Bounds and determinism tests
├── requirements.txt               # Application dependencies
├── requirements-dev.txt           # Application dependencies + pytest
├── README.md
├── VIVA.md
└── PROJECT_REPORT.md
```

## Requirements

- Python **3.11**
- Streamlit, Pandas, NumPy, Plotly, and `psutil`
- SQLite3 (included in the Python standard library)
- `nvidia-ml-py` (provides the `pynvml` module) for optional local NVIDIA NVML telemetry
- `streamlit-autorefresh` for automatic reruns; manual refresh is the fallback
- Pytest from `requirements-dev.txt` for running the test suite

For NVML telemetry, a compatible NVIDIA GPU, a working NVIDIA driver/NVML library, and suitable operating-system permissions are required. Installing the Python package alone does not install a GPU driver. On a machine without a usable NVIDIA driver, the app displays an NVML-unavailable message and uses labelled synthetic GPU data.

## Installation

From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

Use `pip install -r requirements.txt` instead if only running the app. On Windows, activate the environment with `.venv\Scripts\activate` instead of the `source` command. The virtual environment is already ignored by Git.

## Run and use

```bash
streamlit run app.py
```

Open the local address printed by Streamlit. Use the sidebar as follows:

1. Start with **Campus Overview** and check the data-source labels. Do not interpret representative nodes or UPS values as real campus measurements.
2. Open **Live Telemetry**. Local CPU/RAM values come from the host. NVIDIA fields appear only when NVML can read them; unsupported fields may be unavailable. Otherwise, use the clearly marked synthetic cluster demonstration.
3. Open **AI Job Scheduler**, submit a job with its resource request and priority, and inspect the queue. Run scheduling, then demonstrate cancellation, completion, and +5 minute simulation. These are application lifecycle actions, not remote process control.
4. Open **Workload Analytics** after collecting samples or queue activity. Inspect historical charts, the heatmap, workload distributions, and use the supplied CSV export controls.
5. If automatic refresh is enabled, allow the page to rerun periodically. Otherwise, use the manual refresh control.

### Queue and scheduling behaviour

- New jobs are stored in SQLite so local queue state survives application reruns and ordinary restarts while the database file remains intact.
- Base priority is High = 1, Normal = 2, Low = 3. The effective score is `priority - min(wait_minutes / 60, 1.5)`, and lower scores are considered first. A waiting job gains at most 1.5 priority levels; older submission time breaks ties.
- A student may run at most two jobs concurrently. A job reserves whole GPUs on exactly one node; it never spans nodes.
- A job is allocated only when its GPU count, requested model, and minimum per-GPU VRAM fit the node. Best-fit placement chooses the eligible node with the fewest free GPUs, then the lower-VRAM node.
- Infeasible work remains queued rather than creating negative capacity. A blocked high-priority request can be skipped so that a lower-ranked request that fits can use otherwise idle resources.
- Cancellation and completion update persistent job state and release the associated simulated allocation as implemented by the scheduler.
- **+5 minute simulation** advances the demonstration timeline; it does not change the computer clock or prove that a real AI workload executed.

## Configuration and data

The database path is:

```text
data/christ_gpu.db
```

Run the app from a directory where it can create/update this file. Back up the database before resetting a demonstration if queue history matters. Telemetry availability and historical depth depend on runtime, sensor support, and how long data has been collected. Cloud filesystem lifetime can be shorter than the app lifetime.

## Deployment: Streamlit Community Cloud

1. Place `app.py` and `requirements.txt` in the repository root, together with the `cluster_dashboard` package.
2. Push the project to the student's own repository and create a Streamlit Community Cloud app using **`app.py`** as the entry point. Select Python 3.11 if the platform asks; `.python-version` records this preference.
3. Deploy and test all four views. `requirements.txt` already includes auto-refresh and NVML support; the app still falls back safely if the cloud host lacks a driver.
4. Keep the demo disclosure visible and replace the link placeholders below.

**Cloud limitations:** telemetry is synthetic or dependent on the cloud host. Local `psutil` values do not describe the developer's laptop or a CHRIST cluster. NVML is normally unavailable unless the host actually exposes a compatible NVIDIA GPU and driver. SQLite storage is ephemeral or reset on some hosting platforms, so cloud queue history is not a durable record. Do not place private operational data in a public demo.

## Testing and validation

Run:

```bash
.venv/bin/python -m pytest -q
```

The current suite contains **14 tests** and passes in the clean virtual environment. It covers priority ordering, waiting-time aging, resource feasibility, per-student concurrency, completion/cancellation, best-fit placement, SQLite persistence, validation, telemetry bounds, and a headless Streamlit flow across all four pages.

Recommended manual checks:

- Launch with no NVIDIA GPU and confirm the synthetic source is clearly labelled.
- Compare local CPU/RAM values plausibly with the host's own system monitor.
- Submit a job and verify that it remains in SQLite after an ordinary local restart.
- Request more VRAM than is available and confirm that no impossible allocation occurs.
- Demonstrate aging with waiting jobs and verify cancellation/completion state transitions.
- Use +5 minute simulation and confirm that only the simulated timeline is affected.
- Inspect charts/heatmap and open exported CSV files in a spreadsheet or DataFrame.
- Hide/uninstall optional auto-refresh in a test environment and verify manual refresh still works.

No universal performance numbers are claimed: sensor values and timings depend on the host and demonstration workload.

## Troubleshooting

### `pynvml` imports but NVML fails

- Run `nvidia-smi` to check whether the operating system can see the NVIDIA driver and GPU.
- Confirm that the NVIDIA driver includes a loadable NVML library. A CUDA installation by itself is not a substitute for a working driver.
- Match the installed NVIDIA driver and GPU platform; remote/cloud desktops may not expose NVML even when the machine has a GPU.
- Read the displayed exception rather than silently treating an NVML failure as a zero reading.
- Use the labelled synthetic fallback for the assignment demo.

### NVML permission errors

- Check device access and driver permissions with the system administrator.
- Linux device-file ACLs, containers, and virtualisation can restrict access.
- Do not run the whole dashboard as root or use permissive `chmod 777` merely to hide a permission problem.
- On unsupported systems, including many macOS machines, use synthetic GPU telemetry; local CPU/RAM via `psutil` can still work.

### SQLite errors or missing database

- Ensure the `data` directory exists and the current user can write to it.
- Check free disk space and avoid running from a read-only directory.
- If the database is locked, close duplicate writers and retry; do not delete the database as a first response.
- Remember that redeploying or restarting some cloud containers can reset the file.

### Charts or refresh do not update

- Generate several samples and submit some jobs before expecting meaningful history.
- Install `streamlit-autorefresh` if automatic refresh is desired, or use manual refresh.
- Check the terminal traceback and confirm that the virtual environment is activated.

## Ethics, limitations, and security

- **Transparency:** synthetic nodes and UPS values must remain labelled. No real campus integration, accuracy improvement, energy saving, or production readiness is claimed.
- **Privacy:** `psutil` and NVML describe the executing host. Do not expose private host/job data in a public deployment or exported CSV.
- **Security:** this prototype has no role-based login, email service, distributed agent framework, or remote-control capability. Do not imply otherwise. Add authentication and deployment controls before any real multi-user use.
- **Safety:** simulated UPS state/load/runtime is not an actual UPS USB/SNMP integration and must never guide power-safety decisions.
- **Execution:** cancellation/completion changes dashboard state; it is not a guarantee that an operating-system or remote process was stopped.
- **Scale:** local SQLite and an in-process scheduler are appropriate for a demonstration, not a high-concurrency distributed production cluster.
- **AI terminology:** “AI job” describes the workload type. The scheduler is rule-based priority/aging logic, not a claim of a trained machine-learning scheduler.

## Submission links

- **GitHub repository:** `[STUDENT TO REPLACE: insert your actual repository URL, or write "Not submitted".]`
- **Deployed application:** `[STUDENT TO REPLACE: insert your actual Streamlit Community Cloud URL, or write "Not deployed".]`
- **Screenshots/evidence:** `[STUDENT TO REPLACE: add your own screenshots and validation evidence.]`

A local Git repository has been initialised on the `main` branch. The database, virtual environment, caches, and exported CSVs are excluded by `.gitignore`. Replace the placeholders above, commit, create the student's GitHub repository, and push. A deployment cannot be published without the student's own Streamlit/GitHub account.
