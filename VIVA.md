# Viva Preparation

## CHRIST Campus GPU Cluster Utilization & Real-Time AI Job Scheduling Dashboard

**CHRIST University — CAIA Python Assignment**<br>
**Student:** JIBIN JIJO<br>
**Register Number:** 2647261

Use these answers as speaking notes. Demonstrate the actual app where possible, and always distinguish measured host data from synthetic demo data.

## Quick technical questions

### 1. What is the objective of the project?

The project demonstrates near-real-time infrastructure visualisation and resource-aware AI job scheduling in one Streamlit dashboard. It combines local CPU/RAM telemetry, optional local NVIDIA telemetry, a clearly labelled synthetic four-node cluster, and a persistent SQLite job queue.

### 2. Is this connected to the real CHRIST campus cluster?

No. It is an academic prototype. The four-node cluster and UPS are simulated, while `psutil` and optional NVML readings describe only the machine running the application. No actual campus integration is claimed.

### 3. Why did you use Streamlit?

Streamlit turns Python data and Plotly figures into an interactive web interface with relatively little frontend code. Sidebar navigation, widgets, reruns, tables, and download controls are suitable for a data-focused academic dashboard.

### 4. What are the four sidebar views?

They are **Campus Overview**, **Live Telemetry**, **AI Job Scheduler**, and **Workload Analytics**. Together they cover status, sensor readings, queue operations, and historical/workload visualisation.

### 5. What is the role of each Python module?

- `app.py`: Streamlit entry point, navigation, layout, and interaction.
- `cluster_dashboard/telemetry.py`: local, optional NVML, and synthetic telemetry.
- `cluster_dashboard/scheduler.py`: priority/aging ranking and GPU/VRAM allocation decisions.
- `cluster_dashboard/database.py`: SQLite persistence and data access.

This separation makes the code easier to test and maintain than placing all logic in one UI file.

### 6. What does `psutil` measure?

`psutil` provides host system information such as CPU utilisation and RAM usage. In this project it measures the computer or container running Python; it does not magically collect data from remote campus nodes.

### 7. What are `pynvml` and NVML?

NVML is NVIDIA's Management Library for querying supported GPU state. `pynvml` supplies Python bindings to that library. It can expose metrics such as temperature, power, utilisation, memory, and sometimes fan speed, depending on GPU and driver support.

### 8. Does installing `pynvml` guarantee GPU telemetry?

No. A compatible NVIDIA GPU, working driver/NVML library, and operating-system permissions are also needed. If NVML is unavailable or a sensor is unsupported, the app must not present a synthetic value as a real reading.

### 9. Why is a synthetic fallback necessary?

Most development machines do not contain a four-node GPU cluster. The fallback makes the interface and scheduling logic demonstrable anywhere. Its explicit label is essential because synthetic values are for simulation, not factual infrastructure reporting.

### 10. Which representative nodes are used?

The demo represents one node each for **A100, RTX 4090, L40S, and RTX 3090**. These are demonstration profiles and must not be described as verified CHRIST University hardware.

### 11. Why use SQLite?

SQLite is included with Python, requires no separate database server, and provides transactional persistent storage in one file. Here the path is `data/christ_gpu.db`, making local queue persistence and inspection straightforward.

### 12. What are SQLite's limitations in this project?

It is not a distributed database and is not intended here for high-concurrency production scheduling. On some cloud hosts its file is ephemeral, so a restart or redeployment can erase queue history.

### 13. What is a priority-based scheduler?

A priority-based scheduler gives more urgent or important jobs greater scheduling consideration. Static priority alone can starve a low-priority job if higher-priority work keeps arriving.

### 14. What is aging, and how does it improve fairness?

Aging improves a queued job's scheduling score as it waits. This project uses lower scores first:

```text
base priority: High = 1, Normal = 2, Low = 3
effective_priority = base_priority - min(wait_minutes / 60, 1.5)
```

A waiting job gains one priority level per hour, capped at 1.5 levels; older submission time breaks ties. An aged low-priority job can therefore overtake a new normal-priority job, but a new high-priority job still wins because the aging benefit is capped. Aging reduces starvation; it does not prove perfect fairness or equal resource shares.

### 15. What does resource-aware allocation mean?

Before allocation, the scheduler compares a job's GPU and VRAM request with available node capacity. A job that does not fit remains queued. This prevents impossible assignments and recognises that GPU count alone is insufficient when memory requirements differ.

### 16. Why must both GPU and VRAM be checked?

A node can have a GPU available but too little free VRAM for a model or batch. Assigning only by GPU availability could overload memory and make a real workload fail. VRAM is therefore a separate scheduling constraint.

### 17. What happens during a scheduling pass?

The scheduler updates running-job progress, completes jobs whose estimated time has elapsed, and frees their GPUs. It ranks queued work by effective priority and submission time, then checks each request against node model, free GPU count, and per-GPU VRAM. It reserves whole GPUs on one best-fit node and skips requests that do not fit. It also caps each register number at two concurrent jobs. The resulting state is committed to SQLite.

### 18. What do cancellation and completion mean here?

They are job lifecycle operations recorded by the dashboard. They update queue/allocation state and make simulated resources available as applicable. They do not prove that a remote operating-system process was killed or that an AI model finished executing.

### 19. What does the +5 minute button do?

It advances the simulated timeline by five minutes so waiting and lifecycle behaviour can be demonstrated quickly. It does not alter the host clock and is not a measurement of five minutes of real computation.

### 20. Is this scheduler an artificial intelligence algorithm?

No. “AI job” identifies the workload category. The scheduling method is rule-based priority, aging, and resource-fit logic; no trained predictive scheduler is claimed.

### 21. Why are Pandas and NumPy used?

Pandas provides DataFrames for tabular telemetry/job data, grouping, filtering, and CSV export. NumPy supports efficient numerical arrays and calculations, including values used for simulation and analytics.

### 22. Why use Plotly?

Plotly creates interactive charts within Streamlit. Users can inspect trends and compare workload or node behaviour. A heatmap summarises variation across two dimensions, such as node and time, more compactly than many separate line charts.

### 23. What is the purpose of CSV export?

CSV export lets users preserve displayed tabular results, inspect them in spreadsheet software, or perform further analysis in Pandas. An export is only as reliable as its labelled source: synthetic data remains synthetic after export.

### 24. How does refresh work?

If `streamlit-autorefresh` is available, it triggers periodic app reruns. Otherwise, a manual-refresh control is used. This is refresh-based near-real-time monitoring, not a hard-real-time system with guaranteed deadlines.

### 25. What is shown by the UPS panel?

UPS state, load, and runtime are simulated to demonstrate how power infrastructure could appear in an operations dashboard. There is no actual UPS USB integration, and the values must not be used for electrical or safety decisions.

### 26. How would you validate the scheduler?

The suite currently contains 14 tests. It checks priority ordering, waiting-time aging, insufficient VRAM, GPU capacity boundaries, the two-job per-student limit, best-fit placement, cancellation, completion, persistence across database instances, demo reset, validation, telemetry bounds, and a headless four-page UI flow. Also check that capacity never becomes negative and that +5 minute simulation changes only simulated state.

### 27. How would you validate telemetry?

Compare local CPU/RAM plausibly with the host system monitor, test NVML both available and unavailable, verify unsupported sensor handling, and confirm that synthetic data always carries a visible source label.

### 28. What command runs automated tests?

Activate the virtual environment and run:

```bash
.venv/bin/python -m pytest -q
```

The current suite contains 14 tests. The `-q` option selects quieter output; the pass count should always come from the actual run being demonstrated.

### 29. What changes when deploying to Streamlit Community Cloud?

`app.py` is the entry point and `requirements.txt` declares dependencies. Host telemetry then describes the cloud host, NVML depends on hardware/driver exposure, and SQLite may be ephemeral. Public demos should contain only non-sensitive data.

### 30. What security features are not implemented?

There is no role-based login, email notification service, distributed agent system, remote machine control, or actual UPS USB integration. These should not be claimed. Real multi-user deployment would require appropriate authentication, authorisation, auditing, and data protection.

## Five-mark synthesis questions

### Q1. Explain the architecture and data flow.

A strong answer includes these points:

1. The browser interacts with `app.py`, which supplies four Streamlit sidebar views.
2. `telemetry.py` gathers local CPU/RAM through `psutil`, optional local NVIDIA data through NVML, and labelled synthetic cluster/UPS data.
3. `scheduler.py` applies priority, waiting-time aging, and GPU/VRAM feasibility to queued jobs.
4. `database.py` persists queue data in `data/christ_gpu.db`; Pandas, NumPy, and Plotly support analytics and visualisation.
5. CSV controls export displayed data. No distributed agent or actual campus connection is part of this architecture.

### Q2. Explain the scheduling algorithm and its fairness.

1. A submitted job enters the persistent queue with priority and GPU/VRAM requirements.
2. Queued jobs receive a scheduling rank based on priority and waiting-time aging.
3. Available node resources are compared with each candidate's requirements.
4. The highest-ranked feasible candidate can be allocated; infeasible work remains queued instead of exceeding capacity.
5. Aging reduces starvation when older jobs are repeatedly bypassed. Cancellation/completion updates state, while +5 minute simulation accelerates demonstrations. This improves fairness but is not a formal equal-share guarantee.

### Q3. Differentiate real telemetry, optional telemetry, and simulation.

1. `psutil` readings are real measurements of the executing host's CPU and RAM.
2. NVML readings are real local NVIDIA sensor values only when hardware, driver, library, sensor support, and permissions permit them.
3. The four-node cluster and UPS values are synthetic demonstration data.
4. Cloud host values describe the cloud machine, not the student's laptop or CHRIST infrastructure.
5. Clear labels preserve scientific honesty and prevent unsupported conclusions about campus utilisation.

### Q4. What are the project's innovations and limitations?

**Innovations:** a transparent hybrid telemetry model, combined GPU/VRAM allocation, priority with aging, accelerated lifecycle simulation, and a portable persistent dashboard.

**Limitations:** only four representative simulated nodes, refresh-based rather than hard-real-time updates, hardware-dependent sensors, local SQLite scalability, and no real workload execution or campus/UPS integration. Therefore it demonstrates concepts but does not establish production performance or actual energy savings.

### Q5. How is the project validated and deployed responsibly?

Run `.venv/bin/python -m pytest -q` (14 tests currently pass), then manually test launch, source labels, queue persistence, priority/aging, insufficient resources, lifecycle transitions, charts, CSV export, and refresh fallback. Deploy with `app.py` and `requirements.txt` on Streamlit Community Cloud, while documenting host-dependent telemetry and ephemeral SQLite. Use synthetic/non-sensitive public data, report actual test evidence only, and never present the demo as an authorised campus control system.

## One-minute closing summary

“This Python 3.11 project uses Streamlit, Pandas, NumPy, Plotly, SQLite, and `psutil`, with optional NVML support. Its main contribution is an honest, portable demonstration of GPU-cluster observability and fair resource-aware scheduling. Real host data and synthetic cluster data are explicitly separated. The scheduler combines priority, waiting-time aging, and GPU/VRAM feasibility, while SQLite preserves the local queue. The system is an educational near-real-time dashboard—not a production campus integration, remote controller, or real UPS interface.”
