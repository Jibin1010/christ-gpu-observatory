# Project Report

## CHRIST Campus GPU Cluster Utilization & Real-Time AI Job Scheduling Dashboard

**CHRIST University**<br>
**CAIA Python Assignment**

| Submission detail | Information |
|---|---|
| Student | **JIBIN JIJO** |
| Register number | **2647261** |
| Programming environment | **Python 3.11** |
| Application type | Streamlit monitoring and scheduling prototype |
| Faculty / course section | **MCA · CAIA Python Assignment** |
| Academic year | **2026–2027** |
| Submission date | **29 November 2026** |
| GitHub repository | <https://github.com/Jibin1010/christ-gpu-observatory> |
| Live Streamlit app | <https://christ-gpu-observatory.streamlit.app/> |

## Abstract

GPU-accelerated AI workloads require both infrastructure visibility and careful allocation of limited compute resources. This project presents a Python dashboard that combines these two topics in a portable academic demonstration. The application uses Streamlit for its four-view browser interface, `psutil` for local CPU and RAM telemetry, optional `pynvml`/NVML support for compatible local NVIDIA GPUs, and a clearly labelled synthetic cluster for multi-node demonstrations. Four representative nodes—A100, RTX 4090, L40S, and RTX 3090—provide a consistent environment for exploring temperature, power, fan, utilisation, and resource-allocation concepts. UPS state, load, and runtime are simulated.

The scheduling component stores AI jobs in SQLite and uses priority, waiting-time aging, and GPU/VRAM feasibility when allocating resources. It supports submission, cancellation, completion, and a +5 minute simulation control. Pandas, NumPy, and Plotly support tabular processing, numerical operations, historical charts, heatmaps, workload visualisations, and CSV exports. Optional automatic refresh is available through `streamlit-autorefresh`, with manual refresh as a fallback.

The result is an educational, near-real-time dashboard rather than a production cluster manager. It has no actual CHRIST campus integration, distributed agents, remote workload execution, or UPS hardware interface. Its principal contribution is an honest and reproducible environment for learning telemetry, scheduling fairness, resource constraints, persistence, and data visualisation.

**Keywords:** Python, Streamlit, GPU telemetry, NVML, SQLite, job scheduling, priority aging, VRAM, data visualisation.

## 1. Introduction

### 1.1 Background

AI training and inference jobs can place heavy demands on GPUs and graphics memory. An operator needs to know not only whether a GPU is idle, but also whether sufficient VRAM is available and whether the infrastructure is operating within reasonable conditions. At the same time, a queue based only on arrival order or static priority can produce poor outcomes: arrival order may ignore urgency, while static priority can indefinitely postpone low-priority jobs.

This assignment integrates monitoring and scheduling concepts in a single application. Since a real campus cluster is not available to the prototype, the system combines real host-level observations with a visibly simulated cluster. This makes the project demonstrable on an ordinary development computer while preserving a clear distinction between measurement and simulation.

### 1.2 Problem statement

The problem is to design a usable Python dashboard that can:

- present host and representative cluster telemetry without misrepresenting its source;
- persist AI job requests and their lifecycle state;
- schedule work using priority, aging, and GPU/VRAM constraints;
- support safe demonstration of waiting and lifecycle behaviour;
- visualise historical telemetry and workload information; and
- export tabular results for further analysis.

The project does not attempt to control a real cluster or claim an operational reduction in campus cost, energy use, or waiting time.

### 1.3 Objectives

1. Build a Python 3.11 Streamlit application with four sidebar views.
2. Collect local CPU/RAM data using `psutil` and optional local NVIDIA data using NVML.
3. Provide a labelled synthetic four-node cluster fallback and simulated UPS indicators.
4. Implement a persistent SQLite AI job queue at `data/christ_gpu.db`.
5. Apply fair priority/aging scheduling with resource-aware GPU and VRAM allocation.
6. Provide submission, cancellation, completion, and +5 minute simulation operations.
7. Display Plotly historical charts, a heatmap, and workload analytics with CSV exports.
8. Support optional auto-refresh while retaining a manual-refresh fallback.
9. Document limitations, validation, deployment, security, and ethical use.

### 1.4 Scope

The implemented scope is a local or hosted **demonstration dashboard**. “Real-time” refers to periodic Streamlit reruns and near-real-time display, not deterministic hard-real-time behaviour. Queue and allocation operations affect application data and simulated resources; they do not dispatch jobs to physical nodes.

Outside the current scope are role-based login, email notifications, distributed telemetry agents, remote machine control, and real UPS USB/SNMP integration. These may be discussed only as future enhancements, not existing features.

## 2. Software requirements and libraries

| Technology | Purpose in the project |
|---|---|
| Python 3.11 | Implementation language and runtime |
| Streamlit | Web interface, sidebar views, widgets, tables, charts, and rerun model |
| Pandas | DataFrame-based filtering, aggregation, tabular display, and CSV handling |
| NumPy | Numerical arrays and calculations used by analytics/simulation |
| Plotly | Interactive line charts, workload visualisations, and heatmap display |
| SQLite3 | Standard-library database interface for persistent local queue data |
| psutil | Local host CPU and RAM telemetry |
| pynvml / NVML | Optional supported local NVIDIA GPU telemetry |
| streamlit-autorefresh | Optional periodic application reruns |
| Pytest | Automated test runner |

No separate SQLite server is required. NVML is optional because it needs more than a Python package: compatible NVIDIA hardware, a working driver/NVML library, supported sensor interfaces, and permissions must all be present. Fan and power readings can also vary by device support.

## 3. System analysis and design

### 3.1 Architecture

```mermaid
flowchart LR
    U[User browser] --> A[app.py / Streamlit]
    A --> O[Campus Overview]
    A --> L[Live Telemetry]
    A --> J[AI Job Scheduler]
    A --> W[Workload Analytics]

    A --> T[telemetry.py]
    PS[psutil local CPU/RAM] --> T
    NV[Optional NVML local NVIDIA data] --> T
    SY[Synthetic four nodes and UPS] --> T
    T --> A

    J --> S[scheduler.py]
    S --> D[database.py]
    A --> D
    D --> DB[(data/christ_gpu.db)]

    A --> AN[Pandas / NumPy / Plotly]
    AN --> A
    A --> CSV[CSV exports]
    AR[Optional auto-refresh or manual fallback] --> A
```

The application is modular but not distributed. `app.py` coordinates presentation, while the package modules separate telemetry, scheduling, and persistence concerns. The browser does not connect directly to NVML or SQLite.

### 3.2 Module responsibilities

- **`app.py`**: defines navigation and the four views, invokes package functions, displays source labels, accepts user actions, and presents charts/downloads.
- **`cluster_dashboard/telemetry.py`**: obtains host observations, attempts optional NVML access, and supplies labelled synthetic cluster/UPS values for demonstration.
- **`cluster_dashboard/scheduler.py`**: evaluates queued jobs using priority/aging and resource feasibility, and coordinates lifecycle/allocation changes.
- **`cluster_dashboard/database.py`**: centralises SQLite access so persistence logic is not duplicated across UI code.

This separation supports unit testing of scheduling and database behaviour without requiring every test to render the Streamlit interface.

### 3.3 Representative infrastructure model

| Demo node | Role in the prototype |
|---|---|
| A100 node | Representative data-centre GPU profile |
| RTX 4090 node | Representative high-end consumer/workstation GPU profile |
| L40S node | Representative data-centre visualisation/AI GPU profile |
| RTX 3090 node | Representative workstation GPU profile |

These labels are not an inventory of CHRIST University. Their telemetry in the multi-node demo is synthetic. A local NVML reading, when available, belongs to the executing host and must not be relabelled as a remote campus measurement.

The UPS panel demonstrates state, load, and runtime concepts. All UPS values are simulated and have no safety or operational significance for a physical power system.

### 3.4 Persistence and analytics design

SQLite provides the durable local record for the AI job queue at `data/christ_gpu.db`. Persistence allows queue state to survive Streamlit reruns and ordinary local application restarts as long as the file is preserved. Database durability on a hosted filesystem is platform-dependent.

Telemetry and workload records are transformed into tabular structures for display and analysis. The first launch seeds six hours of five-minute historical telemetry so the charts and heatmap are immediately meaningful; subsequent samples extend that history while the app is running. Pandas/NumPy support numerical and tabular operations, Plotly renders trends and heatmaps, and CSV controls make displayed tabular data portable. Exporting simulated values does not convert them into observed campus data.

## 4. Methodology

### 4.1 Development approach

The implementation follows a layered sequence:

1. Create the Streamlit shell and sidebar navigation.
2. Add host telemetry through `psutil`.
3. Add optional NVML acquisition with graceful handling of missing hardware, libraries, and sensors.
4. Add a clearly labelled synthetic cluster and simulated UPS so all views remain demonstrable.
5. Implement SQLite queue persistence.
6. Implement scheduling and lifecycle operations, including simulated time advancement.
7. Add historical/workload analytics, heatmap, CSV exports, and refresh behaviour.
8. Validate persistence, resource constraints, fairness behaviour, fallback operation, and deployment limitations.

### 4.2 Telemetry methodology

At each display or refresh cycle, the telemetry layer can provide three logically different kinds of data:

1. **Measured local host data:** CPU and RAM from `psutil`.
2. **Measured optional device data:** supported NVIDIA metrics through NVML on the executing host.
3. **Synthetic demonstration data:** representative multi-node cluster and UPS values.

This distinction is a methodological requirement, not merely a UI decoration. It prevents a demo on a laptop or cloud container from being reported as evidence of actual campus utilisation. Missing NVML support should produce an honest fallback/unavailable state rather than a false zero measurement.

### 4.3 Scheduler algorithm

The scheduler uses a **priority-and-aging rank with resource feasibility checks**:

1. **Job intake:** accept a job's priority and requested GPU/VRAM resources and store it as queued work in SQLite.
2. **Candidate selection:** retrieve jobs eligible for scheduling.
3. **Aging-aware ranking:** combine the job's base priority contribution with a contribution derived from waiting time. An older waiting job therefore receives increasing consideration relative to newly arriving work.
4. **Resource discovery:** determine currently available GPU/VRAM capacity on candidate nodes.
5. **Feasibility test:** compare the ranked job's request with available resources. Both constraints must fit; an impossible allocation is not forced.
6. **Allocation:** allocate the highest-ranked feasible candidate and persist its updated job/allocation state. Infeasible jobs remain queued for a later pass.
7. **Lifecycle handling:** cancellation and completion update persistent state and release the associated simulated allocation according to the scheduler logic.
8. **Simulation:** the +5 minute action advances the demonstration timeline, enabling aging and time-dependent behaviour to be explored without waiting in real time.

The exact ranking is:

```text
base priority: High = 1, Normal = 2, Low = 3
effective_priority = base_priority - min(wait_minutes / 60, 1.5)
sort ascending by (effective_priority, submitted_at)
```

Lower scores are considered first. Waiting improves the score by one priority level per hour up to a 1.5-level cap, so an old low-priority job can overtake a new normal-priority job while a new high-priority job retains an advantage. A student may have at most two concurrent running jobs. For each candidate, the scheduler evaluates online nodes that match the requested GPU model, have enough free whole GPUs, and meet the per-GPU VRAM requirement. It chooses the eligible node with the fewest free GPUs, then the lowest VRAM capacity, then node id. This best-fit rule preserves high-VRAM nodes for requests that need them.

The essential invariant is that resource availability constrains every allocation. Priority determines consideration, not permission to exceed capacity. A resource-aware pass can consider another feasible queued job when the leading request cannot fit; aging reduces the risk of indefinite bypass. This is a heuristic fairness improvement, not a formal guarantee of equal shares, bounded latency, or optimal global utilisation.

### 4.4 Visualisation and interaction methodology

The four views separate operational summary, current measurements, scheduling decisions, and retrospective analysis. Line charts support trend interpretation; the heatmap provides a compact comparison across dimensions such as node and time; workload charts expose queue and resource patterns. CSV export supports independent checking of displayed tables.

Automatic refresh uses `streamlit-autorefresh` when installed. Manual refresh remains a functional fallback. The +5 minute control affects simulated state only, and queue lifecycle controls do not send commands to remote computers.

## 5. Implementation

### 5.1 Application structure

`app.py` is the Streamlit entry point. It configures the page, injects the visual theme, initialises the cached database resource, collects a telemetry snapshot, runs one scheduler tick, records telemetry, and renders one of four sidebar views. Shared functions create the hero header, metric cards, source disclosure, and job-allocation columns. The implementation is split so that business logic can be tested without a browser.

The UI uses a responsive metric grid and stacked columns below a wide-screen breakpoint. This prevents five KPI cards or a three-field job form from becoming unreadably narrow on a laptop or projector. Plotly figures share a consistent layout and colour palette, while Streamlit dataframes provide progress columns, CSV downloads, and detailed tables.

### 5.2 Telemetry implementation

`cluster_dashboard/telemetry.py` defines four representative node profiles and generates per-GPU synthetic readings using NumPy. The deterministic generator combines slow sinusoidal load cycles with a seeded random component in each two-second bucket. A timestamp therefore produces repeatable values, but each new refresh produces a visibly new sample. Manual refresh also forces a telemetry history row, while automatic samples are persisted at most once every 15 seconds. Node-level utilisation, VRAM use, peak temperature, fan speed, power, CPU/RAM, and UPS values are aggregated from the GPU readings.

When hybrid mode is active, `psutil` supplies local CPU and RAM values. The application attempts to import `pynvml` and initialise NVML. If available, it reads local GPU name, utilisation, memory, temperature, power, power limit, and fan speed. If the package, shared library, driver, permissions, or a particular sensor is unavailable, the exception is converted into a visible source message and the application continues with labelled synthetic telemetry. NVML is shut down after each read. Every snapshot includes a `data_source` column and a provenance banner; UPS values are always identified as simulated.

Telemetry snapshots are written to SQLite at most once every 15 seconds and pruned to the latest 12,000 rows. The seed routine creates six hours of five-minute historical samples so the initial charts and heatmap are not empty. New samples extend that history during normal use.

### 5.3 Database implementation

`cluster_dashboard/database.py` uses short-lived SQLite connections and a write transaction context manager. WAL mode and a timeout allow normal Streamlit reruns and occasional concurrent readers without keeping a global connection across threads. The schema contains:

- `jobs`: identifier, student details, project/framework, GPU model and count, minimum per-GPU VRAM, estimated duration, priority, timestamps, lifecycle status, assigned node, elapsed simulated time, and progress.
- `telemetry`: timestamped node aggregates for GPU/VRAM, temperature, power, CPU/RAM, and UPS state.

Indexes support status, student, and time-based queries. A fresh database is seeded with 15 clearly fictional demonstration jobs across queued, running, and completed states, plus historical telemetry. The reset action deletes local jobs/history and restores this known demonstration state. Jobs survive ordinary Streamlit reruns and local restarts while the database file is retained.

### 5.4 Scheduler implementation

`cluster_dashboard/scheduler.py` performs each tick inside one immediate SQLite transaction. The algorithm is:

```text
for every running job:
    elapsed += real minutes since last update + simulated minutes
    if elapsed >= estimate:
        mark COMPLETED and release its GPUs
    else:
        update progress and timestamp

compute running GPU usage by node and running jobs by student
sort QUEUED jobs by (effective_priority, submitted_at)
for each job in consideration order:
    if student already has two running jobs: skip
    consider nodes that are online, match the requested model,
        have enough free whole GPUs, and satisfy per-GPU VRAM
    choose the eligible node with the fewest free GPUs,
        then the lowest VRAM capacity, then node id
    mark job RUNNING on that node and update usage
```

The effective priority is:

```text
effective_priority = base_priority - min(wait_minutes / 60, 1.5)
```

where High = 1, Normal = 2, and Low = 3. Lower values are considered first. A job gains one priority level of aging per hour, capped at 1.5 levels, and older submission time breaks ties. This makes it possible for a sufficiently old low-priority job to overtake a newly submitted normal-priority job, while a new high-priority job still outranks a job whose aging is capped. A student may run at most two jobs concurrently, limiting one user from monopolising the cluster.

Jobs reserve whole GPUs and never span nodes. The minimum VRAM field is a feasibility requirement against the selected GPU model, not fractional VRAM allocation. Best-fit placement preserves high-VRAM nodes for larger requests when a smaller node can satisfy the job.

### 5.5 Lifecycle and simulated time

A submission is inserted as `QUEUED`, then a scheduler tick may start it immediately. Running progress advances using real wall-clock time between updates. The **+5 minute** control passes an additional simulated duration into the same tick; it does not modify the system clock. A running job that reaches its estimated duration becomes `COMPLETED` and frees its allocation. Cancellation changes `QUEUED` or `RUNNING` work to `CANCELLED`, after which a tick can reuse the capacity. These actions are database lifecycle operations and do not start or stop a real AI process.

### 5.6 Analytics and exports

The analytics view derives metrics from the SQLite job ledger with Pandas: status distribution, framework demand, median dispatch wait, completion rate, estimated GPU-hours, priority-band performance, and demand by GPU class. Plotly renders a donut, bar charts, and a node/time utilisation heatmap. CSV controls export the job ledger and loaded telemetry. Metric definitions are disclosed in the interface so that estimated workload duration is not mistaken for instrumented process runtime.

## 6. Results and validation

### 6.1 Automated tests

The test suite is run with:

```bash
.venv/bin/python -m pytest -q
```

At the time of preparation, **14 tests passed** in the clean virtual environment. The tests cover:

- high-priority ordering when capacity is constrained;
- waiting-time aging past a new normal-priority request;
- completion, progress, and capacity release after simulated time;
- a student concurrency limit of two jobs;
- cancellation of a running job and resource release;
- best-fit placement that avoids consuming an A100 for a small job;
- infeasible VRAM requests remaining queued;
- telemetry row counts, value bounds, and deterministic synthetic values;
- SQLite persistence across new database instances;
- demo reset and payload validation;
- a headless Streamlit smoke test of all four views and an end-to-end job submission.

### 6.2 Manual browser & live cloud deployment validation

A local Streamlit server and the live Streamlit Community Cloud deployment (<https://christ-gpu-observatory.streamlit.app/>) were exercised in Chromium. All four sidebar views (**Campus Overview**, **Live Telemetry**, **AI Job Scheduler**, and **Workload Analytics**) rendered without browser console errors or Streamlit exception panels. The responsive grid, tables, charts, form controls, queue tabs, and CSV export controls were verified. Because the cloud container has no NVIDIA driver, the app displayed an NVML-unavailable message (`NVML Shared Library Not Found`) while keeping host CPU/RAM (`psutil`) active alongside the labelled synthetic cluster telemetry.

![Campus Overview on Streamlit Community Cloud](docs/screenshots/campus_overview.png)

![Workload Analytics on Streamlit Community Cloud](docs/screenshots/workload_analytics.png)

No claim is made that the synthetic numbers represent campus hardware or that the scheduler improves real turnaround time. Those would require deployment on the actual cluster and a controlled comparison.

### 6.3 Functional outcomes

The implemented application demonstrates the complete requested flow: a student submits an AI/ML job, the scheduler checks resources and priority, a node is assigned, progress advances, completion releases capacity, and analytics reflect the resulting history. Telemetry and job allocation are shown as related but distinct concepts: sensor utilisation is simulated (with local host measurements where supported), while job reservations are actual persisted scheduler state.

## 7. Discussion and limitations

The project's main design strength is its explicit trust boundary. A conventional demo might draw impressive GPU charts without telling the viewer whether any value was measured. Here, the source banner, node source column, and documentation distinguish host measurements, optional NVML readings, synthetic peer nodes, and simulated UPS data. This makes the project defensible in a viva: the innovation is not claiming a real campus cluster, but building a transparent digital twin and a resource-aware scheduling simulation that can later be connected to a real telemetry source.

The priority-plus-aging approach addresses a practical weakness of static priority queues. Pure priority ordering can starve low-priority coursework indefinitely when urgent jobs keep arriving. Aging gradually improves the queue score of waiting work, while the 1.5-level cap preserves the advantage of genuinely urgent jobs. The per-student concurrency cap adds a simple fairness constraint. These rules are deterministic and explainable, which is preferable for an academic prototype to an opaque machine-learning scheduler.

Resource feasibility is treated as a hard constraint. A job cannot request more GPUs than fit on one node, cannot use a node with insufficient per-GPU VRAM, and cannot exceed the node's total GPU count. Best-fit placement avoids wasting a high-memory A100 on a request that fits an RTX node. Persisting state in SQLite allows the user to restart the Streamlit process without losing the queue, while the +5 minute control supports a repeatable demonstration.

The implementation has clear limitations:

1. **No real cluster integration.** Telemetry from peer nodes and all UPS values are simulated. The scheduler does not execute jobs or control remote machines.
2. **Refresh-based, not hard real-time.** Auto-refresh and manual reruns provide near-real-time visualisation, not guaranteed latency or deadlines.
3. **Local scheduling semantics.** The scheduler uses whole-GPU reservation and a simplified per-GPU VRAM check. It does not model MIG slices, fractional GPUs, node-local storage, network topology, thermal throttling feedback, or actual process-level memory growth.
4. **Limited fairness model.** The two-job cap and aging heuristic reduce obvious starvation but do not provide formal max-min fairness, weighted fair queuing, or a bounded waiting-time guarantee.
5. **SQLite scale.** WAL mode and short transactions are adequate for a demonstration, not for a distributed high-concurrency production scheduler. Cloud-hosted SQLite may be ephemeral.
6. **No authentication.** Any visitor to a public deployment could submit or cancel local demo jobs. A real multi-user service would need identity, authorisation, audit logging, and abuse controls.
7. **Hardware dependence.** NVML availability varies by GPU, driver, container, virtualisation layer, and operating system. Unsupported sensors may be unavailable or report zero.
8. **Estimated workload time.** The simulation uses requested duration rather than instrumented process execution, so GPU-hours and completion times are estimates of the demo model.

The application is therefore an educational operations dashboard and scheduling simulator, not a production campus control plane.

## 8. Future scope

A future version could connect to real cluster agents through a secure API, replacing synthetic peer-node values with measured telemetry. That would require authentication, encrypted transport, rate limiting, data retention rules, and an explicit consent/privacy design. A scheduler could then integrate with a workload manager such as Slurm or Kubernetes rather than only updating its own ledger.

Scheduling could be extended with multiple resource dimensions (CPU, RAM, local scratch, interconnect), fractional/MIG GPU allocations, reservations, deadlines, preemption, and fair-share quotas per department or course. A formal evaluation could compare waiting time, utilisation, starvation, and turnaround against FIFO and static-priority baselines using recorded traces. Predictive runtime estimates could be added only if their uncertainty and bias are evaluated; otherwise the current transparent heuristic is preferable.

Operational improvements could include real UPS integration through a supported protocol, thermal trend alerts, anomaly detection, node maintenance states, and role-based access. On the deployment side, PostgreSQL would provide durable multi-user storage, while a task queue would separate UI requests from scheduler execution. None of these should be claimed until implemented and tested.

## 9. Conclusion

This project implements a Python 3.11 and Streamlit dashboard for GPU cluster observability and AI job scheduling in a CHRIST University-themed scenario. It combines Pandas, NumPy, Plotly, SQLite, psutil, and optional NVML with a clearly labelled synthetic four-node cluster. The four views cover campus overview, live telemetry, job scheduling, and workload analytics. The scheduler demonstrates priority, waiting-time aging, per-student concurrency limits, GPU/VRAM feasibility, best-fit placement, persistence, cancellation, completion, and simulated time advancement.

The project meets the assignment's aim of an innovative, real-time smart application while preserving conceptual honesty. Its "real-time" element is the refresh-driven host telemetry and live queue state; its innovative element is the combination of transparent hybrid telemetry with a fair, resource-aware scheduling simulation. The application is deployable as a public Streamlit demo, but it is not presented as a real campus integration, a production scheduler, or a UPS monitoring system. The accompanying tests, source structure, and viva notes provide a reproducible basis for demonstration and evaluation.

## 10. References

1. Streamlit documentation — application model, widgets, data display, and deployment: <https://docs.streamlit.io/>
2. pandas documentation — DataFrame operations and time-series handling: <https://pandas.pydata.org/docs/>
3. NumPy documentation — arrays and numerical operations: <https://numpy.org/doc/>
4. Plotly Python documentation — interactive figures and heatmaps: <https://plotly.com/python/>
5. Python documentation — `sqlite3` and `datetime`: <https://docs.python.org/3/library/sqlite3.html>
6. psutil documentation — CPU, memory, and system sensors: <https://psutil.readthedocs.io/>
7. NVIDIA Management Library (NVML) API documentation: <https://docs.nvidia.com/deploy/nvml-api/>
8. Streamlit Community Cloud documentation: <https://docs.streamlit.io/deploy/streamlit-community-cloud>

## Appendix A: Reproduction commands

```bash
cd "caia 3 python"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
streamlit run app.py
```

The application creates `data/christ_gpu.db` on first launch. To begin from the seeded demonstration state, use the reset control in the scheduler view or remove the local database while the app is stopped.

## Appendix B: Submission checklist

- [x] Replace faculty, section, academic year, and submission-date placeholders on page 1.
- [x] Replace GitHub, deployment, and screenshot placeholders in `README.md`.
- [x] Push the folder to the student's own GitHub repository; do not commit the local `.venv` or database files.
- [x] Deploy `app.py` on Streamlit Community Cloud and test all four views.
- [ ] Submit the repository and deployed links in Google Classroom before the deadline.
- [ ] Prepare a two-minute demo flow: Overview → Live Telemetry source label → submit a job → advance time → Analytics.
- [ ] Keep the synthetic/host telemetry distinction clear during the viva.
