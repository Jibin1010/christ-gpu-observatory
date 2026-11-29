"""CHRIST Campus GPU Cluster Utilization & Real-Time AI Job Scheduler."""
from __future__ import annotations

from datetime import datetime, timezone
import html

import pandas as pd
import streamlit as st

from cluster_dashboard import charts
from cluster_dashboard.database import Database
from cluster_dashboard.scheduler import (
    FRAMEWORKS,
    PRIORITY_LABELS,
    GPUScheduler,
    validate_job,
)
from cluster_dashboard.telemetry import collect_cluster_snapshot

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:  # Manual refresh remains available when the optional package is absent.
    st_autorefresh = None

UTC = timezone.utc

st.set_page_config(
    page_title="CHRIST GPU Observatory",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { --maroon:#8A1538; --navy:#172554; --teal:#0F766E; --ink:#20283B; --muted:#667085; }
    html, body, [class*="css"] { font-family:'DM Sans', sans-serif; }
    .stApp { background:
        radial-gradient(circle at 92% 2%, rgba(138,21,56,.08), transparent 25rem),
        radial-gradient(circle at 45% 110%, rgba(15,118,110,.06), transparent 32rem),
        #F7F8FC; }
    .block-container { max-width:1480px; padding-top:1.5rem; padding-bottom:3rem; }
    [data-testid="stSidebar"] { background:#10182D; border-right:1px solid rgba(255,255,255,.08);
        width:300px !important; min-width:300px !important; max-width:300px !important; }
    [data-testid="stSidebarContent"] { padding-left:.25rem; padding-right:.25rem; }
    [data-testid="stSidebar"] * { color:#E8ECF5; }
    [data-testid="stSidebar"] .stRadio label { padding:.25rem 0; }
    [data-testid="stSidebar"] [data-baseweb="radio"] div[aria-checked="true"] { color:#F7D774 !important; }
    [data-testid="stSidebar"] hr { border-color:rgba(255,255,255,.12); }
    [data-testid="stSidebar"] .stButton button {
        min-height:2.75rem; padding:.55rem 1rem; border-radius:11px; font-weight:700;
        color:#FFFFFF !important; border:1px solid rgba(247,215,116,.32);
        background:linear-gradient(135deg,#A61B46 0%,#8A1538 58%,#64102C 100%);
        box-shadow:0 7px 20px rgba(76,10,34,.32), inset 0 1px 0 rgba(255,255,255,.13);
        transition:transform .18s ease, box-shadow .18s ease, border-color .18s ease;
    }
    [data-testid="stSidebar"] .stButton button:hover {
        color:#FFFFFF !important; border-color:#F7D774;
        box-shadow:0 11px 26px rgba(76,10,34,.42), inset 0 1px 0 rgba(255,255,255,.18);
        transform:translateY(-1px);
    }
    [data-testid="stSidebar"] .stButton button:active { transform:translateY(0) scale(.985); }
    [data-testid="stSidebar"] .stButton button:focus-visible {
        outline:2px solid #F7D774; outline-offset:2px;
    }
    [data-testid="stSidebar"] .stButton button [data-testid="stIconMaterial"] {
        color:#F7D774 !important; transition:transform .35s ease;
    }
    [data-testid="stSidebar"] .stButton button:hover [data-testid="stIconMaterial"] {
        transform:rotate(180deg);
    }
    .refresh-state { display:flex; align-items:center; gap:.42rem; color:#9EABC5;
        font-size:.66rem; letter-spacing:.04em; margin:.55rem 0 .15rem; }
    .refresh-dot { width:6px; height:6px; border-radius:50%; background:#52D6B2;
        box-shadow:0 0 0 3px rgba(82,214,178,.12); }
    .refresh-dot.manual { background:#F7D774; box-shadow:0 0 0 3px rgba(247,215,116,.12); }
    .brand { display:flex; align-items:center; gap:.8rem; margin:.25rem 0 1.1rem; }
    .brand-mark { width:44px; height:44px; display:grid; place-items:center; border-radius:13px;
        background:linear-gradient(145deg,#A61B46,#64102C); color:white; font:700 22px 'Space Grotesk';
        box-shadow:0 8px 24px rgba(138,21,56,.35); }
    .brand-name { font:700 1rem 'Space Grotesk'; letter-spacing:.01em; line-height:1.15; }
    .brand-sub { color:#9EABC5 !important; font-size:.68rem; letter-spacing:.13em; margin-top:.22rem; }
    .hero { position:relative; overflow:hidden; padding:1.7rem 1.9rem; margin-bottom:1.15rem;
        border-radius:20px; color:white; background:linear-gradient(112deg,#111C38 0%,#172554 55%,#4C1730 100%);
        box-shadow:0 16px 38px rgba(23,37,84,.17); }
    .hero:after { content:''; position:absolute; width:260px; height:260px; right:-65px; top:-130px;
        border-radius:50%; border:42px solid rgba(255,255,255,.055); }
    .eyebrow { font-size:.68rem; font-weight:700; letter-spacing:.17em; color:#F7D774; margin-bottom:.55rem; }
    .hero h1 { font:700 clamp(1.55rem,2.5vw,2.35rem) 'Space Grotesk'; line-height:1.08; margin:0; color:white; }
    .hero p { max-width:720px; color:#C9D2E5; margin:.65rem 0 0; font-size:.9rem; line-height:1.55; }
    .hero-tags { display:flex; flex-wrap:wrap; gap:.4rem; margin-top:1rem; }
    .pill { border:1px solid rgba(255,255,255,.16); background:rgba(255,255,255,.07); border-radius:999px;
        padding:.25rem .65rem; font-size:.68rem; color:#E8ECF5; }
    .pill.live { border-color:rgba(82,214,178,.4); background:rgba(15,118,110,.22); color:#A7F3D0; }
    .metric-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(145px,1fr)); gap:.7rem; margin:.25rem 0 1rem; }
    .metric-card { background:rgba(255,255,255,.92); border:1px solid #E7E9EF; border-radius:16px;
        padding:.9rem .85rem; min-height:118px; min-width:0; box-shadow:0 5px 18px rgba(23,37,84,.045); }
    .metric-label { color:#667085; font-size:.61rem; font-weight:700; letter-spacing:.035em;
        text-transform:uppercase; line-height:1.35; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .metric-value { color:#172554; font:700 1.45rem 'Space Grotesk'; line-height:1.3; margin-top:.3rem;
        white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .metric-note { color:#7A8499; font-size:.68rem; margin-top:.14rem; line-height:1.35; }
    .section-title { font:700 1.12rem 'Space Grotesk'; color:#172554; margin:.65rem 0 .15rem; }
    .section-sub { color:#667085; font-size:.8rem; margin-bottom:.8rem; }
    .source-banner { border-left:4px solid #0F766E; background:#ECF8F5; border-radius:9px;
        padding:.65rem .8rem; color:#115E59; font-size:.77rem; line-height:1.45; margin:.4rem 0 .9rem; }
    .source-banner.warn { border-left-color:#D97706; background:#FFFBEB; color:#92400E; }
    .job-card { background:white; border:1px solid #E7E9EF; border-radius:13px; padding:.75rem .9rem; margin:.45rem 0; }
    .job-id { color:#8A1538; font:700 .7rem 'Space Grotesk'; letter-spacing:.06em; }
    .job-title { color:#20283B; font-weight:700; font-size:.88rem; margin:.16rem 0; }
    .job-meta { color:#667085; font-size:.73rem; }
    .alert { border-radius:10px; padding:.6rem .75rem; margin:.35rem 0; font-size:.79rem;
        background:#FFF7E6; border:1px solid #F6D48C; color:#7C4A03; }
    .alert.critical { background:#FFF0F3; border-color:#F4B8C5; color:#881337; }
    .empty-state { background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:12px; padding:1rem;
        color:#64748B; text-align:center; font-size:.82rem; }
    div[data-testid="stDataFrame"] { border:1px solid #E7E9EF; border-radius:12px; overflow:hidden; }
    .stTabs [data-baseweb="tab-list"] { gap:.25rem; }
    .stTabs [data-baseweb="tab"] { font-weight:600; font-size:.84rem; }
    .footer-note { margin-top:2rem; padding-top:1rem; border-top:1px solid #E4E7EE; color:#8A94A6;
        font-size:.7rem; display:flex; justify-content:space-between; gap:1rem; }
    @media (max-width: 1100px) {
        [data-testid="stHorizontalBlock"] { flex-wrap:wrap !important; gap:.75rem !important; }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex:1 1 100% !important; width:100% !important; min-width:100% !important;
        }
    }
    @media (max-width: 760px) { .hero { padding:1.25rem; } .hero p { font-size:.82rem; } .metric-card { min-height:98px; } }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_database() -> Database:
    database = Database()
    database.initialise()
    return database


@st.cache_data(ttl=5, show_spinner=False)
def load_snapshot(use_host: bool, use_nvml: bool):
    return collect_cluster_snapshot(use_host_metrics=use_host, use_nvml=use_nvml)


def flash(message: str, kind: str = "success") -> None:
    st.session_state.setdefault("flashes", []).append((kind, message))


def show_flashes() -> None:
    for kind, message in st.session_state.pop("flashes", []):
        getattr(st, kind)(message)


def metric_grid(items: list[tuple[str, str, str]]) -> None:
    cards = "".join(
        f'<div class="metric-card"><div class="metric-label">{html.escape(str(label))}</div>'
        f'<div class="metric-value">{html.escape(str(value))}</div>'
        f'<div class="metric-note">{html.escape(str(note))}</div></div>'
        for label, value, note in items
    )
    st.markdown(f'<div class="metric-grid">{cards}</div>', unsafe_allow_html=True)


def hero(title: str, subtitle: str, tags: list[str]) -> None:
    pill_markup = "".join(
        f'<span class="pill{" live" if index == 0 else ""}">{tag}</span>'
        for index, tag in enumerate(tags)
    )
    st.markdown(
        f'<div class="hero"><div class="eyebrow">CHRIST UNIVERSITY · GPU OBSERVATORY</div>'
        f"<h1>{title}</h1><p>{subtitle}</p><div class='hero-tags'>{pill_markup}</div></div>",
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


def source_banner(info: dict) -> None:
    is_live = info.get("host_live") or info.get("nvml_live")
    css = "" if is_live else " warn"
    message = html.escape(str(info.get("message", "Synthetic cluster demonstration")).rstrip("."))
    ups_message = html.escape(str(info.get("ups_message", "")).rstrip("."))
    st.markdown(
        f'<div class="source-banner{css}"><strong>Telemetry provenance:</strong> '
        f'{message}. {ups_message}.</div>',
        unsafe_allow_html=True,
    )


def add_allocation_columns(nodes: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
    result = nodes.copy()
    running = jobs[jobs["status"] == "RUNNING"] if not jobs.empty else jobs
    allocation = (
        running.groupby("node_id")["gpu_count"].sum().to_dict()
        if not running.empty
        else {}
    )
    result["allocated_gpus"] = result["node_id"].map(allocation).fillna(0).astype(int)
    result["free_gpus"] = result["gpu_count"] - result["allocated_gpus"]
    result["allocation_pct"] = (result["allocated_gpus"] / result["gpu_count"] * 100).round(0)
    return result


def dataframe_height(rows: int, row_height: int = 35, minimum: int = 120) -> int:
    return max(minimum, min(480, rows * row_height + 40))


database = get_database()
scheduler = GPUScheduler(database)

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-mark">◈</div><div>'
        '<div class="brand-name">CHRIST GPU<br>Observatory</div>'
        '<div class="brand-sub">CAMPUS AI INFRASTRUCTURE</div></div></div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Workspace",
        ("Campus Overview", "Live Telemetry", "AI Job Scheduler", "Workload Analytics"),
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("TELEMETRY SOURCE")
    mode = st.radio(
        "Telemetry source",
        ("Hybrid demo", "Synthetic only"),
        label_visibility="collapsed",
        help="Hybrid reads local CPU/RAM and NVIDIA GPUs when available. Peer nodes and UPS values remain simulated.",
    )
    auto_refresh = st.toggle("Auto-refresh", value=True)
    refresh_seconds = st.select_slider("Refresh interval", options=(5, 10, 15, 30), value=10, format_func=lambda value: f"{value}s")
    if st.button(
        "Refresh telemetry",
        icon=":material/refresh:",
        width="stretch",
        type="primary",
        help="Fetch a new snapshot now and bypass the 5-second telemetry cache.",
    ):
        load_snapshot.clear()
        st.session_state["_manual_refresh_toast"] = True
        st.session_state["_force_telemetry_record"] = True
        st.rerun()
    if auto_refresh:
        st.markdown(
            f'<div class="refresh-state"><span class="refresh-dot"></span>'
            f'AUTO · UPDATES EVERY {refresh_seconds}s</div>',
            unsafe_allow_html=True,
        )
        if st_autorefresh is not None:
            st_autorefresh(interval=refresh_seconds * 1000, key=f"cluster_refresh_{refresh_seconds}")
        else:
            st.caption("Install `streamlit-autorefresh` for automatic updates.")
    else:
        st.markdown(
            '<div class="refresh-state"><span class="refresh-dot manual"></span>'
            "MANUAL MODE · REFRESH TO UPDATE</div>",
            unsafe_allow_html=True,
        )
    st.divider()
    st.caption("JIBIN JIJO · 2647261")
    st.caption("CAIA · CHRIST University")

use_host = mode == "Hybrid demo"
nodes, gpus, info = load_snapshot(use_host, use_host)
tick_result = scheduler.tick(nodes)
force_telemetry_record = st.session_state.pop("_force_telemetry_record", False)
database.record_telemetry(nodes, minimum_interval_s=0 if force_telemetry_record else 15)
jobs = database.list_jobs()
nodes = add_allocation_columns(nodes, jobs)
history = database.load_telemetry(hours=6)

st.markdown(
    f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:.5rem;'
    f'color:#667085;font-size:.72rem"><span>◈ GPU OBSERVATORY / {page.upper()}</span>'
    f'<span>Last sample · {datetime.fromisoformat(info["generated_at"]):%d %b %Y, %H:%M:%S} UTC</span></div>',
    unsafe_allow_html=True,
)
show_flashes()
if st.session_state.pop("_manual_refresh_toast", False):
    st.toast("Telemetry refreshed with a new snapshot.", icon=":material/check_circle:")


def render_overview() -> None:
    hero(
        "Campus GPU cluster, at a glance.",
        "A real-time operational view of shared AI infrastructure — GPU pressure, memory, thermal health, UPS state and student job demand in one place.",
        ["LIVE OPERATIONS", f"{len(nodes)} NODES", f"{int(nodes['gpu_count'].sum())} GPUs", "SQLITE JOB LEDGER"],
    )
    source_banner(info)

    total_gpus = int(nodes["gpu_count"].sum())
    allocated_gpus = int(nodes["allocated_gpus"].sum())
    queue_length = int((jobs["status"] == "QUEUED").sum()) if not jobs.empty else 0
    running_count = int((jobs["status"] == "RUNNING").sum()) if not jobs.empty else 0
    weighted_util = (nodes["gpu_util"] * nodes["gpu_count"]).sum() / max(total_gpus, 1)
    battery_nodes = nodes[nodes["ups_status"] == "On Battery"]["node_name"].tolist()

    ups_label = "On battery" if battery_nodes else "Utility power"
    metric_grid(
        [
            ("GPU utilisation", f"{weighted_util:.0f}%", "weighted across all GPUs"),
            ("GPU allocation", f"{allocated_gpus}/{total_gpus}", "reserved by running jobs"),
            ("Waiting jobs", str(queue_length), f"{running_count} jobs running"),
            ("Peak GPU temp", f"{nodes['gpu_temp_c'].max():.0f}°C", "hottest sensor"),
            ("UPS status", ups_label, "simulated power telemetry"),
        ]
    )

    left, right = st.columns([0.9, 2.1], gap="large")
    with left:
        st.plotly_chart(charts.utilisation_gauge(weighted_util), width="stretch", config={"displayModeBar": False})
    with right:
        st.plotly_chart(charts.node_overview(nodes), width="stretch", config={"displayModeBar": False})

    section("Node health & capacity", "Live sensor aggregates alongside actual scheduler reservations.")
    node_table = nodes[
        ["node_name", "gpu_model", "data_source", "gpu_util", "vram_used_gb", "vram_total_gb",
         "gpu_temp_c", "power_w", "allocated_gpus", "gpu_count", "allocation_pct", "ups_status"]
    ].rename(
        columns={
            "node_name": "Node", "gpu_model": "GPU model", "data_source": "Source",
            "gpu_util": "GPU util", "vram_used_gb": "VRAM used", "vram_total_gb": "VRAM total",
            "gpu_temp_c": "Temp °C", "power_w": "Power W", "allocated_gpus": "Allocated",
            "gpu_count": "Total", "allocation_pct": "Scheduler allocation", "ups_status": "UPS",
        }
    )
    st.dataframe(
        node_table,
        width="stretch",
        hide_index=True,
        height=dataframe_height(len(node_table), 38),
        column_config={
            "GPU util": st.column_config.ProgressColumn("GPU util", min_value=0, max_value=100, format="%.0f%%"),
            "Scheduler allocation": st.column_config.ProgressColumn("Scheduler allocation", min_value=0, max_value=100, format="%.0f%%"),
            "VRAM used": st.column_config.NumberColumn("VRAM used", format="%.1f GB"),
            "VRAM total": st.column_config.NumberColumn("VRAM total", format="%.0f GB"),
            "Temp °C": st.column_config.NumberColumn("Temp °C", format="%.1f °C"),
            "Power W": st.column_config.NumberColumn("Power W", format="%.0f W"),
            "Allocated": st.column_config.NumberColumn("Allocated", format="%d GPU"),
            "Total": st.column_config.NumberColumn("Total", format="%d GPU"),
        },
    )

    st.write("")
    active_column, alert_column = st.columns([1.6, 1], gap="large")
    with active_column:
        section("Running AI workloads")
        active = jobs[jobs["status"] == "RUNNING"].copy() if not jobs.empty else pd.DataFrame()
        if active.empty:
            st.markdown('<div class="empty-state">No jobs are currently running.</div>', unsafe_allow_html=True)
        else:
            active["progress_pct"] = active["progress"] / 100
            active["GPU request"] = active["gpu_count"].astype(str) + " × " + active["gpu_model"]
            active = active.sort_values("progress", ascending=False)
            st.dataframe(
                active[["job_id", "project_title", "student_name", "node_id", "GPU request", "progress_pct", "estimated_minutes"]],
                width="stretch",
                hide_index=True,
                height=dataframe_height(len(active), 38),
                column_config={
                    "job_id": "Job ID", "project_title": "Project", "student_name": "Student",
                    "node_id": "Node", "progress_pct": st.column_config.ProgressColumn(
                        "Progress", min_value=0.0, max_value=1.0, format="percent"
                    ),
                    "estimated_minutes": st.column_config.NumberColumn("Est. min", format="%.0f min"),
                },
            )
    with alert_column:
        section("Operational signals")
        alerts = []
        for _, node in nodes.iterrows():
            if node["gpu_temp_c"] >= 85:
                alerts.append(("critical", f"{node['node_name']} is running hot at {node['gpu_temp_c']:.0f}°C."))
            elif node["gpu_temp_c"] >= 78:
                alerts.append(("warning", f"{node['node_name']} temperature is elevated ({node['gpu_temp_c']:.0f}°C)."))
            if node["ups_status"] == "On Battery":
                alerts.append(("critical", f"{node['node_name']} UPS is on battery; runtime {node['ups_runtime_min']} min."))
        if queue_length >= 4:
            alerts.append(("warning", f"{queue_length} jobs are waiting for capacity."))
        if not alerts:
            st.markdown('<div class="alert">All monitored nodes are within nominal operating thresholds.</div>', unsafe_allow_html=True)
        for level, message in alerts[:6]:
            css = " critical" if level == "critical" else ""
            st.markdown(f'<div class="alert{css}">{message}</div>', unsafe_allow_html=True)
        st.caption("Thresholds: warning ≥ 78°C, critical ≥ 85°C. UPS data is simulated.")


def render_live_telemetry() -> None:
    hero(
        "Hardware telemetry, without the guesswork.",
        "Inspect GPU, VRAM, thermal, power, system and power-backup signals for every node. Local host data is live where available; synthetic peer-node data keeps the digital twin demonstrable.",
        ["SENSOR STREAM", "psutil", "NVML-READY", "6H HISTORY"],
    )
    source_banner(info)

    node_options = nodes["node_id"].tolist()
    selected_id = st.selectbox(
        "Select a node",
        node_options,
        format_func=lambda value: f"{nodes.loc[nodes['node_id'] == value, 'node_name'].iloc[0]} · {value}",
    )
    node = nodes.loc[nodes["node_id"] == selected_id].iloc[0]
    selected_gpus = gpus[gpus["node_id"] == selected_id].copy()
    node_history = history[history["node_id"] == selected_id].copy() if not history.empty else history

    metric_grid(
        [
            ("GPU utilisation", f"{node['gpu_util']:.0f}%", node["gpu_model"]),
            ("VRAM", f"{node['vram_used_gb']:.0f} GB", f"of {node['vram_total_gb']:.0f} GB total"),
            ("GPU temperature", f"{node['gpu_temp_c']:.0f}°C", f"fan {node['fan_speed_pct']:.0f}%"),
            ("GPU power", f"{node['power_w']:.0f} W", f"limit {node['power_limit_w']:.0f} W"),
            ("CPU / RAM", f"{node['cpu_util']:.0f}% / {node['ram_util']:.0f}%", f"{node['ram_used_gb']:.0f} of {node['ram_total_gb']:.0f} GB RAM"),
            ("UPS", node["ups_status"], f"{node['ups_load_pct']:.0f}% load · {node['ups_runtime_min']} min"),
        ]
    )

    history_tab, sensors_tab, data_tab = st.tabs(["Telemetry history", "Per-GPU sensors", "Raw data & export"])
    with history_tab:
        if node_history.empty:
            st.info("No history has been recorded for this node yet. Keep auto-refresh enabled or click Refresh telemetry.")
        else:
            st.plotly_chart(charts.history_chart(node_history, node["node_name"]), width="stretch", config={"displayModeBar": False})
            st.caption(f"{len(node_history)} samples in the last 6 hours · timestamps in UTC")
    with sensors_tab:
        left, right = st.columns([1.1, 1], gap="large")
        with left:
            st.plotly_chart(charts.gpu_breakdown(selected_gpus), width="stretch", config={"displayModeBar": False})
        with right:
            sensor_table = selected_gpus[
                ["gpu_index", "utilization_pct", "vram_used_gb", "vram_total_gb", "temperature_c", "power_w", "fan_speed_pct"]
            ].copy()
            sensor_table["gpu_index"] = "GPU " + sensor_table["gpu_index"].astype(str)
            sensor_table = sensor_table.rename(
                columns={
                    "gpu_index": "Device", "utilization_pct": "Util %", "vram_used_gb": "VRAM GB",
                    "vram_total_gb": "Total GB", "temperature_c": "Temp °C", "power_w": "Power W",
                    "fan_speed_pct": "Fan %",
                }
            )
            st.dataframe(sensor_table, width="stretch", hide_index=True, height=dataframe_height(len(sensor_table), 38))
        st.caption(f"Source: {node['data_source']}. UPS readings are simulated and are not read from a physical UPS device.")
    with data_tab:
        st.dataframe(selected_gpus, width="stretch", hide_index=True, height=230)
        st.download_button(
            "Download this node's history (CSV)",
            data=node_history.to_csv(index=False).encode("utf-8") if not node_history.empty else b"",
            file_name=f"{selected_id}_telemetry.csv",
            mime="text/csv",
            disabled=node_history.empty,
        )


def render_scheduler() -> None:
    hero(
        "Fair access to scarce AI compute.",
        "Submit an AI/ML workload to the campus GPU queue. The scheduler honours model and VRAM requirements, limits each student to two concurrent jobs, and ages waiting work to reduce starvation.",
        ["RESOURCE-AWARE", "PRIORITY + AGING", "SQLITE PERSISTENT", "LIVE QUEUE"],
    )

    queue_count = int((jobs["status"] == "QUEUED").sum()) if not jobs.empty else 0
    running_count = int((jobs["status"] == "RUNNING").sum()) if not jobs.empty else 0
    free_gpus = int(nodes["free_gpus"].sum())
    ranked = scheduler.ranked_queue(jobs)
    average_wait = float(ranked["wait_minutes"].mean()) if not ranked.empty else 0.0

    completed_count = int((jobs["status"] == "COMPLETED").sum()) if not jobs.empty else 0
    metric_grid(
        [
            ("In queue", str(queue_count), "awaiting GPU capacity"),
            ("Running", str(running_count), "active AI workloads"),
            ("Free GPUs", f"{free_gpus}/{int(nodes['gpu_count'].sum())}", "available for dispatch"),
            ("Average wait", f"{average_wait:.0f} min", "current queued jobs"),
            ("Completed", str(completed_count), "in the job ledger"),
        ]
    )

    form_column, policy_column = st.columns([1.7, 1], gap="large")
    with form_column:
        section("Submit an AI/ML job", "Requests are queued immediately; allocation depends on live capacity.")
        with st.form("job_submission", clear_on_submit=False):
            name_col, register_col = st.columns(2)
            student_name = name_col.text_input("Student name", value="Jibin Jijo", max_chars=60)
            register_number = register_col.text_input("Register number", value="2647261", max_chars=20)
            project_title = st.text_input(
                "Project title", placeholder="e.g. Campus waste classification with EfficientNet", max_chars=100
            )
            model_col, framework_col = st.columns(2)
            gpu_models = ["Any"] + sorted(nodes["gpu_model"].unique().tolist())
            gpu_model = model_col.selectbox("Requested GPU model", gpu_models, help="Choose 'Any' to let the scheduler select the best-fit node.")
            framework = framework_col.selectbox("Framework", FRAMEWORKS)
            resource_col, count_col, duration_col = st.columns(3)
            min_vram = resource_col.number_input("Min VRAM per GPU (GB)", min_value=1.0, max_value=80.0, value=16.0, step=4.0)
            gpu_count = count_col.number_input("GPU count", min_value=1, max_value=4, value=1, step=1)
            estimated_minutes = duration_col.number_input("Estimated runtime (min)", min_value=1.0, max_value=240.0, value=30.0, step=5.0)
            priority_label = st.selectbox("Priority", list(PRIORITY_LABELS.values()), index=1)
            priority = next(key for key, value in PRIORITY_LABELS.items() if value == priority_label)
            submitted = st.form_submit_button("Submit to GPU queue →", width="stretch", type="primary")

        if submitted:
            payload = {
                "student_name": student_name,
                "register_number": register_number,
                "project_title": project_title,
                "framework": framework,
                "gpu_model": gpu_model,
                "gpu_count": gpu_count,
                "min_vram_gb": min_vram,
                "estimated_minutes": estimated_minutes,
                "priority": priority,
            }
            errors = validate_job(payload)
            if errors:
                for error in errors:
                    st.error(error)
            else:
                job_id = database.add_job(payload)
                scheduler.tick(nodes)
                flash(f"{job_id} was added to the GPU queue.")
                st.rerun()

    with policy_column:
        section("Scheduling policy")
        st.markdown(
            """
            <div class="job-card">
              <div class="job-id">ALLOCATION ORDER</div>
              <div class="job-title">Priority first, aging second</div>
              <div class="job-meta">High = 1, Normal = 2, Low = 3. Every hour of waiting improves effective priority by one level, capped at 1.5 levels. Older submissions win ties.</div>
            </div>
            <div class="job-card">
              <div class="job-id">HARD CONSTRAINTS</div>
              <div class="job-title">A job never spans nodes</div>
              <div class="job-meta">The request must fit on one online node with enough free GPUs and sufficient per-GPU VRAM. Whole GPUs are reserved. A maximum of two jobs per register number may run concurrently.</div>
            </div>
            <div class="job-card">
              <div class="job-id">BEST-FIT PLACEMENT</div>
              <div class="job-title">Protect large GPU blocks</div>
              <div class="job-meta">The smallest eligible node is selected first, preserving A100 capacity for larger future requests.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("This is a simulation. No code is executed and no physical GPU is controlled.")

    st.divider()
    action_left, action_middle, action_right, _ = st.columns([1, 1, 1, 1.5])
    if action_left.button("Advance lab time +5 min", width="stretch"):
        result = scheduler.tick(nodes, simulated_minutes=5)
        message = f"Simulation advanced by 5 minutes. {len(result['completed'])} completed, {len(result['started'])} dispatched."
        flash(message)
        st.rerun()
    if action_middle.button("Dispatch now", width="stretch"):
        result = scheduler.tick(nodes)
        flash(f"Dispatch complete. {len(result['started'])} job(s) started.")
        st.rerun()
    if action_right.button("Refresh queue", width="stretch"):
        st.rerun()

    section("Live scheduling queue", "Positions reflect effective priority and are recalculated on every scheduler tick.")
    queue_tab, running_tab, history_tab, capacity_tab = st.tabs(
        [f"Queued · {queue_count}", f"Running · {running_count}", "History", "Node capacity"]
    )
    with queue_tab:
        if ranked.empty:
            st.markdown('<div class="empty-state">The queue is clear. Submit a job or advance the simulation.</div>', unsafe_allow_html=True)
        else:
            queue_view = ranked.copy()
            queue_view["Priority"] = queue_view["priority"].map(PRIORITY_LABELS)
            queue_view["GPU request"] = queue_view["gpu_count"].astype(str) + " × " + queue_view["gpu_model"]
            queue_view["VRAM"] = queue_view["min_vram_gb"].astype(str) + " GB / GPU"
            queue_view["Waiting"] = queue_view["wait_minutes"].round(0).astype(int)
            st.dataframe(
                queue_view[["queue_position", "job_id", "project_title", "student_name", "Priority", "GPU request", "VRAM", "Waiting", "framework"]],
                width="stretch",
                hide_index=True,
                height=dataframe_height(len(queue_view), 38),
                column_config={
                    "queue_position": st.column_config.NumberColumn("#", format="%d"),
                    "job_id": "Job ID", "project_title": "Project", "student_name": "Student",
                    "Waiting": st.column_config.NumberColumn("Waiting", format="%d min"),
                    "framework": "Framework",
                },
            )
            st.caption("Effective priority includes waiting-time aging. This is the scheduler's consideration order; a request that does not fit may be skipped.")
    with running_tab:
        active = jobs[jobs["status"] == "RUNNING"].copy() if not jobs.empty else pd.DataFrame()
        if active.empty:
            st.markdown('<div class="empty-state">No workloads are running.</div>', unsafe_allow_html=True)
        else:
            active["progress_pct"] = active["progress"] / 100
            active["GPU request"] = active["gpu_count"].astype(str) + " × " + active["gpu_model"]
            st.dataframe(
                active[["job_id", "project_title", "student_name", "node_id", "GPU request", "progress_pct", "elapsed_minutes", "estimated_minutes"]],
                width="stretch",
                hide_index=True,
                height=dataframe_height(len(active), 38),
                column_config={
                    "job_id": "Job ID", "project_title": "Project", "student_name": "Student",
                    "node_id": "Node", "progress_pct": st.column_config.ProgressColumn(
                        "Progress", min_value=0.0, max_value=1.0, format="percent"
                    ),
                    "elapsed_minutes": st.column_config.NumberColumn("Elapsed", format="%.1f min"),
                    "estimated_minutes": st.column_config.NumberColumn("Estimate", format="%.0f min"),
                },
            )
    with history_tab:
        historical = jobs[jobs["status"].isin(["COMPLETED", "CANCELLED"])].copy() if not jobs.empty else pd.DataFrame()
        if historical.empty:
            st.markdown('<div class="empty-state">No completed or cancelled jobs yet.</div>', unsafe_allow_html=True)
        else:
            historical = historical.sort_values("submitted_at", ascending=False)
            st.dataframe(
                historical[["job_id", "project_title", "student_name", "node_id", "status", "submitted_at", "completed_at"]],
                width="stretch",
                hide_index=True,
                height=dataframe_height(min(len(historical), 12), 38),
                column_config={"job_id": "Job ID", "project_title": "Project", "student_name": "Student", "node_id": "Node", "status": "Status", "submitted_at": "Submitted (UTC)", "completed_at": "Finished (UTC)"},
            )
    with capacity_tab:
        capacity = nodes[["node_name", "gpu_model", "allocated_gpus", "gpu_count", "free_gpus", "vram_per_gpu_gb"]].copy()
        capacity["Reserved"] = capacity["allocated_gpus"] / capacity["gpu_count"]
        st.dataframe(
            capacity[["node_name", "gpu_model", "allocated_gpus", "gpu_count", "free_gpus", "vram_per_gpu_gb", "Reserved"]],
            width="stretch",
            hide_index=True,
            column_config={
                "node_name": "Node", "gpu_model": "GPU model", "allocated_gpus": "Reserved GPUs",
                "gpu_count": "Total GPUs", "free_gpus": "Free GPUs", "vram_per_gpu_gb": "VRAM / GPU",
                "Reserved": st.column_config.ProgressColumn("Reserved", min_value=0.0, max_value=1.0, format="percent"),
            },
        )
        st.caption("Scheduler reservations are real database state. GPU utilisation on the overview is independently simulated sensor telemetry.")

    with st.expander("Manage a queued or running job"):
        active_jobs = jobs[jobs["status"].isin(["QUEUED", "RUNNING"])].copy() if not jobs.empty else pd.DataFrame()
        if active_jobs.empty:
            st.caption("There are no active jobs to cancel.")
        else:
            active_jobs = active_jobs.sort_values("submitted_at", ascending=False)
            labels = {
                row["job_id"]: f"{row['job_id']} · {row['project_title']} · {row['status']}"
                for _, row in active_jobs.iterrows()
            }
            with st.form("cancel_job_form"):
                selected_job = st.selectbox("Select job", list(labels), format_func=labels.get)
                confirm = st.checkbox("I understand this cancellation cannot be undone.")
                if st.form_submit_button("Cancel selected job") and confirm:
                    previous = database.cancel_job(selected_job)
                    scheduler.tick(nodes)
                    if previous:
                        flash(f"{selected_job} ({previous}) was cancelled; its GPU reservation was released.", "warning")
                        st.rerun()
                    else:
                        st.error("That job is no longer cancellable.")

    with st.expander("Demonstration controls"):
        st.caption("Reset restores the fictional demo jobs and six hours of synthetic telemetry. This deletes all current local jobs and history.")
        reset_confirmed = st.checkbox("I understand that resetting deletes local job and telemetry data.", key="reset_confirm")
        if st.button("Reset demonstration data", disabled=not reset_confirmed):
            database.reset_demo()
            load_snapshot.clear()
            flash("Demonstration jobs and telemetry were reset.")
            st.rerun()


def render_analytics() -> None:
    hero(
        "From queue noise to operational insight.",
        "Explore workload mix, turnaround time, node demand and utilisation history. The analytics layer reads the same SQLite ledger used by the live scheduler, not a disconnected spreadsheet.",
        ["WORKLOAD ANALYTICS", "PANDAS", "PLOTLY", "CSV EXPORT"],
    )
    source_banner(info)

    analytics_jobs = jobs.copy()
    completed = analytics_jobs[analytics_jobs["status"] == "COMPLETED"].copy() if not analytics_jobs.empty else pd.DataFrame()
    started = analytics_jobs[analytics_jobs["started_at"].notna()].copy() if not analytics_jobs.empty else pd.DataFrame()
    if not started.empty:
        started["submitted_dt"] = pd.to_datetime(started["submitted_at"], utc=True, errors="coerce")
        started["started_dt"] = pd.to_datetime(started["started_at"], utc=True, errors="coerce")
        started["wait_minutes"] = (started["started_dt"] - started["submitted_dt"]).dt.total_seconds() / 60
        median_wait = max(0.0, float(started["wait_minutes"].median()))
    else:
        median_wait = 0.0
    gpu_hours = float((completed["gpu_count"] * completed["estimated_minutes"]).sum() / 60) if not completed.empty else 0.0
    completion_rate = len(completed) / len(analytics_jobs) * 100 if not analytics_jobs.empty else 0.0

    metric_grid(
        [
            ("Jobs observed", str(len(analytics_jobs)), "all statuses in ledger"),
            ("Median dispatch wait", f"{median_wait:.0f} min", "submission → start"),
            ("Completed", str(len(completed)), f"{completion_rate:.0f}% of all jobs"),
            ("GPU-hours delivered", f"{gpu_hours:.1f}", "completed workload estimate"),
            ("Mean cluster util", f"{nodes['gpu_util'].mean():.0f}%", "current sensor snapshot"),
        ]
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.plotly_chart(charts.status_donut(analytics_jobs), width="stretch", config={"displayModeBar": False})
    with right:
        st.plotly_chart(charts.framework_chart(analytics_jobs), width="stretch", config={"displayModeBar": False})

    section("Utilisation over time", "Seeded historical samples make trends visible immediately; new samples are appended at most every 15 seconds.")
    if history.empty:
        st.info("Telemetry history is not available yet.")
    else:
        st.plotly_chart(charts.telemetry_heatmap(history), width="stretch", config={"displayModeBar": False})

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        section("Priority-band performance")
        if started.empty:
            st.markdown('<div class="empty-state">No dispatched jobs are available for wait-time analysis.</div>', unsafe_allow_html=True)
        else:
            priority_stats = (
                started.groupby("priority")
                .agg(Jobs=("job_id", "count"), Median_wait_min=("wait_minutes", "median"), Avg_duration_min=("estimated_minutes", "mean"))
                .reset_index()
                .sort_values("priority")
            )
            priority_stats["Priority band"] = priority_stats["priority"].map(PRIORITY_LABELS)
            priority_stats["Median wait"] = priority_stats["Median_wait_min"].round(0).astype(int)
            priority_stats["Avg duration"] = priority_stats["Avg_duration_min"].round(0).astype(int)
            st.dataframe(
                priority_stats[["Priority band", "Jobs", "Median wait", "Avg duration"]],
                width="stretch",
                hide_index=True,
                column_config={
                    "Jobs": st.column_config.NumberColumn("Jobs", format="%d"),
                    "Median wait": st.column_config.NumberColumn("Median wait", format="%d min"),
                    "Avg duration": st.column_config.NumberColumn("Avg duration", format="%d min"),
                },
            )
    with right:
        section("Demand by GPU class")
        demand = analytics_jobs[analytics_jobs["status"] != "CANCELLED"].copy() if not analytics_jobs.empty else pd.DataFrame()
        if demand.empty:
            st.markdown('<div class="empty-state">No active or completed demand to aggregate.</div>', unsafe_allow_html=True)
        else:
            demand["GPU class"] = demand["gpu_model"].replace({"Any": "Any available GPU"})
            demand = (
                demand.groupby("GPU class")
                .agg(Jobs=("job_id", "count"), GPUs_requested=("gpu_count", "sum"))
                .reset_index()
                .sort_values("GPUs_requested", ascending=False)
            )
            st.dataframe(
                demand,
                width="stretch",
                hide_index=True,
                column_config={
                    "Jobs": st.column_config.NumberColumn("Jobs", format="%d"),
                    "GPUs_requested": st.column_config.NumberColumn("GPUs requested", format="%d"),
                },
            )

    st.write("")
    section("Export & reproducibility")
    export_left, export_middle, export_right = st.columns([1, 1, 1.6])
    export_left.download_button(
        "Download job ledger (CSV)",
        data=jobs.to_csv(index=False).encode("utf-8"),
        file_name="christ_gpu_jobs.csv",
        mime="text/csv",
        width="stretch",
    )
    export_middle.download_button(
        "Download telemetry (CSV)",
        data=history.to_csv(index=False).encode("utf-8"),
        file_name="christ_gpu_telemetry.csv",
        mime="text/csv",
        width="stretch",
        disabled=history.empty,
    )
    export_right.caption(f"Database: data/christ_gpu.db · {len(history):,} telemetry rows loaded · timestamps UTC")

    with st.expander("How these metrics are calculated"):
        st.markdown(
            """
            - **Median dispatch wait** is the median time from `submitted_at` to `started_at` for every job that has started, including currently running jobs.
            - **GPU-hours delivered** sums `gpu_count × estimated_minutes / 60` for completed jobs. It is an estimate because the simulator uses requested runtime, not instrumented process runtime.
            - **Completion rate** is completed jobs divided by all jobs in the ledger, including queued and cancelled jobs.
            - **Current utilisation** comes from the latest telemetry snapshot. In hybrid mode, local CPU/RAM and local NVIDIA GPU values may be live; peer nodes and UPS values are synthetic.
            - **Scheduler metrics** (reserved GPUs and queue positions) come from SQLite job records and are independent of synthetic sensor values.
            """
        )


if page == "Campus Overview":
    render_overview()
elif page == "Live Telemetry":
    render_live_telemetry()
elif page == "AI Job Scheduler":
    render_scheduler()
else:
    render_analytics()

st.markdown(
    f'<div class="footer-note"><span>CHRIST Campus GPU Observatory · CAIA assignment · JIBIN JIJO (2647261)</span>'
    f'<span>Streamlit · SQLite · psutil · NVML-ready · {datetime.now(UTC):%Y}</span></div>',
    unsafe_allow_html=True,
)
