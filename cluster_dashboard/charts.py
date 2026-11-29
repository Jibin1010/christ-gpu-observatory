"""Reusable Plotly figures with a consistent campus-dashboard theme."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

MAROON = "#8A1538"
TEAL = "#0F766E"
NAVY = "#172554"
AMBER = "#D97706"
GRID = "#E7E9EF"


def _style(figure: go.Figure, height: int = 340) -> go.Figure:
    figure.update_layout(
        height=height,
        margin=dict(l=24, r=24, t=56, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#293247"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(bgcolor="white"),
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zeroline=False)
    return figure


def utilisation_gauge(value: float) -> go.Figure:
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": "%", "font": {"size": 42, "color": NAVY}},
            title={"text": "Cluster GPU utilisation", "font": {"size": 17}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": MAROON},
                "bgcolor": "#F1F3F7",
                "steps": [
                    {"range": [0, 60], "color": "#DDF3EC"},
                    {"range": [60, 85], "color": "#FEF0C7"},
                    {"range": [85, 100], "color": "#F8D7E1"},
                ],
                "threshold": {"line": {"color": NAVY, "width": 3}, "value": 85},
            },
        )
    )
    figure.update_layout(height=285, margin=dict(l=35, r=35, t=65, b=20), paper_bgcolor="rgba(0,0,0,0)")
    return figure


def node_overview(nodes: pd.DataFrame) -> go.Figure:
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Bar(
            x=nodes["node_name"], y=nodes["gpu_util"], name="GPU utilisation",
            marker_color=[MAROON, TEAL, "#5267A9", AMBER],
            hovertemplate="%{x}<br>%{y:.1f}% utilised<extra></extra>",
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=nodes["node_name"], y=nodes["gpu_temp_c"], name="Peak temperature",
            mode="lines+markers", line=dict(color=NAVY, width=3),
            hovertemplate="%{x}<br>%{y:.1f}°C<extra></extra>",
        ),
        secondary_y=True,
    )
    figure.update_yaxes(title_text="Utilisation (%)", range=[0, 105], secondary_y=False)
    figure.update_yaxes(title_text="Temperature (°C)", range=[20, 100], secondary_y=True)
    return _style(figure, 360)


def history_chart(history: pd.DataFrame, node_name: str) -> go.Figure:
    figure = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.09,
        subplot_titles=("GPU utilisation (%)", "VRAM used (GB)", "Peak temperature (°C)"),
    )
    figure.add_trace(go.Scatter(x=history["timestamp"], y=history["gpu_util"], fill="tozeroy", line=dict(color=MAROON), name="GPU"), row=1, col=1)
    figure.add_trace(go.Scatter(x=history["timestamp"], y=history["vram_used_gb"], fill="tozeroy", line=dict(color=TEAL), name="VRAM"), row=2, col=1)
    figure.add_trace(go.Scatter(x=history["timestamp"], y=history["gpu_temp_c"], line=dict(color=AMBER), name="Temperature"), row=3, col=1)
    figure.update_yaxes(range=[0, 105], row=1, col=1)
    figure.update_yaxes(range=[20, 100], row=3, col=1)
    figure.update_layout(title=f"{node_name} · telemetry history", showlegend=False)
    return _style(figure, 510)


def gpu_breakdown(gpus: pd.DataFrame) -> go.Figure:
    labels = [f"GPU {index}" for index in gpus["gpu_index"]]
    figure = go.Figure()
    figure.add_trace(go.Bar(x=labels, y=gpus["utilization_pct"], name="Utilisation %", marker_color=MAROON))
    figure.add_trace(go.Bar(x=labels, y=gpus["vram_used_gb"] / gpus["vram_total_gb"] * 100, name="VRAM %", marker_color=TEAL))
    figure.update_layout(barmode="group", title="Per-GPU load", yaxis_title="Percentage")
    figure.update_yaxes(range=[0, 105])
    return _style(figure, 330)


def status_donut(jobs: pd.DataFrame) -> go.Figure:
    counts = jobs["status"].value_counts().rename_axis("Status").reset_index(name="Jobs")
    figure = px.pie(
        counts, names="Status", values="Jobs", hole=0.62,
        color="Status",
        color_discrete_map={"RUNNING": TEAL, "QUEUED": AMBER, "COMPLETED": NAVY, "CANCELLED": MAROON},
    )
    figure.update_traces(textposition="inside", textinfo="percent+label")
    figure.update_layout(title="Job lifecycle distribution")
    return _style(figure, 350)


def framework_chart(jobs: pd.DataFrame) -> go.Figure:
    counts = jobs["framework"].value_counts().sort_values().rename_axis("Framework").reset_index(name="Jobs")
    figure = px.bar(counts, x="Jobs", y="Framework", orientation="h", color="Jobs", color_continuous_scale=[TEAL, MAROON])
    figure.update_layout(title="AI/ML workload by framework", coloraxis_showscale=False)
    return _style(figure, 350)


def telemetry_heatmap(history: pd.DataFrame) -> go.Figure:
    data = history.copy()
    data["Time"] = data["timestamp"].dt.strftime("%H:%M")
    pivot = data.pivot_table(index="node_id", columns="Time", values="gpu_util", aggfunc="mean")
    # Keep the chart legible when samples are collected frequently.
    if len(pivot.columns) > 36:
        pivot = pivot.iloc[:, :: max(1, len(pivot.columns) // 36)]
    figure = px.imshow(
        pivot, aspect="auto", color_continuous_scale=["#E6F4F1", "#F7D774", MAROON],
        labels=dict(color="GPU %"), zmin=0, zmax=100,
    )
    figure.update_layout(title="Cluster utilisation heatmap", xaxis_title="Time (UTC)", yaxis_title="Node")
    return _style(figure, 330)
