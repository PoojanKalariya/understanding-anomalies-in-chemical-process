"""Interactive explorer for batch-distillation sensor recordings and annotations.

Run with: streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
import re
import json
import logging
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components
import yaml

from sensors import REQUIRED_SENSORS


st.set_page_config(page_title="Batch Distillation Sensor Explorer", layout="wide")

DATA_DIR = Path(__file__).with_name("batch_distillation_dataset")
logger = logging.getLogger(__name__)
CLOCK_PATTERN = re.compile(r"^\d{2}:\d{2}:\d{2}$")
SENSOR_BLUE = "#2563EB"
DOCUMENTED_SENSOR_RED = "#DC2626"
NORMAL_GREY = "#9CA3AF"
SENSOR_DESCRIPTIONS = {
    "FT703": "Flow in the top product stream",
    "FT704": "Flow in the reflux stream",
    "FYI702": "Cooling-water flow signal",
    "PDI701": "Pressure difference along the column",
    "PDI702": "Pressure difference associated with buffer vessel V002",
    "PY23": "Pressure in the top vessel G001",
    "T703": "Liquid temperature in the reboiler vessel V001",
    "T705": "Temperature at the top of column section C003",
    "T709": "Temperature below column section C001",
    "T711": "Temperature between column sections C001 and C002",
    "T712": "Temperature between column sections C002 and C003",
}


def recording_type(path: Path) -> str:
    """Use the dataset's original `anormal` spelling for anomalous recordings."""
    if "anormal" in path.stem:
        return "Anomalous"
    if "normal" in path.stem:
        return "Normal"
    return "Unknown"


def parse_clock(value: object) -> int | None:
    """Strictly parse a YAML/CSV HH:MM:SS value without changing it."""
    if not isinstance(value, str) or not CLOCK_PATTERN.fullmatch(value):
        return None
    hours, minutes, seconds = map(int, value.split(":"))
    if hours > 23 or minutes > 59 or seconds > 59:
        return None
    return hours * 3600 + minutes * 60 + seconds


def as_list(value: object) -> list[object]:
    return value if isinstance(value, list) else [value]


def annotation_details(entry: dict) -> tuple[str | None, str | None, str | None]:
    mode = entry.get("PerturbationMode") or {}
    local_effect = mode.get("hasLocalEffect", {}).get("LocalEffect", {})
    sensor = local_effect.get("madeBySensor", {}).get("Sensor", {}).get("id")
    system = mode.get("happenedAt", {}).get("System", {})
    return sensor, system.get("id"), local_effect.get("label")


@st.cache_data(show_spinner=False)
def load_recording(path: str) -> pd.DataFrame:
    """Load just Time and the project's selected sensors for visualization."""
    return pd.read_csv(path, usecols=["Time", *REQUIRED_SENSORS])


@st.cache_data(show_spinner=False)
def load_annotation_events(annotation_path: str, recording_path: str) -> list[dict]:
    """Expand scalar and recurrent YAML intervals while retaining unresolved rows."""
    recording_times = pd.read_csv(recording_path, usecols=["Time"])["Time"].astype(str).tolist()
    time_index = {value: index for index, value in enumerate(recording_times)}

    with Path(annotation_path).open(encoding="utf-8") as handle:
        anomalies = (yaml.safe_load(handle) or {}).get("anomalies", [])

    events: list[dict] = []
    for entry_index, entry in enumerate(anomalies, start=1):
        starts, ends = as_list(entry.get("hasBeginning")), as_list(entry.get("hasEnd"))
        local_sensor, equipment_id, local_effect = annotation_details(entry)
        list_mismatch = len(starts) != len(ends)

        for occurrence_index in range(1, max(len(starts), len(ends), 1) + 1):
            start = starts[occurrence_index - 1] if occurrence_index <= len(starts) else None
            end = ends[occurrence_index - 1] if occurrence_index <= len(ends) else None
            issue = None
            start_index = end_index = None

            if parse_clock(start) is None or parse_clock(end) is None:
                issue = "Start or end is missing or not a literal HH:MM:SS timestamp."
            elif start not in time_index or end not in time_index:
                issue = "At least one event endpoint does not occur in this recording."
            else:
                start_index, end_index = time_index[start], time_index[end]
                if end_index < start_index:
                    issue = "The end precedes the start on this recording timeline; it is not shaded."

            state = "valid" if issue is None else "unresolved"

            events.append(
                {
                    "key": f"entry-{entry_index}-occurrence-{occurrence_index}",
                    "entry_index": entry_index,
                    "occurrence_index": occurrence_index,
                    "anomaly_id": entry.get("id"),
                    "category": entry.get("hasCategory"),
                    "start": start,
                    "end": end,
                    "start_index": start_index,
                    "end_index": end_index,
                    "state": state,
                    "valid": state == "valid",
                    "issue": issue,
                    "list_mismatch": list_mismatch,
                    "affected_sensor": local_sensor,
                    "equipment_id": equipment_id,
                    "local_effect": local_effect,
                    "perturbation": entry.get("Perturbation"),
                    "perturbation_mode_start": (entry.get("PerturbationMode") or {}).get("hasBeginning"),
                    "perturbation_mode_end": (entry.get("PerturbationMode") or {}).get("hasEnd"),
                }
            )
    return events


def event_label(event: dict) -> str:
    sensor = event["affected_sensor"] or "sensor unspecified"
    status = event["state"]
    return (
        f"Entry {event['entry_index']} · occurrence {event['occurrence_index']} · "
        f"{event['anomaly_id'] or 'missing ID'} · {sensor} · "
        f"{event['start']}–{event['end']} [{status}]"
    )


def event_by_key(events: list[dict], key: str) -> dict | None:
    return next((event for event in events if event["key"] == key), None)


def annotation_state_counts(events: list[dict]) -> dict[str, int]:
    """Counts are based only on parser state, never on the chart's zoom range."""
    valid = sum(event["state"] == "valid" for event in events)
    unresolved = sum(event["state"] == "unresolved" for event in events)
    return {"total": len(events), "valid": valid, "unresolved": unresolved}


def show_unresolved_warning(events: list[dict]) -> None:
    counts = annotation_state_counts(events)
    if counts["unresolved"]:
        logger.warning("%s of %s annotation intervals are unresolved and not shaded", counts["unresolved"], counts["total"])
        for event in events:
            if not event["valid"]:
                logger.warning("Unresolved annotation %s (%s): %r–%r: %s", event["anomaly_id"], event["key"], event["start"], event["end"], event["issue"])
            if event["list_mismatch"]:
                logger.warning("Annotation %s (%s) has mismatched start/end list lengths", event["anomaly_id"], event["key"])


def build_chart(data: pd.DataFrame, sensor: str, events: list[dict], selected_event: dict | None) -> go.Figure:
    chart_data = data.copy()
    chart_data["plot_time"] = pd.to_datetime(chart_data["Time"], format="%H:%M:%S")
    figure = go.Figure(
        go.Scatter(
            x=chart_data["plot_time"],
            y=chart_data[sensor],
            mode="lines",
            name=sensor,
            line=dict(color="#1f77b4", width=1.5),
            hovertemplate="Time: %{x|%H:%M:%S}<br>Value: %{y}<extra></extra>",
        )
    )

    for event in events:
        if not event["valid"]:
            continue
        is_selected = selected_event is not None and event["key"] == selected_event["key"]
        figure.add_vrect(
            x0=chart_data["plot_time"].iloc[event["start_index"]],
            x1=chart_data["plot_time"].iloc[event["end_index"]],
            fillcolor="#d62728" if is_selected else "#ff9896",
            opacity=0.22 if is_selected else 0.12,
            line_width=0,
            layer="below",
        )

    if selected_event is not None and selected_event["valid"]:
        context_seconds = max(120, min(600, selected_event["end_index"] - selected_event["start_index"]))
        left = max(0, selected_event["start_index"] - context_seconds)
        right = min(len(chart_data) - 1, selected_event["end_index"] + context_seconds)
        figure.update_xaxes(range=[chart_data["plot_time"].iloc[left], chart_data["plot_time"].iloc[right]])

    figure.update_layout(
        title=f"{sensor} — {SENSOR_DESCRIPTIONS[sensor]}",
        xaxis_title="Recording time",
        yaxis_title=sensor,
        height=500,
        margin=dict(l=30, r=30, t=60, b=40),
        hovermode="x unified",
        showlegend=False,
    )
    figure.update_xaxes(tickformat="%H:%M:%S")
    return figure


def elapsed_minutes(data: pd.DataFrame) -> pd.Series:
    """Elapsed time calculated separately from the start of this recording."""
    timestamps = pd.to_datetime(data["Time"], format="%H:%M:%S")
    seconds = timestamps.dt.hour * 3600 + timestamps.dt.minute * 60 + timestamps.dt.second
    gaps = seconds.diff().fillna(0)
    gaps = gaps.where(gaps >= 0, gaps + 24 * 60 * 60)
    return gaps.cumsum() / 60


def annotation_path_for(op: str, recording_path: Path) -> Path:
    return DATA_DIR / op / "annotations" / f"{recording_path.stem}.yaml"


def events_for(op: str, recording_path: Path) -> list[dict]:
    path = annotation_path_for(op, recording_path)
    return load_annotation_events(str(path), str(recording_path)) if path.exists() else []


@st.cache_data(show_spinner=False)
def anomaly_catalog(op: str) -> list[dict]:
    """Group annotation entries by recording and anomaly ID without losing observations."""
    grouped: dict[str, dict] = {}
    for recording_path in sorted((DATA_DIR / op / "measurements").glob("*.csv")):
        if recording_type(recording_path) != "Anomalous":
            continue
        for event in events_for(op, recording_path):
            anomaly_id = event["anomaly_id"] or "missing-id"
            key = f"{recording_path.stem}::{anomaly_id}"
            card = grouped.setdefault(
                key,
                {
                    "key": key,
                    "recording_path": str(recording_path),
                    "recording_stem": recording_path.stem,
                    "anomaly_id": event["anomaly_id"],
                    "events": [],
                    "categories": set(),
                    "sensors": set(),
                    "equipment": set(),
                    "perturbations": set(),
                    "local_effects": set(),
                },
            )
            card["events"].append(event)
            if event["category"]:
                card["categories"].add(event["category"])
            if event["affected_sensor"]:
                card["sensors"].add(event["affected_sensor"])
            if event["equipment_id"]:
                card["equipment"].add(event["equipment_id"])
            if event["perturbation"]:
                card["perturbations"].add(event["perturbation"])
            if event["local_effect"]:
                card["local_effects"].add(event["local_effect"])

    cards = []
    for card in grouped.values():
        card["categories"] = sorted(card["categories"])
        card["sensors"] = sorted(card["sensors"])
        card["equipment"] = sorted(card["equipment"])
        card["perturbations"] = sorted(card["perturbations"])
        card["local_effects"] = sorted(card["local_effects"])
        cards.append(card)
    return sorted(cards, key=lambda card: (card["recording_stem"], card["anomaly_id"] or ""))


def anomaly_counts_by_op(operating_points: list[str]) -> dict[str, int]:
    """Distinct YAML anomaly IDs, used only for treemap rectangle area."""
    return {
        op: len({card["anomaly_id"] for card in anomaly_catalog(op) if card["anomaly_id"] is not None})
        for op in operating_points
    }


def build_operating_point_treemap(counts: dict[str, int], selected_op: str) -> go.Figure:
    operating_points = list(counts)
    colors = ["#0f766e" if op == selected_op else "#93c5fd" for op in operating_points]
    figure = go.Figure(
        go.Treemap(
            ids=operating_points,
            labels=operating_points,
            parents=[""] * len(operating_points),
            values=[counts[op] for op in operating_points],
            customdata=operating_points,
            marker=dict(colors=colors, line=dict(color="white", width=3), pad=dict(t=12, l=10, r=10, b=10)),
            texttemplate="<b>%{label}</b><br>%{value} anomalies",
            hovertemplate="%{label}<br>%{value} distinct annotated anomaly IDs<extra></extra>",
            root_color="white",
            tiling=dict(packing="squarify"),
        )
    )
    figure.update_traces(textfont=dict(size=17, color="#0f172a"))
    figure.update_layout(height=500, margin=dict(l=0, r=0, t=0, b=0))
    return figure


def selected_treemap_op(selection: object, operating_points: list[str]) -> str | None:
    """Accept Streamlit Plotly selection data without depending on a JS bridge."""
    try:
        points = selection.selection.points
    except AttributeError:
        try:
            points = selection.get("selection", {}).get("points", [])
        except AttributeError:
            return None
    for point in points:
        candidate = point.get("id") or point.get("customdata") or point.get("label")
        if candidate in operating_points:
            return candidate
    return None


def short_text(value: str, limit: int = 130) -> str:
    return value if len(value) <= limit else f"{value[: limit - 1].rstrip()}…"


def short_anomaly_id(anomaly_id: str | None) -> str:
    """Return the compact trailing A-number without changing the source ID."""
    match = re.search(r"(A\d+)$", anomaly_id or "")
    return match.group(1) if match else (anomaly_id or "—")


def show_event_info(event: dict) -> None:
    """Present only what the selected annotation documents."""
    st.subheader("Selected annotation")
    if not event["valid"]:
        logger.warning("Unresolved annotation %s: %s", event["key"], event["issue"])
    if event["list_mismatch"]:
        logger.warning("Annotation %s has mismatched start/end list lengths", event["key"])

    left, middle, right = st.columns(3)
    left.metric("Anomaly ID", event["anomaly_id"] or "Missing")
    middle.metric("Category", event["category"] or "Not provided")
    right.metric("Documented sensor", event["affected_sensor"] or "Not specified")
    st.write(f"**Annotated event interval:** {event['start']} → {event['end']}")
    st.write(f"**Perturbation:** {event['perturbation'] or 'Not provided'}")
    st.write(f"**Documented local effect:** {event['local_effect'] or 'Not provided'}")
    st.caption(
        "PerturbationMode application time: "
        f"{event['perturbation_mode_start']} → {event['perturbation_mode_end']}"
    )
    if event["equipment_id"]:
        st.caption(f"Documented equipment/valve: {event['equipment_id']}")


def build_comparison_chart(
    normal_data: pd.DataFrame,
    anomalous_data: pd.DataFrame,
    sensor: str,
    anomalous_events: list[dict],
    normal_name: str,
    anomalous_name: str,
) -> go.Figure:
    """Two independent elapsed-time panels; no physical-stage equivalence is implied."""
    normal_elapsed = elapsed_minutes(normal_data)
    anomalous_elapsed = elapsed_minutes(anomalous_data)
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.12,
        subplot_titles=(f"Normal — {normal_name}", f"Anomalous — {anomalous_name}"),
    )
    figure.add_trace(
        go.Scatter(x=normal_elapsed, y=normal_data[sensor], mode="lines", line=dict(color="#1f77b4"), name="Normal"),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(x=anomalous_elapsed, y=anomalous_data[sensor], mode="lines", line=dict(color="#d62728"), name="Anomalous"),
        row=2,
        col=1,
    )
    for event in anomalous_events:
        if event["valid"]:
            figure.add_vrect(
                x0=anomalous_elapsed.iloc[event["start_index"]],
                x1=anomalous_elapsed.iloc[event["end_index"]],
                fillcolor="#ff9896",
                opacity=0.16,
                line_width=0,
                layer="below",
                row=2,
                col=1,
            )
    figure.update_layout(
        title=f"{sensor} — normal vs anomalous recordings",
        height=700,
        margin=dict(l=30, r=30, t=80, b=45),
        showlegend=False,
        hovermode="x unified",
    )
    figure.update_yaxes(title_text=sensor, row=1, col=1)
    figure.update_yaxes(title_text=sensor, row=2, col=1)
    figure.update_xaxes(title_text="Elapsed minutes from this recording's start", row=1, col=1)
    figure.update_xaxes(title_text="Elapsed minutes from this recording's start", row=2, col=1)
    return figure


def build_multi_sensor_chart(
    data: pd.DataFrame,
    sensors: list[str],
    event: dict,
    context_seconds: int,
) -> go.Figure:
    """Stacked sensor panels with a shared recording-time axis and one selected event."""
    chart_data = data.copy()
    chart_data["plot_time"] = pd.to_datetime(chart_data["Time"], format="%H:%M:%S")
    if event["valid"]:
        left = max(0, event["start_index"] - context_seconds)
        right = min(len(chart_data) - 1, event["end_index"] + context_seconds)
        chart_data = chart_data.iloc[left : right + 1]

    figure = make_subplots(rows=len(sensors), cols=1, shared_xaxes=True, vertical_spacing=0.06)
    for row, sensor in enumerate(sensors, start=1):
        figure.add_trace(
            go.Scatter(
                x=chart_data["plot_time"],
                y=chart_data[sensor],
                mode="lines",
                line=dict(color="#1f77b4", width=1.5),
                name=sensor,
                hovertemplate="Time: %{x|%H:%M:%S}<br>Value: %{y}<extra></extra>",
            ),
            row=row,
            col=1,
        )
        figure.update_yaxes(title_text=sensor, row=row, col=1)

    if event["valid"]:
        source_data = data.copy()
        source_data["plot_time"] = pd.to_datetime(source_data["Time"], format="%H:%M:%S")
        figure.add_vrect(
            x0=source_data["plot_time"].iloc[event["start_index"]],
            x1=source_data["plot_time"].iloc[event["end_index"]],
            fillcolor="#d62728",
            opacity=0.18,
            line_width=0,
            layer="below",
            row="all",
            col=1,
        )

    figure.update_layout(
        title="Multi-sensor event view",
        height=max(420, 250 * len(sensors)),
        margin=dict(l=30, r=30, t=60, b=40),
        showlegend=False,
        hovermode="x unified",
    )
    figure.update_xaxes(title_text="Recording time", tickformat="%H:%M:%S", row=len(sensors), col=1)
    return figure


def robust_baseline_response(values: pd.Series, baseline: pd.Series) -> tuple[pd.Series, str]:
    """Scale against pre-event data only, using robust median/MAD safeguards.

    The normal case is a robust z-like response: (x - median) / (1.4826 * MAD).
    With a nearly constant baseline, the fallback scale is 1% of the absolute
    pre-event median (or 1e-6), never data from during/after the event.
    """
    finite_baseline = baseline.replace([np.inf, -np.inf], np.nan).dropna()
    if finite_baseline.empty:
        return pd.Series(np.nan, index=values.index), "no pre-event baseline"

    median = finite_baseline.median()
    mad = (finite_baseline - median).abs().median()
    robust_scale = 1.4826 * mad
    if not np.isfinite(robust_scale) or robust_scale <= 1e-9:
        robust_scale = max(abs(median) * 0.01, 1e-6)
        method = "near-constant fallback scale"
    else:
        method = "median/MAD scale"
    return (values - median) / robust_scale, method


def merged_valid_intervals(events: list[dict]) -> list[tuple[int, int]]:
    """Merge only adjoining/overlapping valid spans for legible chart shading."""
    spans = sorted((event["start_index"], event["end_index"]) for event in events if event["valid"])
    merged: list[list[int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def event_view_data(data: pd.DataFrame, focus_event: dict, context_seconds: int, full_timeline: bool) -> pd.DataFrame:
    if full_timeline:
        view = data.copy()
    else:
        left = max(0, focus_event["start_index"] - context_seconds)
        right = min(len(data) - 1, focus_event["end_index"] + context_seconds)
        view = data.iloc[left : right + 1].copy()
    view["plot_time"] = pd.to_datetime(view["Time"], format="%H:%M:%S")
    return view


def overview_render_data(data: pd.DataFrame, full_timeline: bool, max_points: int = 2_500) -> tuple[pd.DataFrame, int]:
    """Limit only the dense full-recording overview; detailed views retain every sample."""
    if not full_timeline or len(data) <= max_points:
        return data, 1
    stride = int(np.ceil(len(data) / max_points))
    sampled = pd.concat([data.iloc[::stride], data.iloc[[-1]]]).drop_duplicates(subset="Time")
    return sampled, stride


def add_event_regions(figure: go.Figure, event_times: pd.Series, events: list[dict], row: int | str | None = None) -> None:
    """Shade original valid intervals once, even if YAML entries overlap."""
    # A paper-height shape spans a shared-axis overview without multiplying each
    # recurrent interval by all eleven subplot rows. Adding them as one layout
    # update also keeps long recurrent recordings responsive.
    if isinstance(row, int):
        xref = "x" if row == 1 else f"x{row}"
        yref = "y domain" if row == 1 else f"y{row} domain"
    else:
        xref, yref = "x", "paper"
    shapes = [
        dict(
            type="rect", xref=xref, yref=yref,
            x0=event_times.iloc[start_index], x1=event_times.iloc[end_index], y0=0, y1=1,
            fillcolor="#dc2626", opacity=0.15, line=dict(width=0), layer="below",
        )
        for start_index, end_index in merged_valid_intervals(events)
    ]
    figure.update_layout(shapes=[*figure.layout.shapes, *shapes])


def build_response_overview(
    data: pd.DataFrame,
    events: list[dict],
    documented_sensors: list[str],
    context_seconds: int,
    full_timeline: bool,
    baseline_seconds: int = 300,
    normal_reference: pd.DataFrame | None = None,
) -> tuple[go.Figure, list[str]]:
    """Eleven independently scaled sensor rows for valid card-level intervals."""
    focus_event = min(events, key=lambda event: event["start_index"])
    display_data = event_view_data(data, focus_event, context_seconds, full_timeline)
    render_data, render_stride = overview_render_data(display_data, full_timeline)
    baseline_start = max(0, focus_event["start_index"] - baseline_seconds)
    baseline_data = data.iloc[baseline_start : focus_event["start_index"]]

    figure = make_subplots(rows=len(REQUIRED_SENSORS), cols=1, shared_xaxes=True, vertical_spacing=0.018)
    methods = []
    for row, sensor in enumerate(REQUIRED_SENSORS, start=1):
        pre_event_values = baseline_data[sensor]
        if pre_event_values.replace([np.inf, -np.inf], np.nan).dropna().empty and normal_reference is not None:
            scaled, reference_method = robust_baseline_response(render_data[sensor], normal_reference[sensor])
            method = f"normal-recording reference ({reference_method})"
        else:
            scaled, method = robust_baseline_response(render_data[sensor], pre_event_values)
        methods.append(f"{sensor}: {method}")
        documented = sensor in documented_sensors
        figure.add_trace(
            go.Scatter(
                x=render_data["plot_time"],
                y=scaled,
                customdata=render_data[sensor],
                mode="lines",
                line=dict(color=DOCUMENTED_SENSOR_RED if documented else SENSOR_BLUE, width=2.1 if documented else 1.05),
                hovertemplate=(
                    "Time: %{x|%H:%M:%S}<br>Baseline-relative response: %{y:.3f}"
                    "<br>Original value: %{customdata}<extra>" + sensor + "</extra>"
                ),
            ),
            row=row,
            col=1,
        )
        figure.update_yaxes(row=row, col=1, zeroline=True, zerolinecolor="#d1d5db", automargin="left")

    event_times = pd.to_datetime(data["Time"], format="%H:%M:%S")
    add_event_regions(figure, event_times, events, row="all")
    figure.update_layout(
        height=600,
        margin=dict(l=20, r=12, t=8, b=38),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        hovermode="x unified",
    )
    figure.update_xaxes(range=[display_data["plot_time"].iloc[0], display_data["plot_time"].iloc[-1]])
    figure.update_xaxes(title_text="Recording time", tickformat="%H:%M:%S", row=len(REQUIRED_SENSORS), col=1)
    return figure, methods, render_stride


def build_detailed_sensor_chart(
    data: pd.DataFrame,
    sensor: str,
    events: list[dict],
    context_seconds: int,
    full_timeline: bool,
) -> go.Figure:
    """Original-unit view for either one focused event or all recurrent intervals."""
    focus_event = min(events, key=lambda event: event["start_index"])
    chart_data = event_view_data(data, focus_event, context_seconds, full_timeline)
    event_times = pd.to_datetime(data["Time"], format="%H:%M:%S")
    figure = go.Figure(
        go.Scatter(
            x=chart_data["plot_time"], y=chart_data[sensor], mode="lines",
            line=dict(color=SENSOR_BLUE, width=1.6),
            hovertemplate="Time: %{x|%H:%M:%S}<br>Value: %{y}<extra></extra>",
        )
    )
    add_event_regions(figure, event_times, events)
    if not full_timeline and len(events) == 1:
        figure.add_vline(
            x=event_times.iloc[focus_event["start_index"]], line_color="#b91c1c", line_dash="dot",
            annotation_text=f"Start {focus_event['start']}", annotation_position="top left",
        )
        figure.add_vline(
            x=event_times.iloc[focus_event["end_index"]], line_color="#b91c1c", line_dash="dot",
            annotation_text=f"End {focus_event['end']}", annotation_position="top right",
        )
    figure.update_layout(
        title=f"Anomalous recording — {sensor}", xaxis_title="Recording time", yaxis_title=sensor,
        height=420, margin=dict(l=40, r=24, t=50, b=40), hovermode="x unified",
    )
    figure.update_xaxes(tickformat="%H:%M:%S", range=[chart_data["plot_time"].iloc[0], chart_data["plot_time"].iloc[-1]])
    return figure


def build_sensor_comparison_chart(
    anomalous_data: pd.DataFrame,
    normal_data: pd.DataFrame,
    sensor: str,
    events: list[dict],
    normal_name: str,
) -> go.Figure:
    """Overlay complete recordings using independent elapsed-time origins."""
    anomalous_elapsed = elapsed_minutes(anomalous_data)
    normal_elapsed = elapsed_minutes(normal_data)
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=anomalous_elapsed, y=anomalous_data[sensor], mode="lines", name="Anomalous Run",
        line=dict(color=SENSOR_BLUE, width=2, dash="solid"),
        hovertemplate="Anomalous<br>Elapsed: %{x:.2f} min<br>Value: %{y}<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=normal_elapsed, y=normal_data[sensor], mode="lines", name="Normal Run",
        line=dict(color=NORMAL_GREY, width=2, dash="solid"),
        hovertemplate="Normal<br>Elapsed: %{x:.2f} min<br>Value: %{y}<extra></extra>",
    ))
    add_event_regions(figure, anomalous_elapsed, events)
    figure.update_layout(
        title=dict(text=f"Normal and anomalous recordings — {sensor}", y=0.98, yanchor="top"), height=440,
        margin=dict(l=42, r=24, t=95, b=38), hovermode="x unified",
        legend=dict(orientation="h", x=0, xanchor="left", y=1.03, yanchor="bottom"),
        xaxis=dict(title="Elapsed time (minutes)", range=[0, max(anomalous_elapsed.iloc[-1], normal_elapsed.iloc[-1])]),
        yaxis=dict(title=sensor),
    )
    return figure


def build_normal_comparison_chart(normal_data: pd.DataFrame, sensor: str, normal_name: str) -> go.Figure:
    """Optional separate normal-run reference using its own elapsed-time origin."""
    figure = go.Figure(
        go.Scatter(
            x=elapsed_minutes(normal_data),
            y=normal_data[sensor],
            mode="lines",
            line=dict(color="#64748b", width=1.5),
            hovertemplate="Elapsed minutes: %{x:.2f}<br>Value: %{y}<extra></extra>",
        )
    )
    figure.update_layout(
        title=f"Normal-operation reference — {normal_name}",
        xaxis_title="Elapsed minutes from normal recording start",
        yaxis_title=sensor,
        height=340,
        margin=dict(l=40, r=30, t=55, b=40),
        hovermode="x unified",
    )
    return figure


def clear_sensor_detail() -> None:
    """Clear detail widgets before Streamlit rebuilds them on the next rerun."""
    st.session_state["detail_sensor_choice"] = None
    st.session_state["compare_with_normal"] = False
    st.session_state.pop("normal_recording_choice", None)
    st.session_state.pop("focus_sensor_detail", None)


def request_sensor_detail_focus() -> None:
    """Request a one-time scroll only after an explicit sensor selection."""
    if st.session_state.get("detail_sensor_choice") is not None:
        st.session_state["focus_sensor_detail"] = True


def select_detail_sensor(sensor: str) -> None:
    st.session_state["detail_sensor_choice"] = sensor
    request_sensor_detail_focus()


def select_anomaly_card(op: str, card_key: str) -> None:
    """Use a native button callback so the full card remains the selection target."""
    st.session_state["nav_selected_op"] = op
    st.session_state["nav_selection_type"] = "anomaly"
    st.session_state["nav_selected_card"] = card_key
    clear_sensor_detail()


def treemap_nodes(catalog: dict[str, list[dict]]) -> list[dict]:
    """Create weighted hierarchy; stable leaf IDs include OP, recording and anomaly ID."""
    total = sum(len(cards) for cards in catalog.values())
    nodes = [dict(id="root", label="Batch Distillation Anomalies", parent="", value=total, kind="root", hover="Batch Distillation Anomalies")]
    for op, cards in catalog.items():
        if not cards:
            continue
        nodes.append(dict(id=op, label=op, parent="root", value=len(cards), kind="op", hover=escape(op)))
        for card in cards:
            description = "; ".join(card["perturbations"]) or "Not provided"
            categories = ", ".join(card["categories"]) or "Not provided"
            sensors = ", ".join(card["sensors"]) or "Not provided"
            equipment = ", ".join(card["equipment"]) or "Not provided"
            hover = (f"{escape(op)} · {escape(str(card['anomaly_id'] or 'Missing ID'))}"
                     f"<br>Category: {escape(categories)}<br>Disturbance: {escape(description)}"
                     f"<br>Sensors: {escape(sensors)}<br>Equipment: {escape(equipment)}"
                     f"<br>Occurrences: {len(card['events'])}")
            nodes.append(dict(id=f"{op}::{card['key']}", label=short_anomaly_id(card["anomaly_id"]),
                              parent=op, value=1, kind="leaf", hover=hover))
    return nodes


def apply_treemap_selection(selection: str | None, catalog: dict[str, list[dict]]) -> bool:
    """Accept a known OP parent or leaf, clearing details on changes."""
    if selection in catalog and catalog[selection]:
        if (st.session_state.get("nav_selection_type"), st.session_state.get("nav_selected_op")) != ("operating_point", selection):
            st.session_state["nav_selected_op"] = selection
            st.session_state["nav_selection_type"] = "operating_point"
            st.session_state["nav_selected_card"] = None
            clear_sensor_detail()
            return True
        return False
    for op, cards in catalog.items():
        for card in cards:
            if selection == f"{op}::{card['key']}":
                if (st.session_state.get("nav_selection_type", "anomaly"), st.session_state.get("nav_selected_op"), st.session_state.get("nav_selected_card")) != ("anomaly", op, card["key"]):
                    select_anomaly_card(op, card["key"])
                    return True
                return False
    return False


def op_overview_events(cards: list[dict], recording_path: str) -> tuple[list[dict], list[dict]]:
    """Return documented transient/permanent events and unclassified events for one recording."""
    events = [event for card in cards if card["recording_path"] == recording_path for event in card["events"]]
    eligible = [event for event in events if str(event["category"] or "").strip().casefold() in {"transient", "permanent"}]
    unclassified = [event for event in events if str(event["category"] or "").strip().casefold() not in {"transient", "permanent", "recurrent"}]
    return eligible, unclassified


st.title("Chemical Process Anomaly Explorer")

operating_points = sorted(path.name for path in DATA_DIR.glob("OP*") if path.is_dir())
if not operating_points:
    st.error("No operating-point directories were found in the dataset.")
    st.stop()
if "nav_selected_op" not in st.session_state:
    st.session_state["nav_selected_op"] = "OP17" if "OP17" in operating_points else operating_points[0]

catalog = {op: anomaly_catalog(op) for op in operating_points}
selected_op = st.session_state["nav_selected_op"]
if selected_op not in catalog or not catalog[selected_op]:
    selected_op = next((op for op in operating_points if catalog[op]), None)
    if selected_op is None:
        st.error("No annotated anomalies were found.")
        st.stop()
    st.session_state["nav_selected_op"] = selected_op
cards = catalog[selected_op]
selection_type = st.session_state.get("nav_selection_type", "anomaly")
if selection_type == "anomaly" and st.session_state.get("nav_selected_card") not in {card["key"] for card in cards}:
    st.session_state["nav_selected_card"] = cards[0]["key"]

treemap_column, overview_column = st.columns(2, gap="medium")
with treemap_column:
    st.subheader("Operating points and anomalies")
    treemap_component = components.declare_component("anomaly_treemap", path=str(Path(__file__).parent / "components" / "anomaly_treemap"))
    selected_node = selected_op if selection_type == "operating_point" else f"{selected_op}::{st.session_state['nav_selected_card']}"
    selection = treemap_component(nodes=treemap_nodes(catalog), selected=selected_node, key="hierarchical_treemap", default=None)
if apply_treemap_selection(selection, catalog):
    selected_op = st.session_state["nav_selected_op"]
    cards = catalog[selected_op]
    st.rerun()

if selection_type == "operating_point":
    recording_paths = sorted({card["recording_path"] for card in cards})
    if len(recording_paths) > 1:
        selected_path = overview_column.selectbox("Anomalous recording", recording_paths, key=f"op_recording_{selected_op}", format_func=lambda path: Path(path).name)
    else:
        selected_path = recording_paths[0]
    op_events, unclassified_events = op_overview_events(cards, selected_path)
    relevant_cards = [card for card in cards if card["recording_path"] == selected_path]
    selected_card = {
        "key": f"op::{selected_op}::{Path(selected_path).stem}", "recording_path": selected_path,
        "anomaly_id": None, "events": op_events,
        "sensors": sorted({event["affected_sensor"] for event in op_events if event["affected_sensor"]}),
        "categories": [],
    }
else:
    selected_card = next(card for card in cards if card["key"] == st.session_state["nav_selected_card"])
with treemap_column:
    st.caption(selected_op if selection_type == "operating_point" else f"{selected_op} · {short_anomaly_id(selected_card['anomaly_id'])}")
    show_unresolved_warning([event for card in relevant_cards for event in card["events"]] if selection_type == "operating_point" else selected_card["events"])
    if selection_type == "operating_point" and unclassified_events:
        logger.warning("%s: %s unclassified intervals excluded from OP shading", selected_op, len(unclassified_events))

valid_events = [event for event in selected_card["events"] if event["valid"]]
if not valid_events:
    logger.warning("No valid eligible intervals available for %s (%s)", selected_op, selection_type)
    st.error("The sensor overview is unavailable for this selection.")
    st.stop()

selected_recording_path = Path(selected_card["recording_path"])
selected_recording = load_recording(str(selected_recording_path))
normal_paths = [
    path
    for path in sorted((DATA_DIR / selected_op / "measurements").glob("*.csv"))
    if recording_type(path) == "Normal"
]
documented_sensors = [sensor for sensor in selected_card["sensors"] if sensor in REQUIRED_SENSORS]
if not documented_sensors:
    documented_sensors = sorted({event["affected_sensor"] for event in valid_events if event["affected_sensor"] in REQUIRED_SENSORS})

categories = {str(category).strip().lower() for category in selected_card["categories"]}
full_timeline = selection_type == "operating_point" or (len(valid_events) > 1 and "transient" not in categories)
active_events = valid_events
if not full_timeline and len(valid_events) > 1:
    event_keys = [event["key"] for event in valid_events]
    selected_event_key = overview_column.selectbox(
        "Annotated interval",
        event_keys,
        key=f"transient_interval_{selected_card['key']}",
        format_func=lambda key: event_label(event_by_key(valid_events, key)),
    )
    active_events = [event_by_key(valid_events, selected_event_key)]

first_active_event = min(active_events, key=lambda event: event["start_index"])
normal_reference_path = normal_paths[0] if first_active_event["start_index"] == 0 and normal_paths else None
normal_reference_data = load_recording(str(normal_reference_path)) if normal_reference_path else None

detail_scope = f"{selected_op}:{selected_card['key']}:{active_events[0]['key'] if not full_timeline else 'all'}"
if st.session_state.get("detail_scope") != detail_scope:
    st.session_state["detail_scope"] = detail_scope
    clear_sensor_detail()

with overview_column:
    st.subheader(f"{selected_op} — Sensor Overview" if selection_type == "operating_point" else "Sensor Responses")
    overview_placeholder = st.container()
    overview_range = "Full Run" if selection_type == "operating_point" else st.select_slider(
        "Context (seconds)", options=[*range(0, 901, 30), "Full Run"],
        value="Full Run" if full_timeline else 300,
        format_func=lambda value: value if isinstance(value, str) else f"{value} seconds",
        key=f"response_range_{detail_scope}",
    )
    overview_full_timeline = full_timeline or overview_range == "Full Run"
    context_seconds = 300 if isinstance(overview_range, str) or full_timeline else overview_range
    if full_timeline and overview_range != "Full Run":
        st.caption("All valid occurrences remain visible across the full recording.")
detailed_sensor = st.session_state.get("detail_sensor_choice")

overview, scaling_methods, render_stride = build_response_overview(
    selected_recording,
    active_events,
    documented_sensors,
    context_seconds,
    full_timeline=overview_full_timeline,
    baseline_seconds=min(300, max(30, context_seconds)),
    normal_reference=normal_reference_data,
)
sensor_component = components.declare_component("sensor_overview", path=str(Path(__file__).parent / "components" / "sensor_overview"))
with overview_placeholder:
    sensor_click = sensor_component(
        figure=json.loads(overview.to_json()), sensors=REQUIRED_SENSORS,
        selected=detailed_sensor, key="sensor_overview_component", default=None,
    )
if isinstance(sensor_click, dict) and sensor_click.get("token") != st.session_state.get("last_sensor_click"):
    if sensor_click.get("sensor") in REQUIRED_SENSORS and sensor_click.get("token"):
        st.session_state["last_sensor_click"] = sensor_click["token"]
        select_detail_sensor(sensor_click["sensor"])
        st.rerun()
if detailed_sensor is not None:
    if st.session_state.pop("focus_sensor_detail", False):
        st.html('<div id="sensor-detail-focus"></div><script>document.getElementById("sensor-detail-focus").scrollIntoView({block:"start",behavior:"instant"});</script>', unsafe_allow_javascript=True)
    detail_heading, close_detail = st.columns([6, 1])
    detail_heading.subheader(f"Sensor Detail — {detailed_sensor}")
    close_detail.button("Close", key="close_sensor_detail", on_click=clear_sensor_detail, use_container_width=True)

    compare_normal = st.checkbox("Compare with normal", key="compare_with_normal", disabled=not normal_paths)
    detail_options = [*range(0, 901, 30), "Full Run"]
    detail_range = "Full Run" if selection_type == "operating_point" else st.select_slider(
        "Detail time range",
        options=detail_options,
        value="Full Run" if full_timeline else 300,
        format_func=lambda value: value if isinstance(value, str) else f"{value} seconds",
        key=f"detail_range_{detail_scope}",
        disabled=compare_normal,
    )
    detail_full_timeline = detail_range == "Full Run"
    detail_context = 0 if detail_full_timeline else detail_range

    if compare_normal:
        if len(normal_paths) > 1:
            normal_path = st.selectbox(
                "Normal run", normal_paths, key="normal_recording_choice", format_func=lambda path: f"Run {normal_paths.index(path) + 1:02d}",
            )
        else:
            normal_path = normal_paths[0]
        normal_data = load_recording(str(normal_path))
        st.plotly_chart(
            build_sensor_comparison_chart(
                selected_recording, normal_data, detailed_sensor, active_events, normal_path.name,
            ),
            width="stretch",
        )
    else:
        st.plotly_chart(
            build_detailed_sensor_chart(selected_recording, detailed_sensor, active_events, detail_context, detail_full_timeline),
            width="stretch",
        )

    with st.expander("Annotation details"):
        show_event_info(active_events[0])
