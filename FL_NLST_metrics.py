#!/usr/bin/env python3
"""
Summarize and plot NLST federated-learning metrics from an NVFlare client log.

Usage:
    python FL_NLST_metrics.py RUN_DIRECTORY CLIENT EXP_TYPE

Input:
    RUN_DIRECTORY/log.txt

Outputs (all saved in RUN_DIRECTORY):
    metrics_summary_CLIENT_EXP_TYPE.csv
    performance_events_CLIENT_EXP_TYPE.csv
    performance_metrics_CLIENT_EXP_TYPE.png
    operational_metrics_CLIENT_EXP_TYPE.png
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "figure.titlesize": 19,
    "savefig.facecolor": "white",
})

TIMESTAMP_RE = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})"
)
ROUND_START_RE = re.compile(r"\[.*?\]\s*Starting round\s+(?P<round>\d+)")
EVAL_START_RE = re.compile(
    r"Evaluating aggregated global model for round\s+(?P<round>\d+)"
)
EVAL_TASK_RE = re.compile(
    r"Received from server\.\s*getTask:\s*evaluate_global\b"
)
TRAIN_EPOCH_RE = re.compile(
    r"Round\s+(?P<round>\d+),\s*local epoch\s+.*?global epoch\s+\d+/\d+:\s*(?P<metrics>.*)"
)
VALIDATION_RE = re.compile(
    r"Round\s+(?P<round>\d+)\s+validation:\s*(?P<metrics>.*)"
)
HELDOUT_RE = re.compile(
    r"Round\s+(?P<round>\d+)\s+held-out test:\s*(?P<metrics>.*)"
)
PERF_RE = re.compile(r"\bPERF\s+(\{.*\})")
METRIC_RE = re.compile(
    r"(?P<name>[A-Za-z][A-Za-z0-9 _/%.-]*?)\s*=\s*"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)
# Supports both the current "(95% CI: low, high)" format and legacy "95% CI=(low, high)".
# Parse value + CI as a single unit, retaining the point estimate as well.
CI_RE = re.compile(
    r"(?P<name>[A-Za-z][A-Za-z0-9_ /%.-]*?)\s*=\s*"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*"
    r"\(\s*(?P<level>\d+(?:\.\d+)?)%\s*CI\s*:\s*"
    r"(?P<low>[-+0-9.eE]+)\s*,\s*(?P<high>[-+0-9.eE]+)\s*\)",
    re.IGNORECASE,
)
# Legacy syntax used by earlier logs: metric 95% CI=(low, high).
LEGACY_CI_RE = re.compile(
    r"(?P<name>[A-Za-z][A-Za-z0-9_ /%.-]*?)\s+"
    r"(?P<level>\d+(?:\.\d+)?)%\s*CI\s*=\s*"
    r"\(\s*(?P<low>[-+0-9.eE]+)\s*,\s*(?P<high>[-+0-9.eE]+)\s*\)",
    re.IGNORECASE,
)
BOOL_METRIC_RE = re.compile(
    r"(?P<name>[A-Za-z][A-Za-z0-9_ /%.-]*?)\s*=\s*(?P<value>True|False)\b",
    re.IGNORECASE,
)


def ci_match_values(match: re.Match) -> tuple[float, float, float]:
    return (
        float(match.group("level")),
        float(match.group("low")),
        float(match.group("high")),
    )


def parse_timestamp(line: str) -> datetime | None:
    match = TIMESTAMP_RE.match(line)
    if not match:
        return None
    return datetime.strptime(match.group("timestamp"), "%Y-%m-%d %H:%M:%S,%f")


def clean_metric_name(name: str) -> str:
    """Normalize a logged metric label into a stable CSV column name."""
    name = name.strip().lower()
    name = name.replace("%", "pct")
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def parse_metric_text(text: str) -> tuple[dict[str, float], dict[str, tuple[float, float, float]]]:
    """Parse scalar metrics, boolean flags, and current or legacy confidence intervals."""
    values: dict[str, float] = {}
    intervals: dict[str, tuple[float, float, float]] = {}

    for match in CI_RE.finditer(text):
        key = clean_metric_name(match.group("name"))
        level, low, high = ci_match_values(match)
        values[key] = float(match.group("value"))
        intervals[key] = (level, low, high)

    # Legacy CI records do not embed the point estimate; the scalar metric is
    # parsed from the remaining text below.
    for match in LEGACY_CI_RE.finditer(text):
        key = clean_metric_name(match.group("name"))
        intervals[key] = (
            float(match.group("level")),
            float(match.group("low")),
            float(match.group("high")),
        )

    remaining = CI_RE.sub("", text)
    remaining = LEGACY_CI_RE.sub("", remaining)
    for match in BOOL_METRIC_RE.finditer(remaining):
        key = clean_metric_name(match.group("name"))
        values[key] = float(match.group("value").lower() == "true")

    remaining = BOOL_METRIC_RE.sub("", remaining)
    for match in METRIC_RE.finditer(remaining):
        key = clean_metric_name(match.group("name"))
        if key:
            values[key] = float(match.group("value"))

    return values, intervals



def parse_log(log_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse model metrics and all structured PERF events from log.txt."""
    records: dict[int, dict[str, Any]] = {}
    perf_events: list[dict[str, Any]] = []
    eval_start_times: dict[int, datetime] = {}
    latest_eval_task_time: datetime | None = None

    def store_phase_metrics(row: dict[str, Any], prefix: str, payload: str) -> None:
        values, intervals = parse_metric_text(payload)
        for key, value in values.items():
            row[f"{prefix}_{key}"] = value
        for key, (level, low, high) in intervals.items():
            row[f"{prefix}_{key}_ci_low"] = low
            row[f"{prefix}_{key}_ci_high"] = high
            row[f"{prefix}_{key}_ci_level_pct"] = level

    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            timestamp = parse_timestamp(line)
            timestamp_match = TIMESTAMP_RE.match(line)
            message = line[timestamp_match.end():].strip() if timestamp_match else line.strip()

            if timestamp and EVAL_TASK_RE.search(message):
                latest_eval_task_time = timestamp

            round_match = ROUND_START_RE.search(message)
            if round_match:
                round_number = int(round_match.group("round"))
                records.setdefault(round_number, {"round": round_number})

            train_match = TRAIN_EPOCH_RE.search(message)
            if train_match:
                round_number = int(train_match.group("round"))
                row = records.setdefault(round_number, {"round": round_number})
                store_phase_metrics(row, "training", train_match.group("metrics"))

            validation_match = VALIDATION_RE.search(message)
            if validation_match:
                round_number = int(validation_match.group("round"))
                row = records.setdefault(round_number, {"round": round_number})
                store_phase_metrics(row, "validation", validation_match.group("metrics"))

            eval_match = EVAL_START_RE.search(message)
            if eval_match:
                eval_round = int(eval_match.group("round"))
                if timestamp:
                    eval_start_times[eval_round] = timestamp
                elif latest_eval_task_time:
                    eval_start_times[eval_round] = latest_eval_task_time

            heldout_match = HELDOUT_RE.search(message)
            if heldout_match:
                round_number = int(heldout_match.group("round"))
                row = records.setdefault(round_number, {"round": round_number})
                store_phase_metrics(row, "test", heldout_match.group("metrics"))
                if timestamp and round_number in eval_start_times:
                    row["test_elapsed_secs"] = (
                        timestamp - eval_start_times[round_number]
                    ).total_seconds()

            perf_match = PERF_RE.search(message)
            if perf_match:
                try:
                    payload = json.loads(perf_match.group(1))
                except json.JSONDecodeError:
                    continue

                event = {
                    "timestamp": timestamp.isoformat(sep=" ") if timestamp else None,
                    "line_number": line_number,
                    **payload,
                }
                perf_events.append(event)

                event_round = payload.get("round")
                if event_round is not None:
                    round_number = int(event_round)
                    row = records.setdefault(round_number, {"round": round_number})
                    phase = clean_metric_name(str(payload.get("phase", "unknown")))
                    operation = clean_metric_name(str(payload.get("operation", "event")))
                    for key, value in payload.items():
                        if key in {"phase", "operation", "round", "site"}:
                            continue
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            row[f"{phase}_{operation}_{clean_metric_name(key)}"] = value

    if not records:
        raise ValueError("No training, validation, test, or round metrics were found.")

    metrics_df = pd.DataFrame(records.values()).sort_values("round").reset_index(drop=True)
    events_df = pd.DataFrame(perf_events)

    aliases = {
        "validation_loss": "loss",
        "validation_accuracy": "accuracy",
        "validation_roc_auc": "roc_auc",
        "validation_pr_auc": "pr_auc",
        "validation_sensitivity": "sensitivity",
        "validation_specificity": "specificity",
    }
    for source, target in aliases.items():
        if source in metrics_df.columns and target not in metrics_df.columns:
            metrics_df[target] = metrics_df[source]

    return metrics_df, events_df



def classify_perf_column(column: str) -> str | None:
    """Classify round-level PERF fields into operational plot groups."""
    name = column.lower()
    if any(token in name for token in ("memory", "_mb")):
        return "memory"
    if any(token in name for token in ("elapsed_seconds", "elapsed_secs", "total_time_seconds", "duration")):
        return "runtime"
    if any(token in name for token in ("utilization", "cpu_percent", "gpu_percent", "compute", "throughput", "flops")):
        return "compute"
    if any(token in name for token in ("payload_size", "tensor_count", "bytes")):
        return "communication"
    return None


def performance_metric_names(df: pd.DataFrame) -> list[str]:
    """Union of scalar model-performance metrics across the three evaluation phases."""
    names = set()
    for phase in ("training", "validation", "test"):
        prefix = f"{phase}_"
        for col in df.columns:
            if not col.startswith(prefix):
                continue
            metric = col[len(prefix):]
            if metric.endswith(("_ci_low", "_ci_high", "_ci_level_pct")):
                continue
            if metric in {"n", "elapsed_secs", "elapsed_seconds", "backbone_lr", "head_lr", "backbone_frozen"}:
                continue
            if classify_perf_column(col) is None and pd.api.types.is_numeric_dtype(df[col]) and df[col].notna().any():
                names.add(metric)
    return sorted(names)



def add_phase_series(
    ax, df: pd.DataFrame, metric: str, phase: str,
    label: str, color: str, marker: str, linestyle: str,
) -> bool:
    """Plot a phase series and shade its explicitly logged confidence interval."""
    col = f"{phase}_{metric}"
    if col not in df.columns or not df[col].notna().any():
        return False

    valid = df.dropna(subset=[col]).sort_values("round")
    ax.plot(
        valid["round"].to_numpy(dtype=float),
        valid[col].to_numpy(dtype=float),
        color=color, marker=marker, markersize=10 if phase == "test" else 6,
        linewidth=2.0, linestyle=linestyle, label=label, alpha=0.95,
        markeredgecolor="white", markeredgewidth=0.5, zorder=3,
    )

    low_col, high_col = f"{col}_ci_low", f"{col}_ci_high"
    if low_col in df.columns and high_col in df.columns:
        ci = df.dropna(subset=[col, low_col, high_col]).sort_values("round")
        if not ci.empty:
            ax.fill_between(
                ci["round"].to_numpy(dtype=float),
                ci[low_col].to_numpy(dtype=float),
                ci[high_col].to_numpy(dtype=float),
                color=color, alpha=0.16, linewidth=0, zorder=1,
            )
    return True


def plot_metric_comparison(df: pd.DataFrame, output_path: Path, plot_label: str) -> None:
    """
    Plot the six requested performance metrics.

    Accuracy and patient_loss (displayed as Loss) compare training,
    validation and held-out testing. PR AUC, ROC AUC, sensitivity and
    specificity compare validation and held-out testing only.
    """
    # Use patient_loss for the Loss panel because this is the loss quantity
    # that has explicitly logged confidence intervals in all three phases.
    plot_specs = (
        ("accuracy", "Accuracy", ("training", "validation", "test")),
        ("patient_loss", "Loss", ("training", "validation")),
        ("pr_auc", "PR AUC", ("validation", "test")),
        ("roc_auc", "ROC AUC", ("validation", "test")),
        ("sensitivity", "Sensitivity", ("validation", "test")),
        ("specificity", "Specificity", ("validation", "test")),
    )

    missing = [
        f"{phase}_{metric}"
        for metric, _, phases_for_metric in plot_specs
        for phase in phases_for_metric
        if f"{phase}_{metric}" not in df.columns
        or not pd.to_numeric(df[f"{phase}_{metric}"], errors="coerce").notna().any()
    ]
    if missing:
        raise ValueError(
            "Cannot create the requested performance comparison; missing "
            "phase/metric series: " + ", ".join(missing)
        )

    ncols, nrows = 3, 2
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(19, 11),
        squeeze=False, constrained_layout=False,
    )

    phase_styles = {
        "training": ("Training", "#2166AC", "o", "-"),
        "validation": ("Validation", "#E08214", "s", "--"),
        "test": ("Testing", "#000000", "*", "-"),
    }
    known_rounds = sorted(df["round"].dropna().astype(int).unique().tolist())

    for ax, (metric, title, phases_for_metric) in zip(axes.ravel(), plot_specs):
        plotted = False
        for phase in phases_for_metric:
            label, color, marker, linestyle = phase_styles[phase]
            plotted |= add_phase_series(
                ax, df, metric, phase, label, color, marker, linestyle
            )

        ax.set_title(title, fontsize=15, pad=10, weight="semibold")
        ax.set_xlabel("Federated round", fontsize=11)

        # All metrics except Loss are proportions/rates.
        if metric != "patient_loss":
            ax.set_ylim(0, 1.05)

        ax.tick_params(axis="both", labelsize=10)
        if known_rounds:
            ax.set_xticks(known_rounds)
        ax.grid(axis="y", alpha=0.25, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        if plotted:
            ax.legend(frameon=False, fontsize=9.5, loc="best", markerscale=1.15)

    fig.suptitle(
        f"NLST Federated Learning: Performance Metrics ({plot_label})",
        fontsize=19, y=0.99,
    )
    fig.text(
        0.5, 0.005,
        "Shaded bands show the (95%) confidence intervals.",
        ha="center", va="bottom", fontsize=10,
    )
    fig.tight_layout(rect=[0.02, 0.045, 0.98, 0.965], h_pad=2.3, w_pad=1.8)
    fig.savefig(output_path, dpi=350, bbox_inches="tight")
    plt.close(fig)


def plot_operational_metrics(events: pd.DataFrame, metrics: pd.DataFrame,
                             output_path: Path, plot_label: str) -> None:
    """Plot the nine requested operational and resource metric panels."""
    if events.empty:
        return

    events = events.copy()
    events["_plot_timestamp"] = pd.to_datetime(
        events.get("timestamp"), errors="coerce"
    )
    events["_plot_round"] = pd.to_numeric(events.get("round"), errors="coerce")

    # HE PERF events in this client log have round=null. For plotting only,
    # associate encryption with the preceding round-specific update send and
    # decryption with the following round-specific receive. The source events
    # and exported event CSV retain their original null round values.
    phase_values = events.get("phase", pd.Series(index=events.index, dtype=object)).astype(str)
    operation_values = events.get("operation", pd.Series(index=events.index, dtype=object)).astype(str)
    payload_values = pd.to_numeric(events.get("payload_size_bytes"), errors="coerce")
    send_refs = events.loc[
        phase_values.eq("communication") & operation_values.eq("flare_send")
        & events["_plot_round"].notna() & payload_values.notna()
    ].sort_values("_plot_timestamp")
    receive_refs = events.loc[
        phase_values.eq("communication") & operation_values.eq("flare_receive")
        & events["_plot_round"].notna()
    ].sort_values("_plot_timestamp")

    for idx, event in events.loc[
        events["_plot_round"].isna() & phase_values.eq("he_encryption")
    ].iterrows():
        prior = send_refs.loc[send_refs["_plot_timestamp"] <= event["_plot_timestamp"]]
        if not prior.empty:
            events.at[idx, "_plot_round"] = prior.iloc[-1]["_plot_round"]

    for idx, event in events.loc[
        events["_plot_round"].isna() & phase_values.eq("he_decryption")
    ].iterrows():
        following = receive_refs.loc[
            receive_refs["_plot_timestamp"] >= event["_plot_timestamp"]
        ]
        if not following.empty:
            events.at[idx, "_plot_round"] = following.iloc[0]["_plot_round"]

    # Keep marker shape and line style consistent across panels: phase is
    # identified by color/marker, while solid vs dashed distinguishes paired
    # start/end measurements.
    phase_styles = {
        "training": {"color": "#2166AC", "marker": "o", "linestyle": "-"},
        "validation": {"color": "#E08214", "marker": "s", "linestyle": "--"},
        "testing": {"color": "#000000", "marker": "^", "linestyle": "-."},
        "test": {"color": "#000000", "marker": "^", "linestyle": "-."},
        "heldout_test": {"color": "#000000", "marker": "^", "linestyle": "-."},
        "communication": {"color": "#762A83", "marker": "D", "linestyle": "-"},
        "he_encryption": {"color": "#4D4D4D", "marker": "o", "linestyle": "-"},
        "he_decryption": {"color": "#B2182B", "marker": "s", "linestyle": "--"},
        "aggregation": {"color": "#1B7837", "marker": "v", "linestyle": "-"},
        "server_aggregation": {"color": "#1B7837", "marker": "v", "linestyle": "-"},
    }
    phase_label = {
        "training": "Training", "validation": "Validation",
        "testing": "Testing", "test": "Testing", "heldout_test": "Testing",
        "he_encryption": "HE encryption", "he_decryption": "HE decryption",
        "communication": "Communication",
    }
    mb_fields = {
        "cpu_memory_start_mb", "cpu_memory_end_mb", "cpu_memory_peak_mb",
        "gpu_memory_peak_allocated_mb", "gpu_memory_peak_reserved_mb",
        "gpu_memory_allocated_mb", "gpu_memory_reserved_mb",
    }

    panels = [
        ("Training, validation & testing", "Seconds elapsed", "phase_time"),
        ("Full federation-round elapsed time", "Seconds elapsed", "round_time"),
        ("HE encryption + HE decryption time", "Seconds elapsed", "he_time"),
        ("CPU memory start vs. end (training, validation)", "Bytes", "cpu_train_val"),
        ("HE memory: start and end", "Bytes", "he_memory"),
        ("Peak CPU memory", "Bytes", "peak_cpu"),
        ("Peak GPU memory allocated", "Bytes", "peak_gpu_allocated"),
        ("Peak GPU memory reserved", "Bytes", "peak_gpu_reserved"),
        ("Client-to-server weight update size", "Bytes", "update_size"),
    ]

    # Determine a single shared linear y-axis range for every memory panel.
    memory_keys = [
        "cpu_memory_start_mb", "cpu_memory_end_mb", "cpu_memory_peak_mb",
        "gpu_memory_peak_allocated_mb", "gpu_memory_peak_reserved_mb",
    ]
    all_memory_bytes = []
    for key in memory_keys:
        if key in events.columns:
            vals = pd.to_numeric(events[key], errors="coerce").dropna()
            if not vals.empty:
                all_memory_bytes.extend((vals * (1024.0 ** 2)).tolist())
    memory_ylim = (0.0, max(all_memory_bytes) * 1.08 if all_memory_bytes else 1.0)
    if memory_ylim[1] <= 0:
        memory_ylim = (0.0, 1.0)

    fig, axes = plt.subplots(3, 3, figsize=(21, 16), squeeze=False)
    axes_flat = axes.ravel()
    round_values = pd.to_numeric(events["_plot_round"], errors="coerce")

    def plot_event_series(ax, key: str, phases: tuple[str, ...], label_suffix: str = "",
                          linestyle_override: str | None = None) -> bool:
        if key not in events.columns:
            return False
        values = pd.to_numeric(events[key], errors="coerce")
        drew = False
        for phase in phases:
            mask = phase_values.eq(phase) & values.notna() & round_values.notna()
            if not mask.any():
                continue
            rows = events.loc[mask].copy()
            rows["_round"] = round_values.loc[rows.index].to_numpy(dtype=float)
            rows["_value"] = values.loc[rows.index].to_numpy(dtype=float)
            if key in mb_fields:
                rows["_value"] *= 1024.0 ** 2
            if phase == "communication":
                rows = rows.loc[rows["operation"].astype(str).eq("flare_send")]
            if rows.empty:
                continue
            rows = rows.sort_values(["_round", "_plot_timestamp"])
            style = phase_styles.get(phase, phase_styles["training"])
            label = phase_label.get(phase, phase.replace("_", " ").title())
            if label_suffix:
                label = f"{label_suffix} — {label}"
            ax.plot(
                rows["_round"].to_numpy(dtype=float),
                rows["_value"].to_numpy(dtype=float),
                color=style["color"], marker=style["marker"], markersize=4.5,
                linewidth=1.6, linestyle=linestyle_override or style["linestyle"],
                alpha=0.95, label=label, markeredgecolor="white", markeredgewidth=0.3,
                solid_capstyle="round", dash_capstyle="round", zorder=3,
            )
            drew = True
        return drew

    for ax, (title, unit, panel_id) in zip(axes_flat, panels):
        drew = False
        if panel_id == "phase_time":
            drew |= plot_event_series(
                ax, "elapsed_seconds",
                ("training", "validation", "testing", "test", "heldout_test"),
            )
            # The held-out global evaluation duration is timestamp-derived.
            if ("test_elapsed_secs" in metrics.columns
                    and metrics["test_elapsed_secs"].notna().any()):
                test = metrics[["round", "test_elapsed_secs"]].dropna().sort_values("round")
                ax.plot(test["round"], test["test_elapsed_secs"], color="#000000",
                        marker="^", markersize=5.0, linewidth=1.6, linestyle="-.",
                        label="Testing", markeredgecolor="white", markeredgewidth=0.3,
                        zorder=4)
                drew = True
        elif panel_id == "round_time":
            # This value is attached to the round's client update-send event.
            # Reduce to one observation per round and label it as a full round,
            # not as a communication operation.
            if "round_total_time_seconds" in events.columns:
                vals = pd.to_numeric(events["round_total_time_seconds"], errors="coerce")
                mask = vals.notna() & round_values.notna()
                if mask.any():
                    temp = pd.DataFrame({"round": round_values[mask], "value": vals[mask]})
                    temp = temp.groupby("round", as_index=False)["value"].max()
                    ax.plot(temp["round"], temp["value"], color="#2166AC", marker="o",
                            markersize=4.5, linewidth=1.7, linestyle="-",
                            label="Full federation-round elapsed time",
                            markeredgecolor="white", markeredgewidth=0.3, zorder=3)
                    drew = True
        elif panel_id == "he_time":
            # Multiple HE decrypt PERF events can be associated with the same
            # federated round. Plot one point per phase per round by summing
            # the elapsed time of all events in that round; this represents
            # the total HE processing time charged to that round and avoids
            # overlapping/multiple decryption markers at the same x-value.
            elapsed = pd.to_numeric(events.get("elapsed_seconds"), errors="coerce")
            for phase in ("he_encryption", "he_decryption"):
                mask = phase_values.eq(phase) & elapsed.notna() & round_values.notna()
                if not mask.any():
                    continue
                phase_rows = pd.DataFrame({
                    "round": round_values.loc[mask].astype(int),
                    "elapsed": elapsed.loc[mask],
                })
                per_round = (phase_rows.groupby("round", as_index=False)["elapsed"]
                             .sum().sort_values("round"))
                style = phase_styles[phase]
                label = ("HE encryption (total per round)" if phase == "he_encryption"
                         else "HE decryption (total per round)")
                ax.plot(
                    per_round["round"], per_round["elapsed"],
                    color=style["color"], marker=style["marker"], markersize=4.5,
                    linewidth=1.6, linestyle=style["linestyle"], alpha=0.95,
                    label=label, markeredgecolor="white", markeredgewidth=0.3,
                    solid_capstyle="round", dash_capstyle="round", zorder=3,
                )
                drew = True
        elif panel_id == "cpu_train_val":
            for key, suffix, ls in (
                ("cpu_memory_start_mb", "Start", "-"),
                ("cpu_memory_end_mb", "End", "--"),
            ):
                for phase in ("training", "validation"):
                    drew |= plot_event_series(ax, key, (phase,), suffix, ls)
        elif panel_id == "he_memory":
            for key, suffix, ls in (
                ("cpu_memory_start_mb", "Start", "-"),
                ("cpu_memory_end_mb", "End", "--"),
            ):
                for phase in ("he_encryption", "he_decryption"):
                    drew |= plot_event_series(ax, key, (phase,), suffix, ls)
        elif panel_id == "peak_cpu":
            drew |= plot_event_series(ax, "cpu_memory_peak_mb", tuple(phase_styles))
        elif panel_id == "peak_gpu_allocated":
            drew |= plot_event_series(ax, "gpu_memory_peak_allocated_mb", tuple(phase_styles))
        elif panel_id == "peak_gpu_reserved":
            drew |= plot_event_series(ax, "gpu_memory_peak_reserved_mb", tuple(phase_styles))
        elif panel_id == "update_size":
            drew |= plot_event_series(ax, "payload_size_bytes", ("communication",))

        ax.set_title(title, fontsize=14, pad=9, weight="semibold")
        ax.set_ylabel(unit, fontsize=11)
        ax.set_xlabel("Federated round", fontsize=11)
        if panel_id in {"phase_time", "round_time"}:
            ax.set_ylim(0, 500)
        elif panel_id == "he_time":
            ax.set_ylim(0, 20)
        elif unit == "Seconds elapsed":
            ax.set_ylim(bottom=0)
        elif panel_id in {"cpu_train_val", "he_memory", "peak_cpu", "peak_gpu_allocated", "peak_gpu_reserved"}:
            # All memory panels use the same linear byte scale and limits.
            ax.set_ylim(*memory_ylim)
        known_rounds = sorted(round_values.dropna().astype(int).unique())
        if known_rounds:
            ax.set_xticks(known_rounds)
        ax.tick_params(axis="both", labelsize=9)
        ax.grid(axis="y", alpha=0.25, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        if drew:
            ax.legend(frameon=False, fontsize=8.5, loc="best", ncol=1)
        else:
            ax.text(0.5, 0.5, "No matching measurements in this log",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=9, color="#666666")

    fig.suptitle(
        f"NLST Federated Learning: Operational and Resource Metrics ({plot_label})",
        fontsize=19, y=0.995,
    )
    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.975], h_pad=2.2, w_pad=1.6)
    fig.savefig(output_path, dpi=350, bbox_inches="tight")
    plt.close(fig)


def ci_coverage_summary(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Return the number of round-level CIs captured for each phase."""
    summary: dict[str, dict[str, int]] = {}
    for phase in ("training", "validation", "test"):
        phase_counts: dict[str, int] = {}
        for column in df.columns:
            if column.startswith(f"{phase}_") and column.endswith("_ci_low"):
                metric = column[len(phase) + 1:-len("_ci_low")]
                phase_counts[metric] = int(df[column].notna().sum())
        summary[phase] = phase_counts
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize and plot NLST federated-learning metrics."
    )
    parser.add_argument(
        "run_directory", type=Path,
        help="Run directory containing log.txt.",
    )
    parser.add_argument(
        "client",
        help="Client/site identifier used in output filenames and plot titles.",
    )
    parser.add_argument(
        "exp_type",
        help="Experiment type used in output filenames and plot titles.",
    )
    args = parser.parse_args()

    run_directory = args.run_directory.expanduser()
    # Normalize the identifiers for safe, consistent filenames while retaining
    # their supplied values in plot titles.
    client_exp_type = "_".join(
        re.sub(r"[^A-Za-z0-9.-]+", "_", value.strip()).strip("_")
        for value in (args.client, args.exp_type)
    )
    plot_label = f"{args.client}_{args.exp_type}"
    log_path = run_directory / "log.txt"

    if not run_directory.is_dir():
        parser.error(f"Run directory does not exist: {run_directory}")
    if not log_path.is_file():
        parser.error(f"Could not find log.txt in: {run_directory}")

    try:
        df, events = parse_log(log_path)

        print("Captured confidence intervals by phase (non-null rounds):")
        for phase, phase_counts in ci_coverage_summary(df).items():
            if phase_counts:
                print(f"  {phase}: " + ", ".join(
                    f"{metric}={count}" for metric, count in sorted(phase_counts.items())
                ))
            else:
                print(f"  {phase}: none")

        outputs = {
            "performance": run_directory / f"performance_metrics_{client_exp_type}.png",
            "operational": run_directory / f"operational_metrics_{client_exp_type}.png",
            "csv": run_directory / f"metrics_summary_{client_exp_type}.csv",
            "events": run_directory / f"performance_events_{client_exp_type}.csv",
        }

        plot_metric_comparison(df, outputs["performance"], plot_label)
        plot_operational_metrics(events, df, outputs["operational"], plot_label)
        df.to_csv(outputs["csv"], index=False)
        events.to_csv(outputs["events"], index=False)

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Parsed {len(df)} federated round(s).")
    print(f"Parsed {len(events)} structured PERF event(s).")
    for label, path in outputs.items():
        print(f"{label}: {path}")

    print("\nMetrics parsed by round:")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
