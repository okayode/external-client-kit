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

# NVFlare Communicator records report actual serialized transfer sizes/times.
UPLOAD_RE = re.compile(
    r"SubmitUpdate to:\s*server\.\s*size:\s*[^()]+\((?P<bytes>[\d,]+)\s*Bytes\)\.\s*time:\s*(?P<seconds>[\d.]+)\s*seconds",
    re.IGNORECASE,
)
DOWNLOAD_RE = re.compile(
    r"Received from server\.\s*getTask:\s*(?P<task>[A-Za-z0-9_]+)\s+"
    r"size:\s*[^()]+\((?P<bytes>[\d,]+)\s*Bytes\)\s+"
    r"time:\s*(?P<seconds>[\d.]+)\s*seconds",
    re.IGNORECASE,
)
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

# Optional class-count record used to recover true accuracy when a log
# reports balanced accuracy, sensitivity, and specificity only.
TEST_CLASS_COUNTS_RE = re.compile(
    r"test label counts \(0/1\):\s*\{0:\s*(?P<negative>\d+),\s*1:\s*(?P<positive>\d+)\}",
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
    test_class_counts: tuple[int, int] | None = None  # (negative, positive)
    current_train_task_round: int | None = None
    active_task_name: str | None = None
    next_train_task_round = 0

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

            class_counts_match = TEST_CLASS_COUNTS_RE.search(message)
            if class_counts_match:
                test_class_counts = (
                    int(class_counts_match.group("negative")),
                    int(class_counts_match.group("positive")),
                )

            # Associate train-task downloads with sequential 0-based rounds.
            # evaluate_global downloads belong to the most recently received train task.
            download_match = DOWNLOAD_RE.search(message)
            if timestamp and download_match:
                task_name = download_match.group("task").lower()
                active_task_name = task_name
                if task_name == "train":
                    transfer_round = next_train_task_round
                    current_train_task_round = transfer_round
                    next_train_task_round += 1
                else:
                    transfer_round = current_train_task_round

                if transfer_round is not None:
                    size_bytes = int(download_match.group("bytes").replace(",", ""))
                    elapsed = float(download_match.group("seconds"))
                    perf_events.append({
                        "timestamp": timestamp.isoformat(sep=" "),
                        "line_number": line_number,
                        "phase": "nvflare_communication",
                        "operation": "nvflare_download",
                        "round": transfer_round,
                        "site": None,
                        "task_name": task_name,
                        "communication_direction": "download",
                        "communication_payload_bytes": size_bytes,
                        "communication_payload_mb": size_bytes / 1_000_000.0,
                        "communication_elapsed_seconds": elapsed,
                        "communication_throughput_mb_per_second": (
                            size_bytes / 1_000_000.0 / elapsed if elapsed > 0 else np.nan
                        ),
                    })

            upload_match = UPLOAD_RE.search(message)
            if (timestamp and upload_match and current_train_task_round is not None
                    and active_task_name == "train"):
                size_bytes = int(upload_match.group("bytes").replace(",", ""))
                elapsed = float(upload_match.group("seconds"))
                perf_events.append({
                    "timestamp": timestamp.isoformat(sep=" "),
                    "line_number": line_number,
                    "phase": "nvflare_communication",
                    "operation": "nvflare_upload",
                    "round": current_train_task_round,
                    "site": None,
                    "task_name": "train",
                    "communication_direction": "upload",
                    "communication_payload_bytes": size_bytes,
                    "communication_payload_mb": size_bytes / 1_000_000.0,
                    "communication_elapsed_seconds": elapsed,
                    "communication_throughput_mb_per_second": (
                        size_bytes / 1_000_000.0 / elapsed if elapsed > 0 else np.nan
                    ),
                })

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

    # Exp_01 logs balanced accuracy rather than ordinary held-out accuracy.
    # Recover ordinary accuracy from sensitivity/specificity and the actual
    # held-out class counts recorded in the log. Balanced accuracy is not
    # substituted for accuracy because the classes are imbalanced.
    if test_class_counts is not None:
        n_negative, n_positive = test_class_counts
        n_total = n_negative + n_positive
        if n_total > 0 and {"test_sensitivity", "test_specificity"}.issubset(metrics_df.columns):
            if "test_accuracy" not in metrics_df.columns:
                metrics_df["test_accuracy"] = (
                    metrics_df["test_sensitivity"] * (n_positive / n_total)
                    + metrics_df["test_specificity"] * (n_negative / n_total)
                )
                metrics_df["test_accuracy_source"] = (
                    "derived_from_sensitivity_specificity_and_test_class_counts"
                )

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
    # Preserve Exp_04 patient_loss plotting. For earlier logs such as Exp_01,
    # fall back to ordinary loss when patient_loss is unavailable.
    loss_metric = (
        "patient_loss"
        if all(f"{phase}_patient_loss" in df.columns and
               pd.to_numeric(df[f"{phase}_patient_loss"], errors="coerce").notna().any()
               for phase in ("training", "validation"))
        else "loss"
    )
    plot_specs = (
        ("accuracy", "Accuracy", ("training", "validation", "test")),
        (loss_metric, "Loss", ("training", "validation")),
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
        if title != "Loss":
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
    """Plot the requested operational and resource metrics by federated round."""
    events = events.copy()
    if not events.empty:
        events["_plot_timestamp"] = pd.to_datetime(
            events.get("timestamp"), errors="coerce"
        )
        events["_plot_round"] = pd.to_numeric(events.get("round"), errors="coerce")
    else:
        events["_plot_timestamp"] = pd.Series(dtype="datetime64[ns]")
        events["_plot_round"] = pd.Series(dtype=float)

    # HE PERF events in this client log can have round=null. Preserve the
    # existing association logic for subplot 3; exported source events remain
    # unchanged and retain their original round values.
    phase_values = events.get("phase", pd.Series(index=events.index, dtype=object)).astype(str)
    operation_values = events.get("operation", pd.Series(index=events.index, dtype=object)).astype(str)
    round_values = pd.to_numeric(events["_plot_round"], errors="coerce")
    payload_values = pd.to_numeric(
        events.get("payload_size_bytes", pd.Series(index=events.index, dtype=float)),
        errors="coerce",
    )
    send_refs = events.loc[
        phase_values.eq("communication") & operation_values.eq("flare_send")
        & round_values.notna() & payload_values.notna()
    ].sort_values("_plot_timestamp")
    receive_refs = events.loc[
        phase_values.eq("communication") & operation_values.eq("flare_receive")
        & round_values.notna()
    ].sort_values("_plot_timestamp")

    for idx, event in events.loc[
        round_values.isna() & phase_values.eq("he_encryption")
    ].iterrows():
        prior = send_refs.loc[send_refs["_plot_timestamp"] <= event["_plot_timestamp"]]
        if not prior.empty:
            events.at[idx, "_plot_round"] = prior.iloc[-1]["_plot_round"]

    for idx, event in events.loc[
        round_values.isna() & phase_values.eq("he_decryption")
    ].iterrows():
        following = receive_refs.loc[
            receive_refs["_plot_timestamp"] >= event["_plot_timestamp"]
        ]
        if not following.empty:
            events.at[idx, "_plot_round"] = following.iloc[0]["_plot_round"]
    round_values = pd.to_numeric(events["_plot_round"], errors="coerce")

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
        "heldout_evaluation_ack": {"color": "#7B3294", "marker": "P", "linestyle": ":"},
    }

    panels = [
        ("Run-epoch and held-out test elapsed time", "Seconds elapsed", "phase_time"),
        ("Communicator: SubmitUpdate / getTask transfer duration", "Seconds elapsed", "encrypted_transfer_time"),
        ("HE encryption + HE decryption time", "Seconds elapsed", "he_time"),
        ("communication_flare_receive_elapsed_seconds", "Seconds elapsed", "receive_time"),
        ("communication_flare_send_elapsed_seconds", "Seconds elapsed", "send_time"),
        ("heldout_evaluation_ack_flare_send_elapsed_seconds", "Seconds elapsed", "ack_time"),
        ("Training and validation CPU memory peak", "MB", "cpu_peak"),
        ("Training and validation GPU memory peak allocated", "MB", "gpu_peak_allocated"),
        ("Communicator: SubmitUpdate / getTask payload size", "MB", "encrypted_payload_size"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(21, 16), squeeze=False)
    axes_flat = axes.ravel()

    def plot_event_metric(
        ax, *, phase: str, operation: str, field: str, label: str,
        aggregate: str | None = None, fallback_fields: tuple[str, ...] = (),
        color: str | None = None, marker: str | None = None,
        linestyle: str | None = None, convert_mb: bool = False,
    ) -> bool:
        """Plot one explicitly identified PERF metric, optionally reduced per round."""
        if events.empty:
            return False
        selected_field = next(
            (candidate for candidate in (field, *fallback_fields) if candidate in events.columns),
            None,
        )
        if selected_field is None:
            return False
        values = pd.to_numeric(events[selected_field], errors="coerce")
        mask = (
            phase_values.eq(phase) & operation_values.eq(operation)
            & values.notna() & round_values.notna()
        )
        if not mask.any():
            return False
        rows = pd.DataFrame({
            "round": round_values.loc[mask].astype(float),
            "value": values.loc[mask].astype(float),
            "timestamp": events.loc[mask, "_plot_timestamp"],
        })
        if aggregate:
            rows = rows.groupby("round", as_index=False)["value"].agg(aggregate)
        else:
            rows = rows.sort_values(["round", "timestamp"])
        style = phase_styles.get(phase, phase_styles["communication"])
        ax.plot(
            rows["round"].to_numpy(dtype=float),
            rows["value"].to_numpy(dtype=float),
            color=color or style["color"], marker=marker or style["marker"],
            markersize=5.0, linewidth=1.7,
            linestyle=linestyle or style["linestyle"], alpha=0.95,
            label=label, markeredgecolor="white", markeredgewidth=0.35,
            solid_capstyle="round", dash_capstyle="round", zorder=3,
        )
        return True

    def plot_summary_metric(
        ax, *, column: str, label: str, color: str | None = None,
        marker: str | None = None, linestyle: str | None = None,
        value_scale: float = 1.0,
    ) -> bool:
        """Plot round-level CSV values, applying an optional display-unit scale."""
        if column not in metrics.columns:
            return False
        rows = metrics[["round", column]].copy()
        rows["round"] = pd.to_numeric(rows["round"], errors="coerce")
        rows[column] = pd.to_numeric(rows[column], errors="coerce") * value_scale
        rows = rows.dropna().sort_values("round")
        if rows.empty:
            return False
        style = phase_styles["communication"]
        ax.plot(
            rows["round"].to_numpy(dtype=float),
            rows[column].to_numpy(dtype=float),
            color=color or style["color"], marker=marker or style["marker"],
            markersize=5.0, linewidth=1.7,
            linestyle=linestyle or style["linestyle"], alpha=0.95,
            label=label, markeredgecolor="white", markeredgewidth=0.35,
            solid_capstyle="round", dash_capstyle="round", zorder=3,
        )
        return True

    for ax, (title, unit, panel_id) in zip(axes_flat, panels):
        drew = False
        if panel_id == "phase_time":
            drew |= plot_summary_metric(
                ax, column="training_run_epoch_elapsed_seconds",
                label="training_run_epoch_elapsed_seconds", color="#2166AC",
                marker="o", linestyle="-",
            )
            drew |= plot_summary_metric(
                ax, column="validation_run_epoch_elapsed_seconds",
                label="validation_run_epoch_elapsed_seconds", color="#E08214",
                marker="s", linestyle="--",
            )
            drew |= plot_summary_metric(
                ax, column="test_elapsed_secs", label="test_elapsed_seconds",
                color="#000000", marker="^", linestyle="-.",
            )
        elif panel_id == "round_time":
            drew |= plot_summary_metric(
                ax, column="communication_flare_send_round_total_time_seconds",
                label="communication_flare_send_round_total_time_seconds",
            )
        elif panel_id == "encrypted_transfer_time":
            # Plot each actual Communicator transfer separately. Do not sum
            # multiple task downloads into one round-level value: train and
            # evaluate_global are distinct server-to-client transfers.
            if not events.empty and {"phase", "operation", "communication_elapsed_seconds", "task_name"}.issubset(events.columns):
                transfer_seconds = pd.to_numeric(events["communication_elapsed_seconds"], errors="coerce")
                transfer_specs = (
                    ("nvflare_upload", "train", "SubmitUpdate to: server (train)", "#762A83", "D", "-"),
                    ("nvflare_download", "train", "Received from server: getTask=train", "#1B7837", "v", "--"),
                    ("nvflare_download", "evaluate_global", "Received from server: getTask=evaluate_global", "#2166AC", "s", ":"),
                )
                for operation, task_name, label, color, marker, linestyle in transfer_specs:
                    mask = (
                        phase_values.eq("nvflare_communication")
                        & operation_values.eq(operation)
                        & events["task_name"].astype(str).str.lower().eq(task_name)
                        & transfer_seconds.notna() & round_values.notna()
                    )
                    if mask.any():
                        rows = pd.DataFrame({
                            "round": round_values.loc[mask].astype(int),
                            "value": transfer_seconds.loc[mask],
                        }).sort_values("round")
                        ax.plot(
                            rows["round"], rows["value"], color=color, marker=marker,
                            markersize=5.5, linewidth=1.8, linestyle=linestyle,
                            label=label, markeredgecolor="white", markeredgewidth=0.35,
                            zorder=3,
                        )
                        drew = True
        elif panel_id == "he_time":
            # Keep subplot 3's existing HE timing behavior unchanged: sum all
            # encryption/decryption elapsed events assigned to each round.
            elapsed = pd.to_numeric(
                events.get("elapsed_seconds", pd.Series(index=events.index, dtype=float)),
                errors="coerce",
            )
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
        elif panel_id == "receive_time":
            drew |= plot_summary_metric(
                ax, column="communication_flare_receive_elapsed_seconds",
                label="Application-level receive handoff (s)",
            )
        elif panel_id == "send_time":
            drew |= plot_summary_metric(
                ax, column="communication_flare_send_elapsed_seconds",
                label="Application-level send handoff (s)",
            )
        elif panel_id == "ack_time":
            drew |= plot_summary_metric(
                ax, column="heldout_evaluation_ack_flare_send_elapsed_seconds",
                label="Held-out evaluation acknowledgement (s)",
            )
        elif panel_id == "cpu_peak":
            drew |= plot_summary_metric(
                ax, column="training_run_epoch_cpu_memory_peak",
                label="training_run_epoch_cpu_memory_peak",
                color="#2166AC", marker="o", linestyle="-",
            ) or plot_summary_metric(
                ax, column="training_run_epoch_cpu_memory_peak_mb",
                label="training_run_epoch_cpu_memory_peak_mb",
                color="#2166AC", marker="o", linestyle="-",
            )
            drew |= plot_summary_metric(
                ax, column="validation_run_epoch_cpu_memory_peak",
                label="validation_run_epoch_cpu_memory_peak",
                color="#E08214", marker="s", linestyle="--",
            ) or plot_summary_metric(
                ax, column="validation_run_epoch_cpu_memory_peak_mb",
                label="validation_run_epoch_cpu_memory_peak_mb",
                color="#E08214", marker="s", linestyle="--",
            )
        elif panel_id == "gpu_peak_allocated":
            drew |= plot_summary_metric(
                ax, column="training_run_epoch_gpu_memory_peak_allocated",
                label="training_run_epoch_gpu_memory_peak_allocated",
                color="#2166AC", marker="o", linestyle="-",
            ) or plot_summary_metric(
                ax, column="training_run_epoch_gpu_memory_peak_allocated_mb",
                label="training_run_epoch_gpu_memory_peak_allocated_mb",
                color="#2166AC", marker="o", linestyle="-",
            )
            drew |= plot_summary_metric(
                ax, column="validation_run_epoch_gpu_memory_peak_allocated",
                label="validation_run_epoch_gpu_memory_peak_allocated",
                color="#E08214", marker="s", linestyle="--",
            ) or plot_summary_metric(
                ax, column="validation_run_epoch_gpu_memory_peak_allocated_mb",
                label="validation_run_epoch_gpu_memory_peak_allocated_mb",
                color="#E08214", marker="s", linestyle="--",
            )
        elif panel_id == "encrypted_payload_size":
            # Actual Communicator payload for each individual transfer, in decimal MB.
            # Keep task types separate; do not add two distinct downloads.
            if not events.empty and {"phase", "operation", "communication_payload_mb", "task_name"}.issubset(events.columns):
                payload_mb = pd.to_numeric(events["communication_payload_mb"], errors="coerce")
                transfer_specs = (
                    ("nvflare_upload", "train", "SubmitUpdate to: server (train)", "#762A83", "D", "-"),
                    ("nvflare_download", "train", "Received from server: getTask=train", "#1B7837", "v", "--"),
                    ("nvflare_download", "evaluate_global", "Received from server: getTask=evaluate_global", "#2166AC", "s", ":"),
                )
                for operation, task_name, label, color, marker, linestyle in transfer_specs:
                    mask = (
                        phase_values.eq("nvflare_communication")
                        & operation_values.eq(operation)
                        & events["task_name"].astype(str).str.lower().eq(task_name)
                        & payload_mb.notna() & round_values.notna()
                    )
                    if mask.any():
                        rows = pd.DataFrame({
                            "round": round_values.loc[mask].astype(int),
                            "value": payload_mb.loc[mask],
                        }).sort_values("round")
                        ax.plot(
                            rows["round"], rows["value"], color=color, marker=marker,
                            markersize=5.5, linewidth=1.8, linestyle=linestyle,
                            label=label, markeredgecolor="white", markeredgewidth=0.35,
                            zorder=3,
                        )
                        drew = True

        ax.set_title(title, fontsize=14, pad=9, weight="semibold")
        ax.set_ylabel(unit, fontsize=11)
        ax.set_xlabel("Federated round", fontsize=11)
        if panel_id == "phase_time":
            ax.set_ylim(0, 500)
        elif panel_id == "encrypted_transfer_time":
            # UPMC reaches ~784 s for SubmitUpdate; 900 s also covers Moffitt.
            ax.set_ylim(0, 900)
        elif panel_id == "receive_time":
            ax.set_ylim(0, 6e-5)
        elif panel_id in {"send_time", "ack_time"}:
            ax.set_ylim(0, 0.005)
        elif panel_id == "encrypted_payload_size":
            ax.set_ylim(0, 2200)
        elif panel_id == "he_time":
            # Allow for the per-round sum of multiple HE operations in UPMC.
            ax.set_ylim(0, 25)
        elif panel_id == "cpu_peak":
            # UPMC CPU peak reaches ~21.2 GB.
            ax.set_ylim(0, 25000)
        elif panel_id == "gpu_peak_allocated":
            # Shared range accommodates both UPMC and Moffitt allocated GPU peaks.
            ax.set_ylim(0, 25000)
        known_rounds = sorted(round_values.dropna().astype(int).unique())
        if known_rounds:
            ax.set_xticks(known_rounds)
        ax.tick_params(axis="both", labelsize=9)
        ax.grid(axis="y", alpha=0.25, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        if drew:
            ax.legend(frameon=False, fontsize=8.2, loc="best", ncol=1)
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
