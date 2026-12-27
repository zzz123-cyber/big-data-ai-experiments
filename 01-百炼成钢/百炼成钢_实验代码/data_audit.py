"""Reproducible quality audit for the course competition input tables.

Checks missing values, exact duplicates, documented identifier uniqueness,
timestamp coverage/gaps, train--history relationships, and submission schema.
It never changes the source files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def add_row(
    rows: list[dict[str, str | int | float]],
    section: str,
    table: str,
    check: str,
    status: str,
    value: str | int | float,
    details: str,
) -> None:
    rows.append(
        {
            "section": section,
            "table": table,
            "check": check,
            "status": status,
            "value": value,
            "details": details,
        }
    )


def audit_table(
    rows: list[dict[str, str | int | float]],
    name: str,
    frame: pd.DataFrame,
    key_columns: tuple[str, ...],
    time_columns: tuple[str, ...],
) -> None:
    add_row(rows, "structure", name, "row_count", "PASS", len(frame), f"{len(frame.columns)} columns")
    exact_duplicates = int(frame.duplicated().sum())
    add_row(
        rows,
        "duplicates",
        name,
        "exact_duplicate_rows",
        "PASS" if exact_duplicates == 0 else "WARN",
        exact_duplicates,
        "Rows identical across every column.",
    )
    for column in frame.columns:
        missing = int(frame[column].isna().sum())
        ratio = missing / len(frame) if len(frame) else np.nan
        add_row(
            rows,
            "missing_values",
            name,
            f"missing:{column}",
            "PASS" if missing == 0 else "WARN",
            missing,
            f"{ratio:.2%} of rows",
        )
    for column in key_columns:
        duplicate_keys = int(frame[column].duplicated().sum())
        add_row(
            rows,
            "duplicates",
            name,
            f"duplicate_key:{column}",
            "PASS" if duplicate_keys == 0 else "FAIL",
            duplicate_keys,
            "Documented record identifier should be unique.",
        )
    for column in time_columns:
        non_null = frame[column].dropna()
        is_ordered = bool(non_null.is_monotonic_increasing)
        add_row(
            rows,
            "time_range",
            name,
            f"range:{column}",
            "PASS" if len(non_null) else "FAIL",
            f"{non_null.min()} to {non_null.max()}" if len(non_null) else "n.a.",
            f"ordered_in_file={is_ordered}",
        )


def audit_process_time(
    rows: list[dict[str, str | int | float]], process: pd.DataFrame
) -> None:
    timestamp = process["timestamp"].dropna().sort_values()
    duplicate_timestamps = int(timestamp.duplicated().sum())
    add_row(
        rows,
        "time_integrity",
        "process_hourly.csv",
        "duplicate_timestamp",
        "PASS" if duplicate_timestamps == 0 else "FAIL",
        duplicate_timestamps,
        "Hourly process timestamp is the table key.",
    )
    unique_timestamp = timestamp.drop_duplicates()
    expected_hours = int(((unique_timestamp.max() - unique_timestamp.min()) / pd.Timedelta(hours=1)) + 1)
    missing_hours = expected_hours - len(unique_timestamp)
    gaps = unique_timestamp.diff().dropna() > pd.Timedelta(hours=1)
    add_row(
        rows,
        "time_integrity",
        "process_hourly.csv",
        "hourly_grid_gaps",
        "PASS" if missing_hours == 0 else "WARN",
        missing_hours,
        f"expected={expected_hours}, observed_unique={len(unique_timestamp)}, intervals_over_1h={int(gaps.sum())}",
    )


def audit_cross_table(
    rows: list[dict[str, str | int | float]],
    train: pd.DataFrame,
    test: pd.DataFrame,
    process: pd.DataFrame,
    events: pd.DataFrame,
    history: pd.DataFrame,
) -> None:
    train_ids = set(train["sample_id"])
    test_ids = set(test["sample_id"])
    train_batches = set(train["batch_id"])
    test_batches = set(test["batch_id"])
    history_ids = set(history["sample_id"])
    history_batches = set(history["batch_id"])
    for label, overlap in (
        ("sample_id", train_ids & test_ids),
        ("batch_id", train_batches & test_batches),
    ):
        add_row(
            rows,
            "cross_table",
            "samples_train.csv + samples_test.csv",
            f"train_test_overlap:{label}",
            "PASS" if not overlap else "FAIL",
            len(overlap),
            "Train and hidden-label test records must be disjoint.",
        )
    unmatched_history_ids = train_ids ^ history_ids
    unmatched_history_batches = train_batches ^ history_batches
    add_row(
        rows,
        "cross_table",
        "samples_train.csv + history.csv",
        "matching_sample_ids",
        "PASS" if not unmatched_history_ids else "WARN",
        len(unmatched_history_ids),
        "Symmetric difference of train and history sample_id sets.",
    )
    add_row(
        rows,
        "cross_table",
        "samples_train.csv + history.csv",
        "matching_batch_ids",
        "PASS" if not unmatched_history_batches else "WARN",
        len(unmatched_history_batches),
        "Symmetric difference of train and history batch_id sets.",
    )
    add_row(
        rows,
        "leakage_risk",
        "history.csv",
        "same_row_labels_present",
        "INFO",
        len(train_ids & history_ids),
        "History contains train sample IDs and targets. Never join current sample_id/batch_id directly; use only end_time <= reference_time.",
    )

    ended_before_reference = int((history["end_time"] <= history["reference_time"]).sum())
    duration_delta = (
        (history["end_time"] - history["reference_time"]).dt.total_seconds() / 60.0
        - history["target_duration"]
    )
    duration_mismatch = int((duration_delta.abs() > 1e-6).sum())
    add_row(
        rows,
        "time_integrity",
        "history.csv",
        "end_time_after_own_reference_time",
        "PASS" if ended_before_reference == 0 else "FAIL",
        ended_before_reference,
        "Each stored batch must finish after its own reference_time.",
    )
    add_row(
        rows,
        "time_integrity",
        "history.csv",
        "duration_matches_end_minus_reference",
        "PASS" if duration_mismatch == 0 else "WARN",
        duration_mismatch,
        f"maximum absolute difference={duration_delta.abs().max():.6f} minutes",
    )

    process_start, process_end = process["timestamp"].min(), process["timestamp"].max()
    for name, sample in (("samples_train.csv", train), ("samples_test.csv", test)):
        before = int((sample["reference_time"] < process_start).sum())
        after = int((sample["reference_time"] > process_end).sum())
        trailing_minutes = max(
            0.0,
            (sample["reference_time"].max() - process_end).total_seconds() / 60.0,
        )
        add_row(
            rows,
            "time_coverage",
            name,
            "reference_time_within_process_range",
            "FAIL" if before else ("WARN" if after else "PASS"),
            before + after,
            f"before_process_start={before}, after_process_end={after}, max_trailing_minutes={trailing_minutes:.1f}. "
            "A later reference_time can safely use the final earlier hourly observation.",
        )
    add_row(
        rows,
        "time_coverage",
        "event_records.csv",
        "event_range",
        "INFO",
        f"{events['event_time'].min()} to {events['event_time'].max()}",
        "Events are irregular. Feature construction filters every event by each sample reference_time.",
    )


def audit_submission_template(
    rows: list[dict[str, str | int | float]], data_dir: Path
) -> None:
    templates = sorted(data_dir.glob("result_template*.csv"))
    if not templates:
        add_row(rows, "submission", "template", "template_file_found", "WARN", 0, "No result_template*.csv found.")
        return
    template = pd.read_csv(templates[0])
    required = ["sample_id", "pred_output", "pred_duration"]
    matches = template.columns.tolist() == required
    add_row(
        rows,
        "submission",
        templates[0].name,
        "required_column_order",
        "PASS" if matches else "FAIL",
        ",".join(template.columns),
        "Expected sample_id,pred_output,pred_duration",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("data_audit_summary.csv"))
    args = parser.parse_args()
    data_dir = args.data_dir
    train = pd.read_csv(data_dir / "samples_train.csv", parse_dates=["reference_time"])
    test = pd.read_csv(data_dir / "samples_test.csv", parse_dates=["reference_time"])
    process = pd.read_csv(data_dir / "process_hourly.csv", parse_dates=["timestamp"])
    events = pd.read_csv(data_dir / "event_records.csv", parse_dates=["event_time"])
    history = pd.read_csv(
        data_dir / "history.csv", parse_dates=["reference_time", "end_time"]
    )

    rows: list[dict[str, str | int | float]] = []
    audit_table(rows, "samples_train.csv", train, ("sample_id", "batch_id"), ("reference_time",))
    audit_table(rows, "samples_test.csv", test, ("sample_id", "batch_id"), ("reference_time",))
    audit_table(rows, "process_hourly.csv", process, (), ("timestamp",))
    audit_table(rows, "event_records.csv", events, (), ("event_time",))
    audit_table(
        rows,
        "history.csv",
        history,
        ("sample_id", "batch_id"),
        ("reference_time", "end_time"),
    )
    audit_process_time(rows, process)
    audit_cross_table(rows, train, test, process, events, history)
    audit_submission_template(rows, data_dir)

    report = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output, index=False, encoding="utf-8", float_format="%.6f")
    problem_rows = report[report["status"].isin(["WARN", "FAIL"])]
    print(f"Wrote {len(report)} audit checks to {args.output}")
    print(f"PASS={(report['status'] == 'PASS').sum()}, WARN={(report['status'] == 'WARN').sum()}, FAIL={(report['status'] == 'FAIL').sum()}, INFO={(report['status'] == 'INFO').sum()}")
    if len(problem_rows):
        print("Warnings/failures:")
        print(problem_rows[["table", "check", "status", "value", "details"]].to_string(index=False))
    else:
        print("No WARN or FAIL checks.")


if __name__ == "__main__":
    main()
