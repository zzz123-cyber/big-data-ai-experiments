"""Evaluate compact causal first-difference features for the CatBoost baseline.

The added features describe how each hourly process signal changed before a
batch's reference_time.  They use only the current and preceding process
hours, never a reading after the prediction boundary.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from domain_feature_ablation import evaluate_feature_sets, final_submission
from feature_ablation import enhanced_feature_bundles
from train_competitive import add_competition_features
from train_submission import TARGETS, build_features, read_inputs


def process_difference_features(samples: pd.DataFrame, process: pd.DataFrame) -> pd.DataFrame:
    """Return 64 causal process-change features aligned to reference_time.

    For every process signal, this includes the most recent one-hour change,
    signed short/medium-term changes, and recent absolute movement.  The
    rolling calculations are made on the hourly series before the as-of join.
    """
    ordered = process.sort_values("timestamp").copy()
    signal_columns = [column for column in ordered.columns if column != "timestamp"]
    indexed = ordered.set_index("timestamp")[signal_columns]
    one_hour_difference = indexed.diff()

    additions = pd.DataFrame(index=indexed.index)
    for column in signal_columns:
        difference = one_hour_difference[column]
        additions[f"diff_{column}_1h"] = difference
        additions[f"diff_{column}_mean_6h"] = difference.rolling(
            "6h", min_periods=2, closed="both"
        ).mean()
        additions[f"diff_{column}_abs_mean_6h"] = difference.abs().rolling(
            "6h", min_periods=2, closed="both"
        ).mean()
        additions[f"diff_{column}_mean_24h"] = difference.rolling(
            "24h", min_periods=2, closed="both"
        ).mean()

    prepared = additions.reset_index()
    left = samples[["reference_time"]].copy()
    left["_row_order"] = np.arange(len(left))
    joined = pd.merge_asof(
        left.sort_values("reference_time"),
        prepared,
        left_on="reference_time",
        right_on="timestamp",
        direction="backward",
    )
    return (
        joined.sort_values("_row_order")
        .drop(columns=["reference_time", "timestamp", "_row_order"])
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result_difference_features.csv"))
    parser.add_argument(
        "--summary", type=Path, default=Path("difference_feature_ablation_summary.csv")
    )
    parser.add_argument(
        "--feature-list", type=Path, default=Path("difference_selected_feature_list.csv")
    )
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    train, test, process, events, history = read_inputs(args.data_dir)
    all_samples = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    print("Building causal history_dynamics baseline and process-difference features...")
    base = add_competition_features(build_features(all_samples, process, events, history))
    baseline = enhanced_feature_bundles(base)["history_dynamics"]
    differences = process_difference_features(all_samples, process)
    feature_sets = {
        "baseline": baseline,
        "process_differences": pd.concat([baseline, differences], axis=1),
    }
    feature_sets = {
        name: frame.replace([np.inf, -np.inf], np.nan).copy()
        for name, frame in feature_sets.items()
    }
    for name, frame in feature_sets.items():
        print(f"Feature bundle {name}: {frame.shape[1]} columns")

    train_sets = {
        name: frame.iloc[: len(train)].reset_index(drop=True) for name, frame in feature_sets.items()
    }
    test_sets = {
        name: frame.iloc[len(train) :].reset_index(drop=True) for name, frame in feature_sets.items()
    }
    selection, iteration_history, summary = evaluate_feature_sets(train_sets, train)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, encoding="utf-8", float_format="%.6f")
    print(f"Wrote difference-feature summary to {args.summary}")

    submission, feature_list = final_submission(
        train_sets, test_sets, train, test, selection, iteration_history
    )
    if len(submission) != len(test) or submission["sample_id"].duplicated().any():
        raise ValueError("Submission IDs are missing or duplicated.")
    if submission.isna().any().any() or not np.isfinite(submission.iloc[:, 1:].to_numpy()).all():
        raise ValueError("Submission contains missing or non-finite predictions.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False, encoding="utf-8", float_format="%.3f")
    feature_list.to_csv(args.feature_list, index=False, encoding="utf-8", float_format="%.8f")
    print(f"Wrote {len(submission)} predictions to {args.output}")
    print(f"Wrote selected feature list to {args.feature_list}")
    print(submission.describe().loc[["min", "mean", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
