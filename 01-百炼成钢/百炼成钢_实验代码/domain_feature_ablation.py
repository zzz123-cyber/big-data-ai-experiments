"""Test small, causal domain-inspired feature groups for the CatBoost solution.

The script preserves the current history_dynamics CatBoost baseline and tests
three additions independently and together:

* prior completed batches' auxiliary process measurements;
* recent start/completion pressure from both production lines;
* explicit plant-zero / recovery indicators from the hourly process stream.

Every lookup is bounded by the sample's reference_time.  Feature importance
for target_duration is learned inside each chronological training fold, so a
validation month never affects its own feature selection.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from feature_ablation import COMPONENTS, enhanced_feature_bundles, tuned_fold_prediction
from select_features_catboost import combined_score, rank_features
from train_competitive import add_competition_features, build_folds, wmape
from train_submission import TARGETS, build_features, read_inputs
from tune_catboost import CANDIDATES, SEED, recency_weights, make_model


# Retain the feature-selection decision from the current 84.08 baseline.  A
# candidate needs a visible OOF gain before it replaces that baseline, rather
# than winning because of a negligible model-selection fluctuation.
DURATION_FEATURE_COUNT = 360
MIN_WMAPE_GAIN = 0.0010


def _asof_history_features(
    samples: pd.DataFrame,
    history: pd.DataFrame,
    signals: dict[str, pd.Series],
    prefix: str,
) -> pd.DataFrame:
    """Join rolling same-line history signals available by each reference time."""
    prepared = history[["line_id", "end_time"]].copy()
    for name, values in signals.items():
        prepared[name] = values.to_numpy(dtype=float)
        grouped = prepared.groupby("line_id")[name]
        prepared[f"{prefix}_{name}_last"] = prepared[name]
        for window in (3, 10):
            prepared[f"{prefix}_{name}_mean_{window}"] = grouped.transform(
                lambda value: value.rolling(window, min_periods=1).mean()
            )
            prepared[f"{prefix}_{name}_std_{window}"] = grouped.transform(
                lambda value: value.rolling(window, min_periods=2).std()
            )
        prepared[f"{prefix}_{name}_trend_3_10"] = (
            prepared[f"{prefix}_{name}_mean_3"] - prepared[f"{prefix}_{name}_mean_10"]
        )

    feature_columns = [
        column
        for column in prepared.columns
        if column not in {"line_id", "end_time", *signals.keys()}
    ]
    pieces = []
    indexed_samples = samples[["line_id", "reference_time"]].copy()
    indexed_samples["_row_order"] = np.arange(len(indexed_samples))
    for line in sorted(indexed_samples["line_id"].unique()):
        left = indexed_samples.loc[indexed_samples["line_id"] == line].sort_values("reference_time")
        right = prepared.loc[prepared["line_id"] == line, ["end_time", *feature_columns]].sort_values(
            "end_time"
        )
        joined = pd.merge_asof(
            left,
            right,
            left_on="reference_time",
            right_on="end_time",
            direction="backward",
        )
        pieces.append(joined.drop(columns=["line_id", "reference_time", "end_time"]))
    result = pd.concat(pieces, ignore_index=True).sort_values("_row_order")
    return result.drop(columns="_row_order").reset_index(drop=True)


def auxiliary_history_features(samples: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Describe prior batches' internal phase durations and historical efficiency."""
    aux_duration_01 = history["aux_duration_01"].astype(float)
    aux_duration_02 = history["aux_duration_02"].astype(float)
    aux_count_01 = history["aux_count_01"].astype(float)
    signals = {
        "aux_duration_01": aux_duration_01,
        "aux_duration_02": aux_duration_02,
        "aux_count_01": aux_count_01,
        "duration_after_aux_01": history["target_duration"].astype(float) - aux_duration_01,
        "output_per_aux_duration_01": history["target_output"].astype(float)
        / (aux_duration_01.abs() + 1e-6),
        "output_per_aux_count_01": history["target_output"].astype(float)
        / (aux_count_01.abs() + 1e-6),
    }
    return _asof_history_features(samples, history, signals, "aux_history")


def _window_count(source: np.ndarray, references: np.ndarray, hours: int, include_equal: bool) -> np.ndarray:
    """Count source times in [reference - hours, reference), or with equality."""
    side = "right" if include_equal else "left"
    right = np.searchsorted(source, references, side=side)
    left = np.searchsorted(source, references - np.timedelta64(hours, "h"), side="left")
    return (right - left).astype(float)


def _minutes_since_previous(source: np.ndarray, references: np.ndarray, include_equal: bool) -> np.ndarray:
    side = "right" if include_equal else "left"
    positions = np.searchsorted(source, references, side=side) - 1
    values = np.full(len(references), np.nan, dtype=float)
    present = positions >= 0
    values[present] = (
        (references[present] - source[positions[present]]) / np.timedelta64(1, "m")
    )
    return values


def line_load_features(samples: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Measure causal same-line and other-line operating pressure."""
    references = samples["reference_time"].to_numpy(dtype="datetime64[ns]")
    lines = samples["line_id"].to_numpy()
    start_times = references.copy()
    completion_times = history["end_time"].to_numpy(dtype="datetime64[ns]")
    completion_lines = history["line_id"].to_numpy()
    additions: dict[str, np.ndarray] = {}

    for hours in (6, 24, 72):
        global_starts = _window_count(np.sort(start_times), references, hours, include_equal=False)
        same_starts = np.zeros(len(samples), dtype=float)
        for line in sorted(set(lines)):
            mask = lines == line
            same_starts[mask] = _window_count(
                np.sort(start_times[mask]), references[mask], hours, include_equal=False
            )
        additions[f"load_same_line_starts_{hours}h"] = same_starts
        additions[f"load_other_line_starts_{hours}h"] = global_starts - same_starts

    for hours in (12, 24, 72):
        global_completions = _window_count(
            np.sort(completion_times), references, hours, include_equal=True
        )
        same_completions = np.zeros(len(samples), dtype=float)
        for line in sorted(set(lines)):
            mask = lines == line
            same_completions[mask] = _window_count(
                np.sort(completion_times[completion_lines == line]),
                references[mask],
                hours,
                include_equal=True,
            )
        additions[f"load_same_line_completions_{hours}h"] = same_completions
        additions[f"load_other_line_completions_{hours}h"] = global_completions - same_completions

    for line in sorted(set(lines)):
        mask = lines == line
        other_mask = lines != line
        additions.setdefault("load_minutes_since_same_start", np.full(len(samples), np.nan))[mask] = (
            _minutes_since_previous(np.sort(start_times[mask]), references[mask], include_equal=False)
        )
        additions.setdefault("load_minutes_since_other_start", np.full(len(samples), np.nan))[mask] = (
            _minutes_since_previous(np.sort(start_times[other_mask]), references[mask], include_equal=False)
        )
        same_completion_times = np.sort(completion_times[completion_lines == line])
        other_completion_times = np.sort(completion_times[completion_lines != line])
        additions.setdefault("load_minutes_since_same_completion", np.full(len(samples), np.nan))[mask] = (
            _minutes_since_previous(same_completion_times, references[mask], include_equal=True)
        )
        additions.setdefault("load_minutes_since_other_completion", np.full(len(samples), np.nan))[mask] = (
            _minutes_since_previous(other_completion_times, references[mask], include_equal=True)
        )

    additions["load_other_start_share_24h"] = additions["load_other_line_starts_24h"] / (
        additions["load_same_line_starts_24h"] + additions["load_other_line_starts_24h"] + 1.0
    )
    return pd.DataFrame(additions, index=samples.index)


def process_recovery_features(samples: pd.DataFrame, process: pd.DataFrame) -> pd.DataFrame:
    """Make plant-zero and post-zero recovery status explicit to the model."""
    sensor_columns = [column for column in process.columns if column != "timestamp"]
    timestamps = process["timestamp"].to_numpy(dtype="datetime64[ns]")
    references = samples["reference_time"].to_numpy(dtype="datetime64[ns]")
    zero_fraction = (process[sensor_columns].eq(0).sum(axis=1) / len(sensor_columns)).to_numpy(dtype=float)
    outage_times = timestamps[zero_fraction >= 0.75]
    additions: dict[str, np.ndarray] = {}
    for hours in (6, 24, 72):
        additions[f"recovery_zero_hours_{hours}h"] = _window_count(
            outage_times, references, hours, include_equal=True
        )

    current_position = np.searchsorted(timestamps, references, side="right") - 1
    current_zero_fraction = np.full(len(samples), np.nan, dtype=float)
    present = current_position >= 0
    current_zero_fraction[present] = zero_fraction[current_position[present]]
    additions["recovery_current_zero_fraction"] = current_zero_fraction
    additions["recovery_is_outage"] = (current_zero_fraction >= 0.75).astype(float)
    additions["recovery_hours_since_outage"] = _minutes_since_previous(
        outage_times, references, include_equal=True
    ) / 60.0
    additions["recovery_log_hours_since_outage"] = np.log1p(
        np.maximum(additions["recovery_hours_since_outage"], 0.0)
    )
    return pd.DataFrame(additions, index=samples.index)


def evaluate_feature_sets(
    feature_sets: dict[str, pd.DataFrame], train: pd.DataFrame
) -> tuple[dict[str, str], dict, pd.DataFrame]:
    """Compare all bundles with the exact current target-specific model policy."""
    values = {name: frame.to_numpy(dtype=float) for name, frame in feature_sets.items()}
    actual = train[TARGETS].to_numpy(dtype=float)
    folds = build_folds(train["reference_time"])
    oof = {target: {name: np.full(len(train), np.nan) for name in values} for target in TARGETS}
    iteration_history = {
        target: {
            name: {component: [] for component, _ in COMPONENTS[target]} for name in values
        }
        for target in TARGETS
    }
    rows: list[dict[str, object]] = []

    for fold_number, (label, train_index, valid_index) in enumerate(folds, start=1):
        print(f"Fold {fold_number}/{len(folds)}: validation month {label} ({len(valid_index)} rows)")
        for bundle, matrix in values.items():
            errors = []
            for target_index, target in enumerate(TARGETS):
                if target == "target_duration":
                    ranking, _ = rank_features(
                        matrix[train_index],
                        actual[train_index, target_index],
                        train.loc[train_index, "reference_time"],
                        target,
                        SEED + fold_number * 1000 + target_index * 101,
                    )
                    selected = np.sort(ranking[: min(DURATION_FEATURE_COUNT, matrix.shape[1])])
                else:
                    selected = np.arange(matrix.shape[1])
                prediction, iterations = tuned_fold_prediction(
                    matrix[train_index][:, selected],
                    actual[train_index, target_index],
                    train.loc[train_index, "reference_time"],
                    matrix[valid_index][:, selected],
                    actual[valid_index, target_index],
                    target,
                    SEED + fold_number * 1000 + 3 * 100 + target_index * 10,
                )
                oof[target][bundle][valid_index] = prediction
                for component, used_iterations in iterations.items():
                    iteration_history[target][bundle][component].append(used_iterations)
                errors.append(wmape(actual[valid_index, target_index], prediction))
                rows.append(
                    {
                        "scope": "fold",
                        "fold": label,
                        "target": target,
                        "bundle": bundle,
                        "feature_count": len(selected),
                        "wmape": errors[-1],
                    }
                )
            print(f"  {bundle:18s} output={errors[0]:.4f} duration={errors[1]:.4f}")

    selection: dict[str, str] = {}
    for target_index, target in enumerate(TARGETS):
        scores = {}
        for bundle in values:
            observed = np.isfinite(oof[target][bundle])
            error = wmape(actual[observed, target_index], oof[target][bundle][observed])
            scores[bundle] = error
            rows.append(
                {
                    "scope": "oof",
                    "fold": "all",
                    "target": target,
                    "bundle": bundle,
                    "feature_count": values[bundle].shape[1]
                    if target == "target_output"
                    else min(DURATION_FEATURE_COUNT, values[bundle].shape[1]),
                    "wmape": error,
                }
            )
        winner = min(scores, key=scores.get)
        baseline = scores["baseline"]
        selection[target] = winner if scores[winner] <= baseline - MIN_WMAPE_GAIN else "baseline"
        print(
            f"Selected {target}: {selection[target]} "
            f"(baseline={baseline:.4f}, best={winner} {scores[winner]:.4f})"
        )

    chosen_prediction = np.column_stack([oof[target][selection[target]] for target in TARGETS])
    observed = np.isfinite(chosen_prediction).all(axis=1)
    output_error, duration_error, score = combined_score(actual[observed], chosen_prediction[observed])
    print(
        f"Selected candidate-feature rolling validation: WMAPE output={output_error:.4f}, "
        f"duration={duration_error:.4f}, score={score:.2f}"
    )
    summary = pd.DataFrame(rows).sort_values(["scope", "fold", "target", "wmape"])
    return selection, iteration_history, summary


def final_submission(
    train_sets: dict[str, pd.DataFrame],
    test_sets: dict[str, pd.DataFrame],
    train: pd.DataFrame,
    test: pd.DataFrame,
    selection: dict[str, str],
    iteration_history: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit the selected target-specific bundle on all labelled rows."""
    targets = train[TARGETS].to_numpy(dtype=float)
    prediction = np.zeros((len(test), len(TARGETS)))
    feature_rows: list[dict[str, object]] = []

    for target_index, target in enumerate(TARGETS):
        bundle = selection[target]
        train_frame = train_sets[bundle]
        test_frame = test_sets[bundle]
        values = train_frame.to_numpy(dtype=float)
        test_values = test_frame.to_numpy(dtype=float)
        if target == "target_duration":
            ranking, importance = rank_features(
                values,
                targets[:, target_index],
                train["reference_time"],
                target,
                SEED + 9000 + target_index * 101,
            )
            selected = np.sort(ranking[: min(DURATION_FEATURE_COUNT, values.shape[1])])
        else:
            importance = np.full(values.shape[1], np.nan)
            ranking = np.arange(values.shape[1])
            selected = ranking
        selected_set = set(selected.tolist())
        for rank, column_index in enumerate(ranking, start=1):
            feature_rows.append(
                {
                    "target": target,
                    "bundle": bundle,
                    "rank": rank,
                    "feature": train_frame.columns[column_index],
                    "importance": importance[column_index],
                    "selected": column_index in selected_set,
                }
            )

        target_prediction = np.zeros(len(test), dtype=float)
        for component_number, (name, component_weight) in enumerate(COMPONENTS[target]):
            iterations = max(80, int(np.median(iteration_history[target][bundle][name])))
            candidate = CANDIDATES[name]
            print(
                f"Final {target}: {bundle} / top_{len(selected)} / {name} "
                f"× {component_weight:.1f}, iterations={iterations}"
            )
            seed_predictions = []
            for seed_offset in (0, 101, 303):
                model = make_model(
                    candidate,
                    seed=SEED + target_index * 1000 + component_number * 100 + seed_offset,
                    iterations=iterations,
                    use_best_model=False,
                )
                model.fit(
                    values[:, selected],
                    targets[:, target_index],
                    sample_weight=recency_weights(train["reference_time"], candidate["half_life_days"]),
                )
                seed_predictions.append(model.predict(test_values[:, selected]))
            target_prediction += component_weight * np.mean(seed_predictions, axis=0)
        prediction[:, target_index] = target_prediction

    lower = train[TARGETS].quantile(0.005).to_numpy()
    upper = train[TARGETS].quantile(0.995).to_numpy()
    prediction = np.clip(prediction, lower, upper)
    submission = pd.DataFrame(
        {
            "sample_id": test["sample_id"].to_numpy(),
            "pred_output": prediction[:, 0],
            "pred_duration": prediction[:, 1],
        }
    )
    return submission, pd.DataFrame(feature_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result_domain_features.csv"))
    parser.add_argument(
        "--summary", type=Path, default=Path("domain_feature_ablation_summary.csv")
    )
    parser.add_argument(
        "--feature-list", type=Path, default=Path("domain_selected_feature_list.csv")
    )
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    train, test, process, events, history = read_inputs(args.data_dir)
    all_samples = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    print("Building causal history_dynamics baseline and domain feature groups...")
    base = add_competition_features(build_features(all_samples, process, events, history))
    baseline = enhanced_feature_bundles(base)["history_dynamics"]
    aux = auxiliary_history_features(all_samples, history)
    load = line_load_features(all_samples, history)
    recovery = process_recovery_features(all_samples, process)
    feature_sets = {
        "baseline": baseline,
        "history_aux": pd.concat([baseline, aux], axis=1),
        "line_load": pd.concat([baseline, load], axis=1),
        "process_recovery": pd.concat([baseline, recovery], axis=1),
        "all_domain": pd.concat([baseline, aux, load, recovery], axis=1),
    }
    feature_sets = {
        name: frame.replace([np.inf, -np.inf], np.nan).copy()
        for name, frame in feature_sets.items()
    }
    for name, frame in feature_sets.items():
        print(f"Feature bundle {name}: {frame.shape[1]} columns")

    train_sets = {name: frame.iloc[: len(train)].reset_index(drop=True) for name, frame in feature_sets.items()}
    test_sets = {name: frame.iloc[len(train) :].reset_index(drop=True) for name, frame in feature_sets.items()}
    selection, iteration_history, summary = evaluate_feature_sets(train_sets, train)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, encoding="utf-8", float_format="%.6f")
    print(f"Wrote domain feature summary to {args.summary}")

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
