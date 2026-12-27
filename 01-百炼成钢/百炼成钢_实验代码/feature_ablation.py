"""Causal feature ablation for the industrial dual-target forecasting task.

Each bundle adds only transformations of information available at reference_time.
The script evaluates the base 449 features, three focused feature groups, and
their combination using the same expanding July--October validation as the
existing tuned CatBoost model.  It writes a submission from the best OOF
feature bundle separately for each target.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from train_competitive import add_competition_features, build_folds, wmape
from train_submission import TARGETS, build_features, read_inputs
from tune_catboost import CANDIDATES, ITERATIONS, SEED, make_model, recency_weights


COMPONENTS = {
    "target_output": (("shallow_60", 0.7), ("recent_60", 0.3)),
    "target_duration": (("recent_45", 0.9), ("shallow_60", 0.1)),
}


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / (denominator.abs() + 1e-6)


def enhanced_feature_bundles(base: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return causally valid feature sets for a focused ablation study."""
    process_additions: dict[str, pd.Series] = {}
    for index in range(1, 17):
        column = f"process_f{index:02d}"
        mean_6 = base[f"process_6h_{column}_mean"]
        mean_24 = base[f"process_24h_{column}_mean"]
        mean_72 = base[f"process_72h_{column}_mean"]
        std_6 = base[f"process_6h_{column}_std"]
        std_72 = base[f"process_72h_{column}_std"]
        range_6 = base[f"process_6h_{column}_max"] - base[f"process_6h_{column}_min"]
        range_72 = base[f"process_72h_{column}_max"] - base[f"process_72h_{column}_min"]
        process_additions[f"{column}_mean_6_minus_24"] = mean_6 - mean_24
        process_additions[f"{column}_mean_24_minus_72"] = mean_24 - mean_72
        process_additions[f"{column}_std_6_to_72_ratio"] = safe_ratio(std_6, std_72)
        process_additions[f"{column}_range_6_to_72_ratio"] = safe_ratio(range_6, range_72)
        process_additions[f"{column}_position_6h"] = safe_ratio(
            base[column] - base[f"process_6h_{column}_min"], range_6
        )
        process_additions[f"{column}_position_24h"] = safe_ratio(
            base[column] - base[f"process_24h_{column}_min"],
            base[f"process_24h_{column}_max"] - base[f"process_24h_{column}_min"],
        )

    event_additions: dict[str, pd.Series] = {
        "event_age_log_hours": np.log1p(base["event_age_minutes"].clip(lower=0) / 60.0),
        "event_gap_log_hours": np.log1p(base["event_gap_minutes"].clip(lower=0) / 60.0),
        "event_count_3_of_24": safe_ratio(base["event_3h_count"], base["event_24h_count"]),
        "event_count_12_of_72": safe_ratio(base["event_12h_count"], base["event_72h_count"]),
    }
    for hours in (3, 12, 24, 72):
        count = base[f"event_{hours}h_count"]
        event_additions[f"event_{hours}h_rate"] = count / float(hours)
        for index in range(1, 6):
            column = f"event_f{index:02d}"
            mean = base[f"event_{hours}h_{column}_mean"]
            event_additions[f"event_{hours}h_{column}_sum"] = np.where(
                count > 0, count * mean, 0.0
            )

    history_additions: dict[str, pd.Series] = {
        "history_age_log_hours": np.log1p(base["history_age_minutes"].clip(lower=0) / 60.0),
        "batch_minus_completed_count": base["batch_number"] - base["completed_batch_count"],
        "completed_per_elapsed_day": safe_ratio(base["completed_batch_count"], base["elapsed_days"] + 1.0),
    }
    for target in TARGETS:
        last = base[f"history_last_{target}"]
        mean_3 = base[f"history_{target}_mean_3"]
        mean_10 = base[f"history_{target}_mean_10"]
        mean_30 = base[f"history_{target}_mean_30"]
        history_additions[f"history_{target}_last_minus_mean_3"] = last - mean_3
        history_additions[f"history_{target}_last_minus_mean_10"] = last - mean_10
        history_additions[f"history_{target}_mean_3_minus_10"] = mean_3 - mean_10
        history_additions[f"history_{target}_last_to_mean_30"] = safe_ratio(last, mean_30)
        history_additions[f"history_{target}_std_3_to_mean_3"] = safe_ratio(
            base[f"history_{target}_std_3"], mean_3
        )
        history_additions[f"history_{target}_std_10_to_mean_10"] = safe_ratio(
            base[f"history_{target}_std_10"], mean_10
        )
    for suffix in ("last", "mean_3", "mean_10", "mean_30"):
        if suffix == "last":
            output_column = "history_last_target_output"
            duration_column = "history_last_target_duration"
        else:
            output_column = f"history_target_output_{suffix}"
            duration_column = f"history_target_duration_{suffix}"
        history_additions[f"history_output_per_duration_{suffix}"] = safe_ratio(
            base[output_column], base[duration_column]
        )

    process_frame = pd.DataFrame(process_additions, index=base.index)
    event_frame = pd.DataFrame(event_additions, index=base.index)
    history_frame = pd.DataFrame(history_additions, index=base.index)
    all_extra = pd.concat([process_frame, event_frame, history_frame], axis=1)
    bundles = {
        "base": base,
        "process_dynamics": pd.concat([base, process_frame], axis=1),
        "event_pressure": pd.concat([base, event_frame], axis=1),
        "history_dynamics": pd.concat([base, history_frame], axis=1),
        "all_enhanced": pd.concat([base, all_extra], axis=1),
    }
    return {
        name: values.replace([np.inf, -np.inf], np.nan).copy()
        for name, values in bundles.items()
    }


def tuned_fold_prediction(
    x_train: np.ndarray,
    y_train: np.ndarray,
    time_train: pd.Series,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    target: str,
    seed: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """Use the prior tuned two-CatBoost blend with fold-local early stopping."""
    prediction = np.zeros(len(x_valid))
    best_iterations: dict[str, int] = {}
    for component_number, (name, component_weight) in enumerate(COMPONENTS[target]):
        candidate = CANDIDATES[name]
        weights = recency_weights(time_train, candidate["half_life_days"])
        model = make_model(
            candidate,
            seed=seed + component_number * 101,
            iterations=ITERATIONS,
            use_best_model=True,
        )
        model.fit(x_train, y_train, sample_weight=weights, eval_set=(x_valid, y_valid))
        prediction += component_weight * model.predict(x_valid)
        iteration = model.get_best_iteration()
        best_iterations[name] = ITERATIONS if iteration < 0 else iteration + 1
    return prediction, best_iterations


def evaluate_bundles(feature_sets: dict[str, pd.DataFrame], train: pd.DataFrame):
    actual = train[TARGETS].to_numpy(dtype=float)
    values = {name: frame.to_numpy(dtype=float) for name, frame in feature_sets.items()}
    folds = build_folds(train["reference_time"])
    oof = {
        target: {bundle: np.full(len(train), np.nan) for bundle in feature_sets}
        for target in TARGETS
    }
    best_iterations = {
        target: {
            bundle: {component: [] for component, _ in COMPONENTS[target]}
            for bundle in feature_sets
        }
        for target in TARGETS
    }

    for fold_number, (label, train_index, valid_index) in enumerate(folds, start=1):
        print(f"Fold {fold_number}/{len(folds)}: validation month {label} ({len(valid_index)} rows)")
        for bundle_number, (bundle, matrix) in enumerate(values.items()):
            errors = []
            for target_index, target in enumerate(TARGETS):
                prediction, iterations = tuned_fold_prediction(
                    matrix[train_index],
                    actual[train_index, target_index],
                    train.loc[train_index, "reference_time"],
                    matrix[valid_index],
                    actual[valid_index, target_index],
                    target,
                    SEED + fold_number * 1000 + bundle_number * 100 + target_index * 10,
                )
                oof[target][bundle][valid_index] = prediction
                for component, iteration in iterations.items():
                    best_iterations[target][bundle][component].append(iteration)
                errors.append(wmape(actual[valid_index, target_index], prediction))
            print(f"  {bundle:17s} output={errors[0]:.4f} duration={errors[1]:.4f}")

    selection = {}
    rows = []
    for target_index, target in enumerate(TARGETS):
        scores = {}
        for bundle in feature_sets:
            observed = np.isfinite(oof[target][bundle])
            score = wmape(actual[observed, target_index], oof[target][bundle][observed])
            scores[bundle] = score
            row: dict[str, str | float | int] = {"target": target, "bundle": bundle, "wmape": score}
            for component, _ in COMPONENTS[target]:
                row[f"median_iterations_{component}"] = int(
                    np.median(best_iterations[target][bundle][component])
                )
            rows.append(row)
        selected_bundle = min(scores, key=scores.get)
        selection[target] = selected_bundle
        print(f"Selected {target}: {selected_bundle} (OOF WMAPE={scores[selected_bundle]:.4f})")

    combined_score = max(
        0.0,
        100.0 * (1.0 - np.mean([scores_for_target(selection, oof, actual, target, i) for i, target in enumerate(TARGETS)])),
    )
    print(f"Selected-feature rolling validation score: {combined_score:.2f}")
    return selection, best_iterations, pd.DataFrame(rows).sort_values(["target", "wmape"])


def scores_for_target(
    selection: dict[str, str],
    oof: dict[str, dict[str, np.ndarray]],
    actual: np.ndarray,
    target: str,
    target_index: int,
) -> float:
    prediction = oof[target][selection[target]]
    observed = np.isfinite(prediction)
    return wmape(actual[observed, target_index], prediction[observed])


def final_predictions(
    train_sets: dict[str, pd.DataFrame],
    test_sets: dict[str, pd.DataFrame],
    train: pd.DataFrame,
    selection: dict[str, str],
    best_iterations: dict,
) -> np.ndarray:
    prediction = np.zeros((len(next(iter(test_sets.values()))), len(TARGETS)))
    for target_index, target in enumerate(TARGETS):
        bundle = selection[target]
        x_train = train_sets[bundle].to_numpy(dtype=float)
        x_test = test_sets[bundle].to_numpy(dtype=float)
        target_prediction = np.zeros(len(x_test))
        for component_number, (name, component_weight) in enumerate(COMPONENTS[target]):
            candidate = CANDIDATES[name]
            iterations = max(80, int(np.median(best_iterations[target][bundle][name])))
            weights = recency_weights(train["reference_time"], candidate["half_life_days"])
            seed_predictions = []
            for seed_offset in (0, 101, 303):
                model = make_model(
                    candidate,
                    seed=SEED + target_index * 1000 + component_number * 100 + seed_offset,
                    iterations=iterations,
                    use_best_model=False,
                )
                model.fit(x_train, train[target], sample_weight=weights)
                seed_predictions.append(model.predict(x_test))
            target_prediction += component_weight * np.mean(seed_predictions, axis=0)
            print(
                f"Final {target}: {bundle} / {name} × {component_weight:.1f}, "
                f"iterations={iterations}"
            )
        prediction[:, target_index] = target_prediction
    lower = train[TARGETS].quantile(0.005).to_numpy()
    upper = train[TARGETS].quantile(0.995).to_numpy()
    return np.clip(prediction, lower, upper)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result_features.csv"))
    parser.add_argument("--summary", type=Path, default=Path("feature_ablation_summary.csv"))
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    train, test, process, events, history = read_inputs(args.data_dir)
    all_samples = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    print("Building causal base feature matrix...")
    base_features = add_competition_features(build_features(all_samples, process, events, history))
    all_sets = enhanced_feature_bundles(base_features)
    for name, frame in all_sets.items():
        print(f"Feature bundle {name}: {frame.shape[1]} columns")
    train_sets = {name: frame.iloc[: len(train)].reset_index(drop=True) for name, frame in all_sets.items()}
    test_sets = {name: frame.iloc[len(train) :].reset_index(drop=True) for name, frame in all_sets.items()}

    selection, best_iterations, summary = evaluate_bundles(train_sets, train)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, encoding="utf-8", float_format="%.6f")
    print(f"Wrote feature ablation summary to {args.summary}")

    prediction = final_predictions(train_sets, test_sets, train, selection, best_iterations)
    submission = pd.DataFrame(
        {
            "sample_id": test["sample_id"].to_numpy(),
            "pred_output": prediction[:, 0],
            "pred_duration": prediction[:, 1],
        }
    )
    if len(submission) != len(test) or submission["sample_id"].duplicated().any():
        raise ValueError("Submission IDs are missing or duplicated.")
    if submission.isna().any().any() or not np.isfinite(submission.iloc[:, 1:].to_numpy()).all():
        raise ValueError("Submission contains missing or non-finite predictions.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False, encoding="utf-8", float_format="%.3f")
    print(f"Wrote {len(submission)} predictions to {args.output}")
    print(submission.describe().loc[["min", "mean", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
