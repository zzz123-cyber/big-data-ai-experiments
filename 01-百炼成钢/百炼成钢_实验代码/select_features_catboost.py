"""Fold-safe feature selection for the history_dynamics CatBoost solution.

Feature importance is learned separately within the training portion of every
chronological fold.  The validation month never participates in selecting its
features.  The selected subsets are then scored with the same two-model,
two-component CatBoost blend used by feature_ablation.py.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from feature_ablation import COMPONENTS, enhanced_feature_bundles, tuned_fold_prediction
from train_competitive import add_competition_features, build_folds, wmape
from train_submission import TARGETS, build_features, read_inputs
from tune_catboost import CANDIDATES, ITERATIONS, SEED, make_model, recency_weights


SELECTOR_ITERATIONS = 350
SELECTOR_COMPONENT = {
    "target_output": "shallow_60",
    "target_duration": "recent_45",
}


def score(actual: np.ndarray, predicted: np.ndarray) -> float:
    return wmape(actual, predicted)


def combined_score(actual: np.ndarray, predictions: np.ndarray) -> tuple[float, float, float]:
    output_error = score(actual[:, 0], predictions[:, 0])
    duration_error = score(actual[:, 1], predictions[:, 1])
    value = max(0.0, 100.0 * (1.0 - 0.5 * output_error - 0.5 * duration_error))
    return output_error, duration_error, value


def rank_features(
    values: np.ndarray,
    target: np.ndarray,
    reference_time: pd.Series,
    target_name: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank features from labelled data available at a particular fit time."""
    candidate = CANDIDATES[SELECTOR_COMPONENT[target_name]]
    selector = make_model(
        candidate,
        seed=seed,
        iterations=SELECTOR_ITERATIONS,
        use_best_model=False,
    )
    selector.fit(
        values,
        target,
        sample_weight=recency_weights(reference_time, candidate["half_life_days"]),
    )
    importance = np.asarray(selector.get_feature_importance(), dtype=float)
    # Stable sort makes ties reproducible and preserves the original feature
    # order as the final tie-breaker.
    ranking = np.argsort(-importance, kind="stable")
    return ranking, importance


def parse_feature_counts(text: str, maximum: int) -> list[int]:
    try:
        counts = sorted({int(value.strip()) for value in text.split(",") if value.strip()})
    except ValueError as exc:
        raise ValueError("--feature-counts must be a comma-separated list of integers.") from exc
    if not counts or counts[0] < 10 or counts[-1] > maximum:
        raise ValueError(f"Feature counts must be between 10 and {maximum}.")
    return counts


def evaluate_subsets(
    values: np.ndarray,
    train: pd.DataFrame,
    feature_counts: list[int],
) -> tuple[dict[str, int], dict[str, dict[int, dict[str, list[int]]]], pd.DataFrame, dict[str, dict[int, np.ndarray]]]:
    """Compare subset sizes with fold-local rankings and expanding folds."""
    targets = train[TARGETS].to_numpy(dtype=float)
    folds = build_folds(train["reference_time"])
    oof = {
        target: {count: np.full(len(train), np.nan) for count in feature_counts}
        for target in TARGETS
    }
    iteration_history = {
        target: {
            count: {name: [] for name, _ in COMPONENTS[target]} for count in feature_counts
        }
        for target in TARGETS
    }

    for fold_number, (label, train_index, valid_index) in enumerate(folds, start=1):
        print(f"Fold {fold_number}/{len(folds)}: validation month {label} ({len(valid_index)} rows)")
        for target_index, target in enumerate(TARGETS):
            ranking, _ = rank_features(
                values[train_index],
                targets[train_index, target_index],
                train.loc[train_index, "reference_time"],
                target,
                SEED + fold_number * 1000 + target_index * 101,
            )
            fold_results = []
            for count in feature_counts:
                # Selection changes the set, never the original column order.
                # With count=468 this exactly restores the history_dynamics
                # matrix, creating a valid direct baseline.
                selected = np.sort(ranking[:count])
                prediction, iterations = tuned_fold_prediction(
                    values[train_index][:, selected],
                    targets[train_index, target_index],
                    train.loc[train_index, "reference_time"],
                    values[valid_index][:, selected],
                    targets[valid_index, target_index],
                    target,
                    # Match the existing history_dynamics bundle seed and keep
                    # it fixed across subset sizes.  This makes top_468 a
                    # reproducible baseline while isolating the feature-set
                    # difference for smaller subsets.
                    SEED + fold_number * 1000 + 3 * 100 + target_index * 10,
                )
                oof[target][count][valid_index] = prediction
                for name, used_iterations in iterations.items():
                    iteration_history[target][count][name].append(used_iterations)
                fold_results.append(f"top_{count}={score(targets[valid_index, target_index], prediction):.4f}")
            print(f"  {target:15s} " + "; ".join(fold_results))

    rows = []
    selected_counts = {}
    for target_index, target in enumerate(TARGETS):
        errors = {}
        for count in feature_counts:
            observed = np.isfinite(oof[target][count])
            error = score(targets[observed, target_index], oof[target][count][observed])
            errors[count] = error
            rows.append(
                {
                    "target": target,
                    "feature_count": count,
                    "oof_wmape": error,
                    "selected": False,
                }
            )
        selected_counts[target] = min(errors, key=errors.get)

    summary = pd.DataFrame(rows)
    for target, count in selected_counts.items():
        summary.loc[
            (summary["target"] == target) & (summary["feature_count"] == count), "selected"
        ] = True
        selected_error = float(
            summary.loc[
                (summary["target"] == target) & (summary["feature_count"] == count), "oof_wmape"
            ].iloc[0]
        )
        print(f"Selected {target}: top_{count}; OOF WMAPE={selected_error:.4f}")

    selected_predictions = np.column_stack(
        [oof[target][selected_counts[target]] for target in TARGETS]
    )
    observed = np.isfinite(selected_predictions).all(axis=1)
    output_error, duration_error, value = combined_score(targets[observed], selected_predictions[observed])
    print(
        f"Selected-feature rolling validation: WMAPE output={output_error:.4f}, "
        f"duration={duration_error:.4f}, score={value:.2f}"
    )
    return selected_counts, iteration_history, summary, oof


def final_submission(
    values: np.ndarray,
    test_values: np.ndarray,
    feature_names: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    selected_counts: dict[str, int],
    iteration_history: dict[str, dict[int, dict[str, list[int]]]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit final target-specific blends using an all-history feature ranking."""
    targets = train[TARGETS].to_numpy(dtype=float)
    final_predictions = np.zeros((len(test), len(TARGETS)))
    feature_rows = []

    for target_index, target in enumerate(TARGETS):
        ranking, importance = rank_features(
            values,
            targets[:, target_index],
            train["reference_time"],
            target,
            SEED + 9000 + target_index * 101,
        )
        count = selected_counts[target]
        selected = np.sort(ranking[:count])
        selected_set = set(selected.tolist())
        for rank, column_index in enumerate(ranking, start=1):
            feature_rows.append(
                {
                    "target": target,
                    "rank": rank,
                    "feature": feature_names[column_index],
                    "importance": importance[column_index],
                    "selected": column_index in selected_set,
                }
            )

        target_prediction = np.zeros(len(test))
        for component_number, (name, component_weight) in enumerate(COMPONENTS[target]):
            candidate = CANDIDATES[name]
            iterations = max(80, int(np.median(iteration_history[target][count][name])))
            print(
                f"Final {target}: top_{count} / {name} × {component_weight:.1f}, "
                f"iterations={iterations}"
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
        final_predictions[:, target_index] = target_prediction

    lower = train[TARGETS].quantile(0.005).to_numpy()
    upper = train[TARGETS].quantile(0.995).to_numpy()
    final_predictions = np.clip(final_predictions, lower, upper)
    submission = pd.DataFrame(
        {
            "sample_id": test["sample_id"].to_numpy(),
            "pred_output": final_predictions[:, 0],
            "pred_duration": final_predictions[:, 1],
        }
    )
    return submission, pd.DataFrame(feature_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result_selected.csv"))
    parser.add_argument("--summary", type=Path, default=Path("feature_selection_summary.csv"))
    parser.add_argument("--feature-list", type=Path, default=Path("selected_feature_list.csv"))
    parser.add_argument("--feature-counts", default="160,260,360,468")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    train, test, process, events, history = read_inputs(args.data_dir)
    all_samples = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    print("Building causal history_dynamics feature matrix...")
    base_features = add_competition_features(build_features(all_samples, process, events, history))
    all_features = enhanced_feature_bundles(base_features)["history_dynamics"]
    values = all_features.iloc[: len(train)].to_numpy(dtype=float)
    test_values = all_features.iloc[len(train) :].to_numpy(dtype=float)
    feature_names = all_features.columns.tolist()
    feature_counts = parse_feature_counts(args.feature_counts, len(feature_names))
    print(
        f"Feature matrix: {len(train)} rows x {len(feature_names)} features; "
        f"testing subsets: {', '.join(map(str, feature_counts))}"
    )

    selected_counts, iteration_history, summary, _ = evaluate_subsets(values, train, feature_counts)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, encoding="utf-8", float_format="%.6f")
    print(f"Wrote feature-selection summary to {args.summary}")

    submission, feature_list = final_submission(
        values,
        test_values,
        feature_names,
        train,
        test,
        selected_counts,
        iteration_history,
    )
    if len(submission) != len(test) or submission["sample_id"].duplicated().any():
        raise ValueError("Submission IDs are missing or duplicated.")
    if submission.isna().any().any() or not np.isfinite(submission.iloc[:, 1:].to_numpy()).all():
        raise ValueError("Submission contains missing or non-finite predictions.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False, encoding="utf-8", float_format="%.3f")
    args.feature_list.parent.mkdir(parents=True, exist_ok=True)
    feature_list.to_csv(args.feature_list, index=False, encoding="utf-8", float_format="%.6f")
    print(f"Wrote {len(submission)} predictions to {args.output}")
    print(f"Wrote ranked feature lists to {args.feature_list}")
    print(submission.describe().loc[["min", "mean", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
