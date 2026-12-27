"""Conservative CatBoost hyperparameter tuning for the final submission.

This script keeps the validated causal ``history_dynamics`` features and the
July--October expanding validation setup.  It compares a small set of
regularised CatBoost alternatives with the existing two-component CatBoost
baseline.  The baseline is retained unless a trial gives a material and
stable improvement, so a parameter search cannot silently replace the best
known model with a noisier one.

No test labels, future process/event records, or incomplete historical batches
are used when building features.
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
from tune_catboost import CANDIDATES, ITERATIONS, SEED, make_model, recency_weights


# An absolute WMAPE reduction of 0.001 is deliberately required before a new
# setting can displace the established baseline.  This filters out many small
# differences caused by CatBoost's stochastic training on four monthly folds.
MIN_WMAPE_GAIN = 0.001
DURATION_FEATURE_COUNT = 360


# These are deliberately close to the established configurations.  The aim is
# to test lower-complexity/stronger-regularisation trade-offs, not to conduct an
# unbounded search that overfits the four validation months.
TRIALS = {
    "shallow_l2_24_60": {
        "half_life_days": 60.0,
        "depth": 5,
        "learning_rate": 0.030,
        "l2_leaf_reg": 24.0,
        "random_strength": 0.3,
        "bagging_temperature": 0.3,
    },
    "medium_l2_24_60": {
        "half_life_days": 60.0,
        "depth": 6,
        "learning_rate": 0.025,
        "l2_leaf_reg": 24.0,
        "random_strength": 0.2,
        "bagging_temperature": 0.3,
    },
    "depth7_l2_30_60": {
        "half_life_days": 60.0,
        "depth": 7,
        "learning_rate": 0.020,
        "l2_leaf_reg": 30.0,
        "random_strength": 0.3,
        "bagging_temperature": 0.3,
    },
    "shallow_regularized_45": {
        "half_life_days": 45.0,
        "depth": 5,
        "learning_rate": 0.035,
        "l2_leaf_reg": 18.0,
        "random_strength": 0.3,
        "bagging_temperature": 0.4,
    },
    "medium_regularized_45": {
        "half_life_days": 45.0,
        "depth": 6,
        "learning_rate": 0.022,
        "l2_leaf_reg": 25.0,
        "random_strength": 0.1,
        "bagging_temperature": 0.3,
    },
}


def selected_columns(
    values: np.ndarray,
    target_values: np.ndarray,
    reference_time: pd.Series,
    target_name: str,
    seed: int,
) -> np.ndarray:
    """Apply the existing fold-safe feature choice for each target."""
    if target_name == "target_output":
        return np.arange(values.shape[1])
    ranking, _ = rank_features(values, target_values, reference_time, target_name, seed)
    return np.sort(ranking[:DURATION_FEATURE_COUNT])


def trial_fold_prediction(
    candidate: dict,
    x_train: np.ndarray,
    y_train: np.ndarray,
    reference_time: pd.Series,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, int]:
    weights = recency_weights(reference_time, candidate["half_life_days"])
    model = make_model(candidate, seed=seed, iterations=ITERATIONS, use_best_model=True)
    model.fit(x_train, y_train, sample_weight=weights, eval_set=(x_valid, y_valid))
    iteration = model.get_best_iteration()
    return model.predict(x_valid), ITERATIONS if iteration < 0 else iteration + 1


def fold_wmapes(actual: np.ndarray, predicted: np.ndarray, folds: list[tuple[str, np.ndarray, np.ndarray]]) -> list[float]:
    return [wmape(actual[index], predicted[index]) for _, _, index in folds]


def stable_better(
    baseline: np.ndarray,
    candidate: np.ndarray,
    actual: np.ndarray,
    folds: list[tuple[str, np.ndarray, np.ndarray]],
) -> bool:
    """Require an overall gain and improvement in at least three months."""
    baseline_error = wmape(actual, baseline)
    candidate_error = wmape(actual, candidate)
    improvements = sum(
        wmape(actual[index], candidate[index]) < wmape(actual[index], baseline[index])
        for _, _, index in folds
    )
    return candidate_error <= baseline_error - MIN_WMAPE_GAIN and improvements >= 3


def choose_target(
    target: str,
    actual: np.ndarray,
    baseline: np.ndarray,
    trials: dict[str, np.ndarray],
    folds: list[tuple[str, np.ndarray, np.ndarray]],
) -> tuple[dict, list[dict]]:
    """Choose baseline, a stable trial, or a stable baseline/trial blend."""
    rows = []
    baseline_error = wmape(actual, baseline)
    rows.append({"target": target, "candidate": "baseline", "wmape": baseline_error, "eligible": True})
    for name, prediction in trials.items():
        error = wmape(actual, prediction)
        rows.append(
            {
                "target": target,
                "candidate": name,
                "wmape": error,
                "eligible": stable_better(baseline, prediction, actual, folds),
            }
        )

    eligible = [row for row in rows if row["candidate"] != "baseline" and row["eligible"]]
    if not eligible:
        return {"primary": "baseline", "primary_weight": 1.0, "secondary": None, "wmape": baseline_error}, rows

    best_trial_name = min(eligible, key=lambda row: row["wmape"])["candidate"]
    best_prediction = trials[best_trial_name]
    best_weight = 0.0
    best_error = baseline_error
    for trial_weight in np.arange(0.1, 1.01, 0.1):
        prediction = (1.0 - trial_weight) * baseline + trial_weight * best_prediction
        if stable_better(baseline, prediction, actual, folds):
            error = wmape(actual, prediction)
            if error < best_error:
                best_error = error
                best_weight = float(trial_weight)

    if best_weight == 0.0:
        selection = {
            "primary": best_trial_name,
            "primary_weight": 1.0,
            "secondary": None,
            "wmape": wmape(actual, best_prediction),
        }
    else:
        selection = {
            "primary": "baseline",
            "primary_weight": 1.0 - best_weight,
            "secondary": best_trial_name,
            "wmape": best_error,
        }
    return selection, rows


def evaluate(values: np.ndarray, train: pd.DataFrame):
    targets = train[TARGETS].to_numpy(dtype=float)
    folds = build_folds(train["reference_time"])
    baseline_oof = {target: np.full(len(train), np.nan) for target in TARGETS}
    trial_oof = {
        target: {name: np.full(len(train), np.nan) for name in TRIALS} for target in TARGETS
    }
    baseline_iterations = {
        target: {component: [] for component, _ in COMPONENTS[target]} for target in TARGETS
    }
    trial_iterations = {target: {name: [] for name in TRIALS} for target in TARGETS}

    for fold_number, (label, train_index, valid_index) in enumerate(folds, start=1):
        print(f"Fold {fold_number}/{len(folds)}: validation month {label} ({len(valid_index)} rows)")
        for target_index, target in enumerate(TARGETS):
            selected = selected_columns(
                values[train_index],
                targets[train_index, target_index],
                train.loc[train_index, "reference_time"],
                target,
                SEED + fold_number * 1000 + target_index * 101,
            )
            x_train = values[train_index][:, selected]
            x_valid = values[valid_index][:, selected]
            baseline_prediction, iterations = tuned_fold_prediction(
                x_train,
                targets[train_index, target_index],
                train.loc[train_index, "reference_time"],
                x_valid,
                targets[valid_index, target_index],
                target,
                SEED + fold_number * 1000 + 3 * 100 + target_index * 10,
            )
            baseline_oof[target][valid_index] = baseline_prediction
            for component, iteration in iterations.items():
                baseline_iterations[target][component].append(iteration)

            results = [f"baseline={wmape(targets[valid_index, target_index], baseline_prediction):.4f}"]
            for trial_number, (name, candidate) in enumerate(TRIALS.items(), start=1):
                prediction, iteration = trial_fold_prediction(
                    candidate,
                    x_train,
                    targets[train_index, target_index],
                    train.loc[train_index, "reference_time"],
                    x_valid,
                    targets[valid_index, target_index],
                    SEED + fold_number * 1000 + target_index * 100 + trial_number,
                )
                trial_oof[target][name][valid_index] = prediction
                trial_iterations[target][name].append(iteration)
                results.append(f"{name}={wmape(targets[valid_index, target_index], prediction):.4f}")
            print(f"  {target:15s} " + "; ".join(results))

    selections = {}
    summary_rows = []
    for target_index, target in enumerate(TARGETS):
        observed = np.isfinite(baseline_oof[target])
        observed_indices = np.flatnonzero(observed)
        # OOF arrays below contain only the observed validation rows.  Convert
        # each original fold's indices to positions in that compact array before
        # calculating monthly stability checks.
        compact_folds = [
            (label, np.array([], dtype=int), np.flatnonzero(np.isin(observed_indices, valid_index)))
            for label, _, valid_index in folds
        ]
        actual = targets[observed, target_index]
        baseline_prediction = baseline_oof[target][observed]
        trial_predictions = {name: prediction[observed] for name, prediction in trial_oof[target].items()}
        selection, rows = choose_target(target, actual, baseline_prediction, trial_predictions, compact_folds)
        selections[target] = selection
        for row in rows:
            candidate_prediction = baseline_prediction if row["candidate"] == "baseline" else trial_predictions[row["candidate"]]
            row["monthly_wmapes"] = ";".join(
                f"{value:.5f}" for value in fold_wmapes(actual, candidate_prediction, compact_folds)
            )
            summary_rows.append(row)
        secondary_text = "" if selection["secondary"] is None else f" + {selection['secondary']} × {1.0 - selection['primary_weight']:.1f}"
        print(
            f"Selected {target}: {selection['primary']} × {selection['primary_weight']:.1f}"
            f"{secondary_text}; OOF WMAPE={selection['wmape']:.4f}"
        )

    prediction_columns = []
    for target_index, target in enumerate(TARGETS):
        observed = np.isfinite(baseline_oof[target])
        selected = selections[target]
        primary = baseline_oof[target] if selected["primary"] == "baseline" else trial_oof[target][selected["primary"]]
        target_prediction = selected["primary_weight"] * primary
        if selected["secondary"] is not None:
            target_prediction += (1.0 - selected["primary_weight"]) * trial_oof[target][selected["secondary"]]
        prediction_columns.append(target_prediction[observed])
    observed = np.isfinite(np.column_stack(prediction_columns)).all(axis=1)
    validation_actual = targets[np.isfinite(baseline_oof[TARGETS[0]]), :][observed]
    validation_prediction = np.column_stack(prediction_columns)[observed]
    output_error, duration_error, validation_score = combined_score(validation_actual, validation_prediction)
    print(
        f"Selected strict tuning validation: WMAPE output={output_error:.4f}, "
        f"duration={duration_error:.4f}, score={validation_score:.2f}"
    )
    return selections, baseline_iterations, trial_iterations, pd.DataFrame(summary_rows)


def baseline_final_prediction(
    values: np.ndarray,
    test_values: np.ndarray,
    train: pd.DataFrame,
    target: str,
    target_index: int,
    selected: np.ndarray,
    iterations: dict[str, list[int]],
) -> np.ndarray:
    prediction = np.zeros(len(test_values))
    for component_number, (name, component_weight) in enumerate(COMPONENTS[target]):
        candidate = CANDIDATES[name]
        used_iterations = max(80, int(np.median(iterations[name])))
        seed_predictions = []
        for seed_offset in (0, 101, 303):
            model = make_model(
                candidate,
                seed=SEED + target_index * 1000 + component_number * 100 + seed_offset,
                iterations=used_iterations,
                use_best_model=False,
            )
            model.fit(
                values[:, selected],
                train[target],
                sample_weight=recency_weights(train["reference_time"], candidate["half_life_days"]),
            )
            seed_predictions.append(model.predict(test_values[:, selected]))
        prediction += component_weight * np.mean(seed_predictions, axis=0)
        print(f"Final {target}: baseline / {name} × {component_weight:.1f}, iterations={used_iterations}")
    return prediction


def trial_final_prediction(
    name: str,
    values: np.ndarray,
    test_values: np.ndarray,
    train: pd.DataFrame,
    target: str,
    target_index: int,
    selected: np.ndarray,
    iterations: list[int],
) -> np.ndarray:
    candidate = TRIALS[name]
    used_iterations = max(80, int(np.median(iterations)))
    seed_predictions = []
    for seed_offset in (0, 101, 303):
        model = make_model(
            candidate,
            seed=SEED + 5000 + target_index * 1000 + seed_offset,
            iterations=used_iterations,
            use_best_model=False,
        )
        model.fit(
            values[:, selected],
            train[target],
            sample_weight=recency_weights(train["reference_time"], candidate["half_life_days"]),
        )
        seed_predictions.append(model.predict(test_values[:, selected]))
    print(f"Final {target}: {name}, iterations={used_iterations}")
    return np.mean(seed_predictions, axis=0)


def final_submission(
    values: np.ndarray,
    test_values: np.ndarray,
    train: pd.DataFrame,
    test: pd.DataFrame,
    selections: dict,
    baseline_iterations: dict,
    trial_iterations: dict,
) -> pd.DataFrame:
    targets = train[TARGETS].to_numpy(dtype=float)
    prediction = np.zeros((len(test), len(TARGETS)))
    for target_index, target in enumerate(TARGETS):
        selected = selected_columns(
            values,
            targets[:, target_index],
            train["reference_time"],
            target,
            SEED + 9000 + target_index * 101,
        )
        choice = selections[target]
        cache: dict[str, np.ndarray] = {}
        if choice["primary"] == "baseline" or choice["secondary"] == "baseline":
            cache["baseline"] = baseline_final_prediction(
                values, test_values, train, target, target_index, selected, baseline_iterations[target]
            )
        for name in (choice["primary"], choice["secondary"]):
            if name is not None and name != "baseline" and name not in cache:
                cache[name] = trial_final_prediction(
                    name,
                    values,
                    test_values,
                    train,
                    target,
                    target_index,
                    selected,
                    trial_iterations[target][name],
                )
        prediction[:, target_index] = choice["primary_weight"] * cache[choice["primary"]]
        if choice["secondary"] is not None:
            prediction[:, target_index] += (1.0 - choice["primary_weight"]) * cache[choice["secondary"]]

    lower = train[TARGETS].quantile(0.005).to_numpy()
    upper = train[TARGETS].quantile(0.995).to_numpy()
    prediction = np.clip(prediction, lower, upper)
    return pd.DataFrame(
        {"sample_id": test["sample_id"], "pred_output": prediction[:, 0], "pred_duration": prediction[:, 1]}
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result_strict_tuned.csv"))
    parser.add_argument("--summary", type=Path, default=Path("strict_tuning_summary.csv"))
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    train, test, process, events, history = read_inputs(args.data_dir)
    all_samples = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    print("Building causal history_dynamics feature matrix...")
    base = add_competition_features(build_features(all_samples, process, events, history))
    features = enhanced_feature_bundles(base)["history_dynamics"]
    values = features.iloc[: len(train)].to_numpy(dtype=float)
    test_values = features.iloc[len(train) :].to_numpy(dtype=float)
    print(f"Feature matrix: {len(train)} rows x {features.shape[1]} features")

    selections, baseline_iterations, trial_iterations, summary = evaluate(values, train)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, encoding="utf-8", float_format="%.6f")
    print(f"Wrote strict tuning summary to {args.summary}")

    submission = final_submission(
        values, test_values, train, test, selections, baseline_iterations, trial_iterations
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
