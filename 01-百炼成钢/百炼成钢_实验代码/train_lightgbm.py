"""Leakage-safe LightGBM benchmark for the industrial dual-target challenge.

The script uses the same causal history_dynamics features and expanding
July--October validation as the best CatBoost solution.  It trains one L1
LightGBM model per target, with fold-local CatBoost feature ranking only for
the duration target's validated top-360 subset.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from lightgbm import LGBMRegressor, early_stopping
except ImportError as exc:  # pragma: no cover - depends on the Ubuntu environment
    raise SystemExit("LightGBM is required. Install it with: python3 -m pip install lightgbm") from exc

from feature_ablation import enhanced_feature_bundles
from select_features_catboost import rank_features
from train_competitive import add_competition_features, build_folds, wmape
from train_submission import TARGETS, build_features, read_inputs
from tune_catboost import SEED


MAX_ITERATIONS = 2200
EARLY_STOPPING_ROUNDS = 160
TARGET_FEATURE_COUNTS = {
    "target_output": 468,
    "target_duration": 360,
}

# Small leaves and deliberately high minimum child sizes are appropriate for
# 2,425 samples and several correlated rolling-window measurements.
CANDIDATES = {
    "compact_60": {
        "half_life_days": 60.0,
        "num_leaves": 12,
        "max_depth": 4,
        "learning_rate": 0.025,
        "min_child_samples": 55,
        "min_split_gain": 0.01,
        "subsample": 0.80,
        "colsample_bytree": 0.75,
        "reg_alpha": 0.15,
        "reg_lambda": 12.0,
    },
    "regularized_45": {
        "half_life_days": 45.0,
        "num_leaves": 8,
        "max_depth": 3,
        "learning_rate": 0.030,
        "min_child_samples": 75,
        "min_split_gain": 0.02,
        "subsample": 0.85,
        "colsample_bytree": 0.70,
        "reg_alpha": 0.30,
        "reg_lambda": 20.0,
    },
    "expressive_90": {
        "half_life_days": 90.0,
        "num_leaves": 20,
        "max_depth": 5,
        "learning_rate": 0.020,
        "min_child_samples": 45,
        "min_split_gain": 0.01,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.10,
        "reg_lambda": 16.0,
    },
}


def recency_weights(reference_time: pd.Series, half_life_days: float) -> np.ndarray:
    age_days = (reference_time - reference_time.max()).dt.total_seconds().to_numpy() / 86400.0
    return np.exp(np.log(0.5) * (-age_days) / half_life_days)


def make_model(candidate: dict, seed: int, iterations: int) -> LGBMRegressor:
    parameters = {key: value for key, value in candidate.items() if key != "half_life_days"}
    return LGBMRegressor(
        objective="regression_l1",
        n_estimators=iterations,
        subsample_freq=1,
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
        **parameters,
    )


def choose_columns(
    values: np.ndarray,
    train_index: np.ndarray,
    targets: np.ndarray,
    reference_time: pd.Series,
    target_name: str,
    ranking_seed: int,
) -> np.ndarray:
    """Select the duration subset solely from the fold's past labelled rows."""
    count = TARGET_FEATURE_COUNTS[target_name]
    if count >= values.shape[1]:
        return np.arange(values.shape[1])
    target_index = TARGETS.index(target_name)
    ranking, _ = rank_features(
        values[train_index],
        targets[train_index, target_index],
        reference_time.iloc[train_index],
        target_name,
        ranking_seed,
    )
    return np.sort(ranking[:count])


def fit_fold(
    values: np.ndarray,
    targets: np.ndarray,
    reference_time: pd.Series,
    train_index: np.ndarray,
    valid_index: np.ndarray,
    target_index: int,
    columns: np.ndarray,
    candidate: dict,
    seed: int,
) -> tuple[np.ndarray, int]:
    model = make_model(candidate, seed, MAX_ITERATIONS)
    model.fit(
        values[train_index][:, columns],
        targets[train_index, target_index],
        sample_weight=recency_weights(reference_time.iloc[train_index], candidate["half_life_days"]),
        # LightGBM 4.7+ replaced eval_set with the explicit eval_X/eval_y
        # pair.  The newer form avoids deprecation warnings on the Ubuntu
        # environment while retaining the identical chronological validation.
        eval_X=values[valid_index][:, columns],
        eval_y=targets[valid_index, target_index],
        eval_metric="l1",
        callbacks=[early_stopping(EARLY_STOPPING_ROUNDS, first_metric_only=True, verbose=False)],
    )
    used_iterations = int(model.best_iteration_ or MAX_ITERATIONS)
    return model.predict(values[valid_index][:, columns], num_iteration=used_iterations), used_iterations


def evaluate(values: np.ndarray, train: pd.DataFrame) -> tuple[dict[str, str], dict[str, dict[str, list[int]]], pd.DataFrame]:
    targets = train[TARGETS].to_numpy(dtype=float)
    folds = build_folds(train["reference_time"])
    oof = {
        target: {name: np.full(len(train), np.nan) for name in CANDIDATES}
        for target in TARGETS
    }
    iteration_history = {
        target: {name: [] for name in CANDIDATES} for target in TARGETS
    }

    for fold_number, (label, train_index, valid_index) in enumerate(folds, start=1):
        print(f"Fold {fold_number}/{len(folds)}: validation month {label} ({len(valid_index)} rows)")
        for target_index, target in enumerate(TARGETS):
            columns = choose_columns(
                values,
                train_index,
                targets,
                train["reference_time"],
                target,
                SEED + fold_number * 1000 + target_index * 101,
            )
            printed = []
            for candidate_number, (name, candidate) in enumerate(CANDIDATES.items()):
                prediction, used_iterations = fit_fold(
                    values,
                    targets,
                    train["reference_time"],
                    train_index,
                    valid_index,
                    target_index,
                    columns,
                    candidate,
                    SEED + fold_number * 1000 + target_index * 100 + candidate_number * 11,
                )
                oof[target][name][valid_index] = prediction
                iteration_history[target][name].append(used_iterations)
                printed.append(f"{name}={wmape(targets[valid_index, target_index], prediction):.4f}")
            print(f"  {target:15s} features={len(columns):>3d}; " + "; ".join(printed))

    rows = []
    selected = {}
    for target_index, target in enumerate(TARGETS):
        candidate_errors = {}
        for name, candidate in CANDIDATES.items():
            observed = np.isfinite(oof[target][name])
            error = wmape(targets[observed, target_index], oof[target][name][observed])
            candidate_errors[name] = error
            rows.append(
                {
                    "target": target,
                    "feature_count": TARGET_FEATURE_COUNTS[target],
                    "candidate": name,
                    "half_life_days": candidate["half_life_days"],
                    "oof_wmape": error,
                    "median_best_iterations": int(np.median(iteration_history[target][name])),
                    "selected": False,
                }
            )
        selected[target] = min(candidate_errors, key=candidate_errors.get)

    summary = pd.DataFrame(rows)
    selected_prediction = np.zeros((len(train), len(TARGETS)))
    for target_index, target in enumerate(TARGETS):
        name = selected[target]
        summary.loc[(summary["target"] == target) & (summary["candidate"] == name), "selected"] = True
        selected_prediction[:, target_index] = oof[target][name]
        selected_error = float(
            summary.loc[(summary["target"] == target) & (summary["candidate"] == name), "oof_wmape"].iloc[0]
        )
        print(f"Selected {target}: {name}; OOF WMAPE={selected_error:.4f}")

    observed = np.isfinite(selected_prediction).all(axis=1)
    output_error = wmape(targets[observed, 0], selected_prediction[observed, 0])
    duration_error = wmape(targets[observed, 1], selected_prediction[observed, 1])
    score = max(0.0, 100.0 * (1.0 - 0.5 * output_error - 0.5 * duration_error))
    print(
        f"LightGBM rolling validation: WMAPE output={output_error:.4f}, "
        f"duration={duration_error:.4f}, score={score:.2f}"
    )
    return selected, iteration_history, summary


def final_predictions(values: np.ndarray, test_values: np.ndarray, train: pd.DataFrame, selected: dict[str, str], iteration_history: dict[str, dict[str, list[int]]]) -> np.ndarray:
    targets = train[TARGETS].to_numpy(dtype=float)
    predictions = np.zeros((len(test_values), len(TARGETS)))
    all_index = np.arange(len(train))
    for target_index, target in enumerate(TARGETS):
        name = selected[target]
        candidate = CANDIDATES[name]
        columns = choose_columns(
            values,
            all_index,
            targets,
            train["reference_time"],
            target,
            SEED + 9000 + target_index * 101,
        )
        iterations = max(80, int(np.median(iteration_history[target][name])))
        print(
            f"Final {target}: {name}, features={len(columns)}, half-life="
            f"{candidate['half_life_days']:.0f}d, iterations={iterations}; averaging 3 seeds"
        )
        seed_predictions = []
        weights = recency_weights(train["reference_time"], candidate["half_life_days"])
        for seed_offset in (0, 101, 303):
            model = make_model(candidate, SEED + target_index * 10000 + seed_offset, iterations)
            model.fit(values[:, columns], targets[:, target_index], sample_weight=weights)
            seed_predictions.append(model.predict(test_values[:, columns]))
        predictions[:, target_index] = np.mean(seed_predictions, axis=0)
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result_lightgbm.csv"))
    parser.add_argument("--summary", type=Path, default=Path("lightgbm_summary.csv"))
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    train, test, process, events, history = read_inputs(args.data_dir)
    all_samples = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    print("Building causal history_dynamics features...")
    base_features = add_competition_features(build_features(all_samples, process, events, history))
    all_features = enhanced_feature_bundles(base_features)["history_dynamics"]
    values = all_features.iloc[: len(train)].to_numpy(dtype=float)
    test_values = all_features.iloc[len(train) :].to_numpy(dtype=float)
    print(
        f"Feature matrix: {len(train)} rows x {values.shape[1]} features "
        f"(output={TARGET_FEATURE_COUNTS['target_output']}, duration={TARGET_FEATURE_COUNTS['target_duration']})"
    )

    selected, iteration_history, summary = evaluate(values, train)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, encoding="utf-8", float_format="%.6f")
    print(f"Wrote LightGBM validation summary to {args.summary}")

    prediction = final_predictions(values, test_values, train, selected, iteration_history)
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
