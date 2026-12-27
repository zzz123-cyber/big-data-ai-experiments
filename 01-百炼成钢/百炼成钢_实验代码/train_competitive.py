"""Competition-grade, point-in-time CatBoost training for the student package.

The script creates only causal features: process and event values at or before
reference_time, and history values only after each prior batch had ended.
It selects model settings with expanding-window validation and writes a UTF-8
submission.  It does not use test labels or future observations.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from train_submission import TARGETS, build_features, read_inputs


SEED = 20260915
MODEL_CONFIGS = {
    "balanced": {
        "depth": 6,
        "learning_rate": 0.035,
        "l2_leaf_reg": 7.0,
        "random_strength": 0.5,
        "bagging_temperature": 0.5,
    },
    "interaction": {
        "depth": 8,
        "learning_rate": 0.025,
        "l2_leaf_reg": 10.0,
        "random_strength": 1.0,
        "bagging_temperature": 0.8,
    },
}


def wmape(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.abs(predicted - actual).sum() / actual.sum())


def recency_weights(reference_time: pd.Series, half_life_days: float = 120.0) -> np.ndarray:
    """Favor recent operations while retaining all prior training observations."""
    age = (reference_time - reference_time.max()).dt.total_seconds().to_numpy() / 86400.0
    return np.exp(np.log(0.5) * (-age) / half_life_days)


def add_competition_features(features: pd.DataFrame) -> pd.DataFrame:
    """Add deviations, trends, and decayed event effects from causal base features."""
    additions: dict[str, np.ndarray | pd.Series] = {}
    process_columns = [f"process_f{index:02d}" for index in range(1, 17)]
    for column in process_columns:
        current = features[column]
        for hours in (6, 24, 72):
            mean = features[f"process_{hours}h_{column}_mean"]
            std = features[f"process_{hours}h_{column}_std"]
            additions[f"{column}_minus_mean_{hours}h"] = current - mean
            additions[f"{column}_zscore_{hours}h"] = (current - mean) / (std + 1e-6)
            additions[f"{column}_range_{hours}h"] = (
                features[f"process_{hours}h_{column}_max"]
                - features[f"process_{hours}h_{column}_min"]
            )

    age_hours = features["event_age_minutes"].clip(lower=0) / 60.0
    for index in range(1, 6):
        column = f"event_f{index:02d}"
        additions[f"{column}_decayed_6h"] = features[column] * np.exp(-age_hours / 6.0)
        additions[f"{column}_decayed_24h"] = features[column] * np.exp(-age_hours / 24.0)

    for target in TARGETS:
        additions[f"{target}_history_trend_3_30"] = (
            features[f"history_{target}_mean_3"] - features[f"history_{target}_mean_30"]
        )
        additions[f"{target}_history_trend_10_30"] = (
            features[f"history_{target}_mean_10"] - features[f"history_{target}_mean_30"]
        )
    return pd.concat([features, pd.DataFrame(additions, index=features.index)], axis=1)


def build_folds(reference_time: pd.Series):
    """Expanding training windows with July--October held out one month at a time."""
    fold_starts = pd.to_datetime(["2024-07-01", "2024-08-01", "2024-09-01", "2024-10-01"])
    folds = []
    for start in fold_starts:
        end = start + pd.offsets.MonthBegin(1)
        train_index = np.flatnonzero((reference_time < start).to_numpy())
        valid_index = np.flatnonzero(((reference_time >= start) & (reference_time < end)).to_numpy())
        if len(train_index) and len(valid_index):
            folds.append((start.strftime("%Y-%m"), train_index, valid_index))
    return folds


def make_model(config: dict, seed: int, iterations: int, use_best_model: bool) -> CatBoostRegressor:
    return CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        iterations=iterations,
        random_seed=seed,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
        od_type="Iter",
        od_wait=120,
        use_best_model=use_best_model,
        **config,
    )


def cross_validate(features: pd.DataFrame, train: pd.DataFrame):
    x = features.to_numpy(dtype=float)
    y = train[TARGETS].to_numpy(dtype=float)
    folds = build_folds(train["reference_time"])
    if not folds:
        raise ValueError("No chronological validation folds were created.")

    oof = {
        target: {name: np.full(len(train), np.nan) for name in MODEL_CONFIGS}
        for target in TARGETS
    }
    best_iterations = {target: {name: [] for name in MODEL_CONFIGS} for target in TARGETS}

    for fold_number, (label, train_index, valid_index) in enumerate(folds, start=1):
        weights = recency_weights(train.loc[train_index, "reference_time"])
        print(f"Fold {fold_number}/{len(folds)}: validate {label} ({len(valid_index)} rows)")
        for target_index, target in enumerate(TARGETS):
            for model_number, (name, config) in enumerate(MODEL_CONFIGS.items()):
                model = make_model(
                    config,
                    seed=SEED + fold_number * 100 + target_index * 10 + model_number,
                    iterations=1400,
                    use_best_model=True,
                )
                model.fit(
                    x[train_index],
                    y[train_index, target_index],
                    sample_weight=weights,
                    eval_set=(x[valid_index], y[valid_index, target_index]),
                )
                prediction = model.predict(x[valid_index])
                oof[target][name][valid_index] = prediction
                iteration = model.get_best_iteration()
                best_iterations[target][name].append(1400 if iteration < 1 else iteration + 1)
                print(f"  {target:15s} {name:11s} WMAPE={wmape(y[valid_index, target_index], prediction):.4f}")

    selected: dict[str, str] = {}
    selected_prediction = np.zeros_like(y)
    usable = np.zeros(len(train), dtype=bool)
    for target_index, target in enumerate(TARGETS):
        scores = {
            name: wmape(y[:, target_index][~np.isnan(prediction)], prediction[~np.isnan(prediction)])
            for name, prediction in oof[target].items()
        }
        best_name = min(scores, key=scores.get)
        selected[target] = best_name
        selected_prediction[:, target_index] = oof[target][best_name]
        usable |= ~np.isnan(oof[target][best_name])
        print(f"Selected {target}: {best_name} (OOF WMAPE={scores[best_name]:.4f})")

    errors = np.array(
        [
            wmape(y[usable, index], selected_prediction[usable, index])
            for index in range(len(TARGETS))
        ]
    )
    score = max(0.0, 100.0 * (1.0 - errors.mean()))
    print(
        f"Combined rolling validation: WMAPE output={errors[0]:.4f}, "
        f"duration={errors[1]:.4f}, score={score:.2f}"
    )
    return selected, best_iterations


def final_predict(
    features: pd.DataFrame,
    test_features: pd.DataFrame,
    train: pd.DataFrame,
    selected: dict[str, str],
    best_iterations: dict[str, dict[str, list[int]]],
) -> np.ndarray:
    x_train = features.to_numpy(dtype=float)
    x_test = test_features.to_numpy(dtype=float)
    weights = recency_weights(train["reference_time"])
    prediction = np.zeros((len(test_features), len(TARGETS)))
    for target_index, target in enumerate(TARGETS):
        name = selected[target]
        iterations = int(np.median(best_iterations[target][name]))
        iterations = max(200, iterations)
        seeds = (SEED, SEED + 101, SEED + 303)
        seed_predictions = []
        print(f"Final {target}: {name}, {iterations} iterations, {len(seeds)} seeds")
        for seed in seeds:
            model = make_model(MODEL_CONFIGS[name], seed=seed, iterations=iterations, use_best_model=False)
            model.fit(x_train, train[target], sample_weight=weights)
            seed_predictions.append(model.predict(x_test))
        prediction[:, target_index] = np.mean(seed_predictions, axis=0)
    return prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result_catboost.csv"))
    arguments = parser.parse_args()

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    train, test, process, events, history = read_inputs(arguments.data_dir)
    all_samples = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    print("Building causal features...")
    all_features = add_competition_features(build_features(all_samples, process, events, history))
    train_features = all_features.iloc[: len(train)].reset_index(drop=True)
    test_features = all_features.iloc[len(train) :].reset_index(drop=True)
    print(f"Feature matrix: {train_features.shape[0]} rows x {train_features.shape[1]} features")

    selected, best_iterations = cross_validate(train_features, train)
    prediction = final_predict(train_features, test_features, train, selected, best_iterations)
    lower = train[TARGETS].quantile(0.005).to_numpy()
    upper = train[TARGETS].quantile(0.995).to_numpy()
    prediction = np.clip(prediction, lower, upper)

    submission = pd.DataFrame(
        {
            "sample_id": test["sample_id"],
            "pred_output": prediction[:, 0],
            "pred_duration": prediction[:, 1],
        }
    )
    if len(submission) != len(test) or submission["sample_id"].duplicated().any():
        raise ValueError("Submission IDs are missing or duplicated.")
    if submission.isna().any().any() or not np.isfinite(submission.iloc[:, 1:].to_numpy()).all():
        raise ValueError("Submission contains missing or non-finite values.")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(arguments.output, index=False, encoding="utf-8", float_format="%.3f")
    print(f"Wrote {len(submission)} predictions to {arguments.output}")
    print(submission.describe().loc[["min", "mean", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
