"""Leakage-safe OOF output-to-duration stacking for the competition.

Stage 1 creates an output prediction for a training row only from batches that
started earlier in time.  Stage 2 uses that OOF prediction, never the true
output, as one extra duration-model feature.  The same sequence is used for
the test set with a final output model.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from train_competitive import add_competition_features, build_folds, wmape
from train_submission import TARGETS, build_features, read_inputs
from tune_catboost import CANDIDATES, make_model, recency_weights


SEED = 20260915
OUTPUT_COMPONENTS = (("shallow_60", 0.7, 240), ("recent_60", 0.3, 142))
DURATION_COMPONENTS = (("recent_45", 0.9, 125), ("shallow_60", 0.1, 80))
STACK_CANDIDATES = {
    "stack_recent_45": ("recent_45", 125),
    "stack_shallow_60": ("shallow_60", 100),
}


def catboost_blend_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    time_train: pd.Series,
    x_predict: np.ndarray,
    components: tuple[tuple[str, float, int], ...],
    seed: int,
    n_seeds: int = 1,
) -> np.ndarray:
    prediction = np.zeros(len(x_predict))
    for name, blend_weight, iterations in components:
        candidate = CANDIDATES[name]
        sample_weight = recency_weights(time_train, candidate["half_life_days"])
        seed_predictions = []
        for seed_offset in range(n_seeds):
            model = make_model(
                candidate,
                seed=seed + seed_offset * 101,
                iterations=iterations,
                use_best_model=False,
            )
            model.fit(x_train, y_train, sample_weight=sample_weight)
            seed_predictions.append(model.predict(x_predict))
        prediction += blend_weight * np.mean(seed_predictions, axis=0)
    return prediction


def stack_model_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    time_train: pd.Series,
    x_predict: np.ndarray,
    candidate_name: str,
    iterations: int,
    seed: int,
    n_seeds: int = 1,
) -> np.ndarray:
    candidate = CANDIDATES[candidate_name]
    sample_weight = recency_weights(time_train, candidate["half_life_days"])
    seed_predictions = []
    for seed_offset in range(n_seeds):
        model = make_model(
            candidate,
            seed=seed + seed_offset * 101,
            iterations=iterations,
            use_best_model=False,
        )
        model.fit(x_train, y_train, sample_weight=sample_weight)
        seed_predictions.append(model.predict(x_predict))
    return np.mean(seed_predictions, axis=0)


def build_output_oof(features: pd.DataFrame, train: pd.DataFrame) -> np.ndarray:
    """Produce output OOF predictions from May onward using prior months only."""
    values = features.to_numpy(dtype=float)
    output = train["target_output"].to_numpy(dtype=float)
    prediction = np.full(len(train), np.nan)
    starts = pd.date_range("2024-05-01", "2024-10-01", freq="MS")
    for start in starts:
        end = start + pd.offsets.MonthBegin(1)
        train_index = np.flatnonzero((train["reference_time"] < start).to_numpy())
        valid_index = np.flatnonzero(
            ((train["reference_time"] >= start) & (train["reference_time"] < end)).to_numpy()
        )
        if len(train_index) == 0 or len(valid_index) == 0:
            continue
        prediction[valid_index] = catboost_blend_predict(
            values[train_index],
            output[train_index],
            train.loc[train_index, "reference_time"],
            values[valid_index],
            OUTPUT_COMPONENTS,
            seed=SEED + start.month,
        )
        print(f"Output OOF: {start.strftime('%Y-%m')} ({len(valid_index)} rows)")
    if np.isnan(prediction).sum() >= len(train):
        raise ValueError("No output OOF predictions were generated.")
    return prediction


def choose_duration_stack(
    features: pd.DataFrame, train: pd.DataFrame, output_oof: np.ndarray
):
    """Evaluate baseline and stacked duration models with July--October folds."""
    values = features.to_numpy(dtype=float)
    duration = train["target_duration"].to_numpy(dtype=float)
    folds = build_folds(train["reference_time"])
    oof_baseline = np.full(len(train), np.nan)
    oof_stacked = {name: np.full(len(train), np.nan) for name in STACK_CANDIDATES}

    for fold_number, (label, train_index, valid_index) in enumerate(folds, start=1):
        if np.isnan(output_oof[valid_index]).any():
            raise ValueError(f"Missing output OOF predictions in validation month {label}.")
        baseline_prediction = catboost_blend_predict(
            values[train_index],
            duration[train_index],
            train.loc[train_index, "reference_time"],
            values[valid_index],
            DURATION_COMPONENTS,
            seed=SEED + 300 + fold_number,
        )
        oof_baseline[valid_index] = baseline_prediction

        stacked_train_index = train_index[~np.isnan(output_oof[train_index])]
        stack_train = np.column_stack([values[stacked_train_index], output_oof[stacked_train_index]])
        stack_valid = np.column_stack([values[valid_index], output_oof[valid_index]])
        if len(stacked_train_index) < 300:
            raise ValueError(f"Insufficient prior OOF rows for {label} stack training.")
        line = [f"Fold {fold_number}/{len(folds)} {label}: baseline={wmape(duration[valid_index], baseline_prediction):.4f}"]
        for name, (candidate_name, iterations) in STACK_CANDIDATES.items():
            stacked_prediction = stack_model_predict(
                stack_train,
                duration[stacked_train_index],
                train.loc[stacked_train_index, "reference_time"],
                stack_valid,
                candidate_name,
                iterations,
                seed=SEED + 400 + fold_number,
            )
            oof_stacked[name][valid_index] = stacked_prediction
            line.append(f"{name}={wmape(duration[valid_index], stacked_prediction):.4f}")
        print("; ".join(line))

    observed = ~np.isnan(oof_baseline)
    baseline_score = wmape(duration[observed], oof_baseline[observed])
    stack_scores = {
        name: wmape(duration[observed], prediction[observed])
        for name, prediction in oof_stacked.items()
    }
    best_stack = min(stack_scores, key=stack_scores.get)
    best_weight = 0.0
    best_score = baseline_score
    for stack_weight in np.arange(0.0, 1.01, 0.1):
        combined = (
            (1.0 - stack_weight) * oof_baseline[observed]
            + stack_weight * oof_stacked[best_stack][observed]
        )
        score = wmape(duration[observed], combined)
        if score < best_score:
            best_weight = float(stack_weight)
            best_score = score
    print(f"Duration baseline OOF WMAPE={baseline_score:.4f}")
    print(f"Best standalone stack: {best_stack}, OOF WMAPE={stack_scores[best_stack]:.4f}")
    print(f"Selected duration blend: baseline={1.0 - best_weight:.1f}, {best_stack}={best_weight:.1f}; OOF WMAPE={best_score:.4f}")
    return best_stack, best_weight, baseline_score, best_score


def final_submission(
    features: pd.DataFrame,
    test_features: pd.DataFrame,
    train: pd.DataFrame,
    test_sample_ids: pd.Series,
    output_oof: np.ndarray,
    selected_stack: str,
    stack_weight: float,
) -> pd.DataFrame:
    values = features.to_numpy(dtype=float)
    test_values = test_features.to_numpy(dtype=float)
    output_train = train["target_output"].to_numpy(dtype=float)
    duration_train = train["target_duration"].to_numpy(dtype=float)
    output_test = catboost_blend_predict(
        values, output_train, train["reference_time"], test_values, OUTPUT_COMPONENTS, SEED, n_seeds=3
    )
    baseline_duration = catboost_blend_predict(
        values, duration_train, train["reference_time"], test_values, DURATION_COMPONENTS, SEED + 500, n_seeds=3
    )
    stacked_train_index = np.flatnonzero(~np.isnan(output_oof))
    stack_train = np.column_stack([values[stacked_train_index], output_oof[stacked_train_index]])
    stack_test = np.column_stack([test_values, output_test])
    candidate_name, iterations = STACK_CANDIDATES[selected_stack]
    stacked_duration = stack_model_predict(
        stack_train,
        duration_train[stacked_train_index],
        train.loc[stacked_train_index, "reference_time"],
        stack_test,
        candidate_name,
        iterations,
        seed=SEED + 600,
        n_seeds=3,
    )
    duration_test = (1.0 - stack_weight) * baseline_duration + stack_weight * stacked_duration
    prediction = np.column_stack([output_test, duration_test])
    lower = train[TARGETS].quantile(0.005).to_numpy()
    upper = train[TARGETS].quantile(0.995).to_numpy()
    prediction = np.clip(prediction, lower, upper)
    return pd.DataFrame(
        {
            "sample_id": test_sample_ids.to_numpy(),
            "pred_output": prediction[:, 0],
            "pred_duration": prediction[:, 1],
        }
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result_stacked.csv"))
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    train, test, process, events, history = read_inputs(args.data_dir)
    all_samples = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    print("Building causal feature matrix...")
    all_features = add_competition_features(build_features(all_samples, process, events, history))
    train_features = all_features.iloc[: len(train)].reset_index(drop=True)
    test_features = all_features.iloc[len(train) :].reset_index(drop=True)
    print(f"Feature matrix: {train_features.shape[0]} rows x {train_features.shape[1]} features")

    output_oof = build_output_oof(train_features, train)
    selected_stack, stack_weight, baseline_duration, stacked_duration = choose_duration_stack(
        train_features, train, output_oof
    )
    submission = final_submission(
        train_features,
        test_features,
        train,
        test["sample_id"],
        output_oof,
        selected_stack,
        stack_weight,
    )
    if len(submission) != len(test) or submission["sample_id"].duplicated().any():
        raise ValueError("Submission IDs are missing or duplicated.")
    if submission.isna().any().any() or not np.isfinite(submission.iloc[:, 1:].to_numpy()).all():
        raise ValueError("Submission contains missing or non-finite predictions.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False, encoding="utf-8", float_format="%.3f")
    print(f"Wrote {len(submission)} predictions to {args.output}")
    print(submission.describe().loc[["min", "mean", "max"]].round(3).to_string())
    print(
        "Use the stacked result only if its duration OOF WMAPE is below the baseline "
        f"({baseline_duration:.4f} -> {stacked_duration:.4f})."
    )


if __name__ == "__main__":
    main()
