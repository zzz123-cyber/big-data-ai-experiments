"""Strictly chronological OOF fusion with leakage-safe calibration.

For every validation month, each base model is trained only on earlier rows.
The blending weights and calibration are also fitted only on OOF predictions
from earlier months.  Thus neither layer can inspect the validation month's
labels before predicting it.  The final November prediction uses all historic
OOF rows to choose its fixed fusion and calibration rules.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble_models import (
    BASE_MODELS,
    blend_weights,
    catboost_prediction,
    extra_trees_prediction,
    hist_gradient_prediction,
)
from train_competitive import add_competition_features, build_folds, wmape
from train_submission import TARGETS, build_features, read_inputs
from tune_catboost import recency_weights


SEED = 20260915
OOF_START = pd.Timestamp("2024-05-01")
OOF_END = pd.Timestamp("2024-10-01")
CALIBRATION_HALF_LIFE_DAYS = 60.0


def predict_base_models(
    x_train: np.ndarray,
    y_train: np.ndarray,
    time_train: pd.Series,
    x_predict: np.ndarray,
    target: str,
    seed: int,
    n_catboost_seeds: int = 1,
    extra_trees_estimators: int = 350,
) -> dict[str, np.ndarray]:
    """Return same-target base predictions from a common time cutoff."""
    return {
        "catboost": catboost_prediction(
            x_train, y_train, time_train, x_predict, target, seed, n_seeds=n_catboost_seeds
        ),
        "extra_trees": extra_trees_prediction(
            x_train,
            y_train,
            time_train,
            x_predict,
            seed + 31,
            extra_trees_estimators,
        ),
        "hist_gradient": hist_gradient_prediction(
            x_train, y_train, time_train, x_predict, seed + 67
        ),
    }


def build_base_oof(features: pd.DataFrame, train: pd.DataFrame):
    """Build May--October base-model OOF predictions with expanding windows."""
    values = features.to_numpy(dtype=float)
    actual = train[TARGETS].to_numpy(dtype=float)
    oof = {
        target: {name: np.full(len(train), np.nan) for name in BASE_MODELS}
        for target in TARGETS
    }

    for start in pd.date_range(OOF_START, OOF_END, freq="MS"):
        end = start + pd.offsets.MonthBegin(1)
        train_index = np.flatnonzero((train["reference_time"] < start).to_numpy())
        valid_index = np.flatnonzero(
            ((train["reference_time"] >= start) & (train["reference_time"] < end)).to_numpy()
        )
        if len(train_index) == 0 or len(valid_index) == 0:
            continue
        print(f"Base OOF: {start.strftime('%Y-%m')} ({len(valid_index)} rows)")
        for target_index, target in enumerate(TARGETS):
            prediction = predict_base_models(
                values[train_index],
                actual[train_index, target_index],
                train.loc[train_index, "reference_time"],
                values[valid_index],
                target,
                SEED + start.month * 100 + target_index * 10,
            )
            for name, values_for_model in prediction.items():
                oof[target][name][valid_index] = values_for_model
    return oof


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """A deterministic weighted median used for robust MAE-aligned calibration."""
    finite = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not finite.any():
        return 0.0
    ordered = np.argsort(values[finite])
    sorted_values = values[finite][ordered]
    sorted_weights = weights[finite][ordered]
    return float(sorted_values[np.searchsorted(np.cumsum(sorted_weights), sorted_weights.sum() * 0.5)])


def fit_calibration(
    actual: np.ndarray,
    raw_prediction: np.ndarray,
    reference_time: pd.Series,
) -> tuple[str, float, float, float]:
    """Select no adjustment, an offset, or a scale using only past OOF rows."""
    weights = recency_weights(reference_time, CALIBRATION_HALF_LIFE_DAYS)
    residual = actual - raw_prediction
    offset = weighted_median(residual, weights)
    ratio = weighted_median(actual / np.maximum(raw_prediction, 1e-6), weights)
    ratio = float(np.clip(ratio, 0.85, 1.15))
    candidates = {
        "none": (1.0, 0.0),
        "offset": (1.0, offset),
        "scale": (ratio, 0.0),
    }
    selected_name = "none"
    selected_scale, selected_offset = candidates[selected_name]
    selected_score = wmape(actual, raw_prediction)
    for name, (scale, candidate_offset) in candidates.items():
        candidate = scale * raw_prediction + candidate_offset
        score = wmape(actual, candidate)
        if score < selected_score - 1e-12:
            selected_name = name
            selected_scale, selected_offset = scale, candidate_offset
            selected_score = score
    return selected_name, selected_scale, selected_offset, selected_score


def apply_calibration(prediction: np.ndarray, scale: float, offset: float) -> np.ndarray:
    return scale * prediction + offset


def strict_prequential_validation(
    train: pd.DataFrame,
    base_oof: dict[str, dict[str, np.ndarray]],
):
    """Validate July--October with weights/calibration learned only from prior OOF."""
    actual = train[TARGETS].to_numpy(dtype=float)
    folds = build_folds(train["reference_time"])
    fused_oof = {target: np.full(len(train), np.nan) for target in TARGETS}
    rows: list[dict[str, float | str]] = []

    for fold_number, (label, train_index, valid_index) in enumerate(folds, start=1):
        start = pd.Timestamp(f"{label}-01")
        print(f"Fold {fold_number}/{len(folds)}: strict validation {label} ({len(valid_index)} rows)")
        for target_index, target in enumerate(TARGETS):
            all_predictions = base_oof[target]
            complete = np.ones(len(train), dtype=bool)
            for name in BASE_MODELS:
                complete &= np.isfinite(all_predictions[name])
            prior_index = np.flatnonzero(
                complete & (train["reference_time"] < start).to_numpy()
            )
            if len(prior_index) < 100:
                raise ValueError(f"Not enough earlier OOF rows to fuse {target} for {label}.")
            prior_predictions = {name: all_predictions[name][prior_index] for name in BASE_MODELS}
            valid_predictions = {name: all_predictions[name][valid_index] for name in BASE_MODELS}
            if not all(np.isfinite(value).all() for value in valid_predictions.values()):
                raise ValueError(f"Missing base OOF prediction for {target} in {label}.")

            y_prior = actual[prior_index, target_index]
            weights, prior_blend_score = blend_weights(y_prior, prior_predictions)
            raw_prior = sum(weights[name] * prior_predictions[name] for name in BASE_MODELS)
            calibration_name, scale, offset, calibration_fit_score = fit_calibration(
                y_prior, raw_prior, train.loc[prior_index, "reference_time"]
            )
            raw_valid = sum(weights[name] * valid_predictions[name] for name in BASE_MODELS)
            lower = float(np.quantile(actual[train_index, target_index], 0.005))
            upper = float(np.quantile(actual[train_index, target_index], 0.995))
            calibrated_valid = np.clip(apply_calibration(raw_valid, scale, offset), lower, upper)
            fused_oof[target][valid_index] = calibrated_valid

            row: dict[str, float | str] = {
                "month": label,
                "target": target,
                "prior_oof_rows": float(len(prior_index)),
                "prior_blend_wmape": prior_blend_score,
                "calibration": calibration_name,
                "calibration_scale": scale,
                "calibration_offset": offset,
                "calibration_fit_wmape": calibration_fit_score,
                "raw_blend_wmape": wmape(actual[valid_index, target_index], raw_valid),
                "final_wmape": wmape(actual[valid_index, target_index], calibrated_valid),
            }
            for name in BASE_MODELS:
                row[f"weight_{name}"] = weights[name]
                row[f"{name}_wmape"] = wmape(actual[valid_index, target_index], valid_predictions[name])
            rows.append(row)
            weights_text = ", ".join(f"{name}={weights[name]:.1f}" for name in BASE_MODELS)
            print(
                f"  {target}: {weights_text}; calibration={calibration_name}; "
                f"raw={row['raw_blend_wmape']:.4f}; final={row['final_wmape']:.4f}"
            )

    errors = []
    base_errors = {name: [] for name in BASE_MODELS}
    for target_index, target in enumerate(TARGETS):
        observed = np.isfinite(fused_oof[target])
        errors.append(wmape(actual[observed, target_index], fused_oof[target][observed]))
        for name in BASE_MODELS:
            base_errors[name].append(
                wmape(actual[observed, target_index], base_oof[target][name][observed])
            )
    score = max(0.0, 100.0 * (1.0 - float(np.mean(errors))))
    print(
        f"Strict prequential validation: WMAPE output={errors[0]:.4f}, "
        f"duration={errors[1]:.4f}, score={score:.2f}"
    )
    for name, model_errors in base_errors.items():
        model_score = max(0.0, 100.0 * (1.0 - float(np.mean(model_errors))))
        print(
            f"Strict {name} baseline: WMAPE output={model_errors[0]:.4f}, "
            f"duration={model_errors[1]:.4f}, score={model_score:.2f}"
        )
    return fused_oof, pd.DataFrame(rows), errors, score


def choose_final_rules(train: pd.DataFrame, base_oof: dict[str, dict[str, np.ndarray]]):
    """Fit fixed November fusion and calibration rules using historic OOF only."""
    actual = train[TARGETS].to_numpy(dtype=float)
    selection = {}
    for target_index, target in enumerate(TARGETS):
        complete = np.ones(len(train), dtype=bool)
        for name in BASE_MODELS:
            complete &= np.isfinite(base_oof[target][name])
        index = np.flatnonzero(complete)
        prediction = {name: base_oof[target][name][index] for name in BASE_MODELS}
        weights, blend_score = blend_weights(actual[index, target_index], prediction)
        raw = sum(weights[name] * prediction[name] for name in BASE_MODELS)
        calibration_name, scale, offset, calibration_score = fit_calibration(
            actual[index, target_index], raw, train.loc[index, "reference_time"]
        )
        selection[target] = {
            "weights": weights,
            "calibration": calibration_name,
            "scale": scale,
            "offset": offset,
        }
        weights_text = ", ".join(f"{name}={weights[name]:.1f}" for name in BASE_MODELS)
        print(
            f"Final {target}: {weights_text}; calibration={calibration_name}; "
            f"OOF raw={blend_score:.4f}; calibrated={calibration_score:.4f}"
        )
    return selection


def final_predictions(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    train: pd.DataFrame,
    selection: dict,
) -> np.ndarray:
    x_train = train_features.to_numpy(dtype=float)
    x_test = test_features.to_numpy(dtype=float)
    prediction = np.zeros((len(test_features), len(TARGETS)))
    for target_index, target in enumerate(TARGETS):
        base_prediction = predict_base_models(
            x_train,
            train[target].to_numpy(dtype=float),
            train["reference_time"],
            x_test,
            target,
            SEED + 900 + target_index * 10,
            n_catboost_seeds=3,
            extra_trees_estimators=900,
        )
        rules = selection[target]
        raw = sum(rules["weights"][name] * base_prediction[name] for name in BASE_MODELS)
        prediction[:, target_index] = apply_calibration(raw, rules["scale"], rules["offset"])
    lower = train[TARGETS].quantile(0.005).to_numpy()
    upper = train[TARGETS].quantile(0.995).to_numpy()
    return np.clip(prediction, lower, upper)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result_fusion_calibrated.csv"))
    parser.add_argument("--summary", type=Path, default=Path("fusion_calibration_summary.csv"))
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    train, test, process, events, history = read_inputs(args.data_dir)
    all_samples = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    print("Building causal feature matrix...")
    all_features = add_competition_features(build_features(all_samples, process, events, history))
    train_features = all_features.iloc[: len(train)].reset_index(drop=True)
    test_features = all_features.iloc[len(train) :].reset_index(drop=True)
    print(f"Feature matrix: {train_features.shape[0]} rows x {train_features.shape[1]} features")

    base_oof = build_base_oof(train_features, train)
    _, summary, _, _ = strict_prequential_validation(train, base_oof)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, encoding="utf-8", float_format="%.6f")
    print(f"Wrote strict validation summary to {args.summary}")

    selection = choose_final_rules(train, base_oof)
    prediction = final_predictions(train_features, test_features, train, selection)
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
