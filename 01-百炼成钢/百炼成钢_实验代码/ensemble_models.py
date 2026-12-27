"""OOF-selected blend of CatBoost, Extra Trees, and HistGradientBoosting.

All model weights are selected on expanding time-window out-of-fold predictions.
No test label, future event, or unfinished historical batch is used.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

from train_competitive import add_competition_features, build_folds, wmape
from train_submission import TARGETS, build_features, read_inputs
from tune_catboost import CANDIDATES, make_model, recency_weights


SEED = 20260915
BASE_MODELS = ("catboost", "extra_trees", "hist_gradient")
CAT_COMPONENTS = {
    "target_output": (("shallow_60", 0.7, 240), ("recent_60", 0.3, 142)),
    "target_duration": (("recent_45", 0.9, 125), ("shallow_60", 0.1, 80)),
}


def impute(train_values: np.ndarray, predict_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    medians = np.nanmedian(train_values, axis=0)
    train_filled = np.where(np.isnan(train_values), medians, train_values)
    predict_filled = np.where(np.isnan(predict_values), medians, predict_values)
    return train_filled, predict_filled


def catboost_prediction(
    x_train: np.ndarray,
    y_train: np.ndarray,
    time_train: pd.Series,
    x_predict: np.ndarray,
    target: str,
    seed: int,
    n_seeds: int = 1,
) -> np.ndarray:
    prediction = np.zeros(len(x_predict))
    for name, component_weight, iterations in CAT_COMPONENTS[target]:
        candidate = CANDIDATES[name]
        weights = recency_weights(time_train, candidate["half_life_days"])
        component_predictions = []
        for seed_offset in range(n_seeds):
            model = make_model(
                candidate,
                seed=seed + seed_offset * 101,
                iterations=iterations,
                use_best_model=False,
            )
            model.fit(x_train, y_train, sample_weight=weights)
            component_predictions.append(model.predict(x_predict))
        prediction += component_weight * np.mean(component_predictions, axis=0)
    return prediction


def extra_trees_prediction(
    x_train: np.ndarray,
    y_train: np.ndarray,
    time_train: pd.Series,
    x_predict: np.ndarray,
    seed: int,
    n_estimators: int,
) -> np.ndarray:
    train_filled, predict_filled = impute(x_train, x_predict)
    model = ExtraTreesRegressor(
        n_estimators=n_estimators,
        max_features=0.70,
        min_samples_leaf=4,
        max_depth=None,
        n_jobs=-1,
        random_state=seed,
    )
    model.fit(train_filled, y_train, sample_weight=recency_weights(time_train, 60.0))
    return model.predict(predict_filled)


def hist_gradient_prediction(
    x_train: np.ndarray,
    y_train: np.ndarray,
    time_train: pd.Series,
    x_predict: np.ndarray,
    seed: int,
) -> np.ndarray:
    train_filled, predict_filled = impute(x_train, x_predict)
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.04,
        max_iter=350,
        max_leaf_nodes=15,
        min_samples_leaf=15,
        l2_regularization=4.0,
        early_stopping=False,
        random_state=seed,
    )
    model.fit(train_filled, y_train, sample_weight=recency_weights(time_train, 60.0))
    return model.predict(predict_filled)


def blend_weights(actual: np.ndarray, predictions: dict[str, np.ndarray]) -> tuple[dict[str, float], float]:
    """Search non-negative, 0.1-grid weights that sum to one under WMAPE."""
    best_score = np.inf
    best_weights: dict[str, float] = {}
    for cat_step in range(11):
        for extra_step in range(11 - cat_step):
            cat_weight = cat_step / 10.0
            extra_weight = extra_step / 10.0
            hist_weight = 1.0 - cat_weight - extra_weight
            prediction = (
                cat_weight * predictions["catboost"]
                + extra_weight * predictions["extra_trees"]
                + hist_weight * predictions["hist_gradient"]
            )
            score = wmape(actual, prediction)
            if score < best_score:
                best_score = score
                best_weights = {
                    "catboost": cat_weight,
                    "extra_trees": extra_weight,
                    "hist_gradient": hist_weight,
                }
    return best_weights, best_score


def cross_validate(features: pd.DataFrame, train: pd.DataFrame):
    values = features.to_numpy(dtype=float)
    actual = train[TARGETS].to_numpy(dtype=float)
    folds = build_folds(train["reference_time"])
    oof = {
        target: {model_name: np.full(len(train), np.nan) for model_name in BASE_MODELS}
        for target in TARGETS
    }

    for fold_number, (label, train_index, valid_index) in enumerate(folds, start=1):
        print(f"Fold {fold_number}/{len(folds)}: validation month {label} ({len(valid_index)} rows)")
        for target_index, target in enumerate(TARGETS):
            x_train, x_valid = values[train_index], values[valid_index]
            y_train = actual[train_index, target_index]
            time_train = train.loc[train_index, "reference_time"]
            predictions = {
                "catboost": catboost_prediction(
                    x_train, y_train, time_train, x_valid, target, SEED + fold_number * 100 + target_index
                ),
                "extra_trees": extra_trees_prediction(
                    x_train, y_train, time_train, x_valid, SEED + fold_number * 100 + target_index, 350
                ),
                "hist_gradient": hist_gradient_prediction(
                    x_train, y_train, time_train, x_valid, SEED + fold_number * 100 + target_index
                ),
            }
            for name, prediction in predictions.items():
                oof[target][name][valid_index] = prediction
            errors = ", ".join(
                f"{name}={wmape(actual[valid_index, target_index], prediction):.4f}"
                for name, prediction in predictions.items()
            )
            print(f"  {target}: {errors}")

    selection = {}
    summary_rows = []
    for target_index, target in enumerate(TARGETS):
        observed = ~np.isnan(oof[target]["catboost"])
        target_predictions = {name: oof[target][name][observed] for name in BASE_MODELS}
        target_actual = actual[observed, target_index]
        weights, ensemble_score = blend_weights(target_actual, target_predictions)
        base_scores = {name: wmape(target_actual, prediction) for name, prediction in target_predictions.items()}
        selection[target] = weights
        summary_rows.append({"target": target, **base_scores, **{f"weight_{k}": v for k, v in weights.items()}, "ensemble_wmape": ensemble_score})
        weights_text = ", ".join(f"{name}={weight:.1f}" for name, weight in weights.items())
        print(f"Selected {target}: {weights_text}; ensemble WMAPE={ensemble_score:.4f}")

    summary = pd.DataFrame(summary_rows)
    score = max(0.0, 100.0 * (1.0 - summary["ensemble_wmape"].mean()))
    print(f"OOF ensemble validation score: {score:.2f}")
    return selection, summary


def final_predictions(features: pd.DataFrame, test_features: pd.DataFrame, train: pd.DataFrame, selection: dict):
    x_train = features.to_numpy(dtype=float)
    x_test = test_features.to_numpy(dtype=float)
    prediction = np.zeros((len(test_features), len(TARGETS)))
    for target_index, target in enumerate(TARGETS):
        target_predictions = {
            "catboost": catboost_prediction(
                x_train, train[target].to_numpy(), train["reference_time"], x_test, target, SEED, n_seeds=3
            ),
            "extra_trees": extra_trees_prediction(
                x_train, train[target].to_numpy(), train["reference_time"], x_test, SEED + target_index, 900
            ),
            "hist_gradient": hist_gradient_prediction(
                x_train, train[target].to_numpy(), train["reference_time"], x_test, SEED + target_index
            ),
        }
        prediction[:, target_index] = sum(
            selection[target][name] * target_predictions[name] for name in BASE_MODELS
        )
    return prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result_ensemble.csv"))
    parser.add_argument("--summary", type=Path, default=Path("ensemble_summary.csv"))
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    train, test, process, events, history = read_inputs(args.data_dir)
    all_samples = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    print("Building causal feature matrix...")
    all_features = add_competition_features(build_features(all_samples, process, events, history))
    train_features = all_features.iloc[: len(train)].reset_index(drop=True)
    test_features = all_features.iloc[len(train) :].reset_index(drop=True)
    print(f"Feature matrix: {train_features.shape[0]} rows x {train_features.shape[1]} features")

    selection, summary = cross_validate(train_features, train)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, encoding="utf-8", float_format="%.6f")
    print(f"Wrote ensemble summary to {args.summary}")

    prediction = final_predictions(train_features, test_features, train, selection)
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
        raise ValueError("Submission contains missing or non-finite predictions.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False, encoding="utf-8", float_format="%.3f")
    print(f"Wrote {len(submission)} predictions to {args.output}")
    print(submission.describe().loc[["min", "mean", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
