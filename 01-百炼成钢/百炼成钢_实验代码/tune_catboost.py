"""Tune causal CatBoost candidates with expanding-window WMAPE validation.

Upload this file beside train_submission.py and train_competitive.py, then run
it in the Ubuntu virtual environment.  It writes both a tuning summary and a
new candidate submission without using hidden test labels.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from train_competitive import add_competition_features, build_folds, wmape
from train_submission import TARGETS, build_features, read_inputs


SEED = 20260915
ITERATIONS = 1100
CANDIDATES = {
    "baseline_120": {
        "half_life_days": 120.0,
        "depth": 6,
        "learning_rate": 0.035,
        "l2_leaf_reg": 7.0,
        "random_strength": 0.5,
        "bagging_temperature": 0.5,
    },
    "recent_60": {
        "half_life_days": 60.0,
        "depth": 6,
        "learning_rate": 0.030,
        "l2_leaf_reg": 12.0,
        "random_strength": 0.4,
        "bagging_temperature": 0.5,
    },
    "recent_45": {
        "half_life_days": 45.0,
        "depth": 6,
        "learning_rate": 0.025,
        "l2_leaf_reg": 15.0,
        "random_strength": 0.3,
        "bagging_temperature": 0.4,
    },
    "shallow_60": {
        "half_life_days": 60.0,
        "depth": 5,
        "learning_rate": 0.040,
        "l2_leaf_reg": 12.0,
        "random_strength": 0.5,
        "bagging_temperature": 0.5,
    },
    "deep_90": {
        "half_life_days": 90.0,
        "depth": 8,
        "learning_rate": 0.022,
        "l2_leaf_reg": 14.0,
        "random_strength": 0.8,
        "bagging_temperature": 0.8,
    },
    "stable_90": {
        "half_life_days": 90.0,
        "depth": 7,
        "learning_rate": 0.025,
        "l2_leaf_reg": 20.0,
        "random_strength": 0.1,
        "bagging_temperature": 0.2,
    },
}


def recency_weights(reference_time: pd.Series, half_life_days: float) -> np.ndarray:
    age_days = (reference_time - reference_time.max()).dt.total_seconds().to_numpy() / 86400.0
    return np.exp(np.log(0.5) * (-age_days) / half_life_days)


def cat_params(candidate: dict) -> dict:
    return {key: value for key, value in candidate.items() if key != "half_life_days"}


def make_model(candidate: dict, seed: int, iterations: int, use_best_model: bool):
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
        **cat_params(candidate),
    )


def evaluate_candidates(features: pd.DataFrame, train: pd.DataFrame):
    values = features.to_numpy(dtype=float)
    actual = train[TARGETS].to_numpy(dtype=float)
    folds = build_folds(train["reference_time"])
    if not folds:
        raise ValueError("No chronological validation folds were created.")

    oof = {
        target: {name: np.full(len(train), np.nan) for name in CANDIDATES}
        for target in TARGETS
    }
    best_iterations = {
        target: {name: [] for name in CANDIDATES} for target in TARGETS
    }

    for fold_number, (label, train_index, valid_index) in enumerate(folds, start=1):
        print(f"Fold {fold_number}/{len(folds)}: validation month {label} ({len(valid_index)} rows)")
        for name, candidate in CANDIDATES.items():
            weights = recency_weights(
                train.loc[train_index, "reference_time"], candidate["half_life_days"]
            )
            fold_errors = []
            for target_index, target in enumerate(TARGETS):
                model = make_model(
                    candidate,
                    seed=SEED + fold_number * 100 + target_index * 10,
                    iterations=ITERATIONS,
                    use_best_model=True,
                )
                model.fit(
                    values[train_index],
                    actual[train_index, target_index],
                    sample_weight=weights,
                    eval_set=(values[valid_index], actual[valid_index, target_index]),
                )
                prediction = model.predict(values[valid_index])
                oof[target][name][valid_index] = prediction
                iteration = model.get_best_iteration()
                best_iterations[target][name].append(
                    ITERATIONS if iteration < 0 else iteration + 1
                )
                fold_errors.append(wmape(actual[valid_index, target_index], prediction))
            print(
                f"  {name:13s} half-life={candidate['half_life_days']:>3.0f}d "
                f"output={fold_errors[0]:.4f} duration={fold_errors[1]:.4f}"
            )

    summary_rows = []
    selection = {}
    for target_index, target in enumerate(TARGETS):
        scores = {}
        for name in CANDIDATES:
            predicted = oof[target][name]
            observed = ~np.isnan(predicted)
            score = wmape(actual[observed, target_index], predicted[observed])
            scores[name] = score
            summary_rows.append(
                {
                    "target": target,
                    "candidate": name,
                    "half_life_days": CANDIDATES[name]["half_life_days"],
                    "wmape": score,
                    "median_best_iterations": int(np.median(best_iterations[target][name])),
                }
            )
        ranked = sorted(scores, key=scores.get)
        first, second = ranked[:2]
        observed = ~np.isnan(oof[target][first])
        best_weight = 1.0
        best_score = scores[first]
        for first_weight in np.arange(0.0, 1.01, 0.1):
            candidate_prediction = (
                first_weight * oof[target][first]
                + (1.0 - first_weight) * oof[target][second]
            )
            candidate_score = wmape(
                actual[observed, target_index], candidate_prediction[observed]
            )
            if candidate_score < best_score:
                best_weight = float(first_weight)
                best_score = candidate_score
        selection[target] = {
            "first": first,
            "first_weight": best_weight,
            "second": second,
            "second_weight": 1.0 - best_weight,
            "wmape": best_score,
        }
        print(
            f"Selected {target}: {first} × {best_weight:.1f} + "
            f"{second} × {1.0 - best_weight:.1f}; OOF WMAPE={best_score:.4f}"
        )

    combined_score = max(
        0.0,
        100.0 * (1.0 - np.mean([selection[target]["wmape"] for target in TARGETS])),
    )
    print(f"Selected-model rolling validation score: {combined_score:.2f}")
    return selection, best_iterations, pd.DataFrame(summary_rows).sort_values(["target", "wmape"])


def train_final_models(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    train: pd.DataFrame,
    selection: dict,
    best_iterations: dict,
) -> np.ndarray:
    x_train = train_features.to_numpy(dtype=float)
    x_test = test_features.to_numpy(dtype=float)
    output = np.zeros((len(test_features), len(TARGETS)))
    for target_index, target in enumerate(TARGETS):
        blended_prediction = np.zeros(len(test_features))
        for name_key, weight_key in (("first", "first_weight"), ("second", "second_weight")):
            name = selection[target][name_key]
            weight = selection[target][weight_key]
            if weight <= 0:
                continue
            candidate = CANDIDATES[name]
            iterations = int(np.median(best_iterations[target][name]))
            iterations = max(80, iterations)
            weights = recency_weights(train["reference_time"], candidate["half_life_days"])
            seed_predictions = []
            for seed in (SEED, SEED + 101, SEED + 303):
                model = make_model(candidate, seed=seed, iterations=iterations, use_best_model=False)
                model.fit(x_train, train[target], sample_weight=weights)
                seed_predictions.append(model.predict(x_test))
            blended_prediction += weight * np.mean(seed_predictions, axis=0)
            print(
                f"Final {target}: {name} × {weight:.1f}, "
                f"half-life={candidate['half_life_days']:.0f}d, iterations={iterations}"
            )
        output[:, target_index] = blended_prediction
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result_tuned.csv"))
    parser.add_argument("--summary", type=Path, default=Path("tuning_summary.csv"))
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    train, test, process, events, history = read_inputs(args.data_dir)
    all_samples = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    print("Building causal feature matrix...")
    all_features = add_competition_features(build_features(all_samples, process, events, history))
    train_features = all_features.iloc[: len(train)].reset_index(drop=True)
    test_features = all_features.iloc[len(train) :].reset_index(drop=True)
    print(f"Feature matrix: {train_features.shape[0]} rows x {train_features.shape[1]} features")

    selection, best_iterations, summary = evaluate_candidates(train_features, train)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, encoding="utf-8", float_format="%.6f")
    print(f"Wrote candidate summary to {args.summary}")

    prediction = train_final_models(train_features, test_features, train, selection, best_iterations)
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
