"""Leakage-safe multi-output CatBoost experiment for the industrial challenge.

One CatBoost model jointly predicts target_output and target_duration using
MultiRMSE.  Every candidate is evaluated only with expanding chronological
folds.  Targets are normalized using each fold's training-only mean before
fitting, so output's larger physical scale does not dominate the joint loss.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from feature_ablation import enhanced_feature_bundles
from train_competitive import add_competition_features, build_folds, wmape
from train_submission import TARGETS, build_features, read_inputs


SEED = 20260915
MAX_ITERATIONS = 1200

# A compact, deliberately shared search.  Unlike the two independent models,
# each option must use a single setting for both targets.
CANDIDATES = {
    "shared_60": {
        "half_life_days": 60.0,
        "depth": 6,
        "learning_rate": 0.030,
        "l2_leaf_reg": 12.0,
        "random_strength": 0.4,
        "bagging_temperature": 0.5,
    },
    "shallow_60": {
        "half_life_days": 60.0,
        "depth": 5,
        "learning_rate": 0.040,
        "l2_leaf_reg": 12.0,
        "random_strength": 0.5,
        "bagging_temperature": 0.5,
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
    """Training-only exponential time weights for an expanding fold."""
    age_days = (reference_time - reference_time.max()).dt.total_seconds().to_numpy() / 86400.0
    return np.exp(np.log(0.5) * (-age_days) / half_life_days)


def make_model(candidate: dict, seed: int, iterations: int, use_best_model: bool) -> CatBoostRegressor:
    parameters = {key: value for key, value in candidate.items() if key != "half_life_days"}
    return CatBoostRegressor(
        loss_function="MultiRMSE",
        eval_metric="MultiRMSE",
        iterations=iterations,
        random_seed=seed,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
        od_type="Iter",
        od_wait=120,
        use_best_model=use_best_model,
        **parameters,
    )


def score_pair(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float, float]:
    output_error = wmape(actual[:, 0], predicted[:, 0])
    duration_error = wmape(actual[:, 1], predicted[:, 1])
    score = max(0.0, 100.0 * (1.0 - 0.5 * output_error - 0.5 * duration_error))
    return output_error, duration_error, score


def fold_prediction(
    values: np.ndarray,
    targets: np.ndarray,
    reference_time: pd.Series,
    train_index: np.ndarray,
    valid_index: np.ndarray,
    candidate: dict,
    seed: int,
) -> tuple[np.ndarray, int]:
    """Fit one future-safe fold and return predictions in the original units."""
    target_scale = targets[train_index].mean(axis=0)
    target_scale[target_scale < 1e-6] = 1.0
    model = make_model(candidate, seed, MAX_ITERATIONS, use_best_model=True)
    model.fit(
        values[train_index],
        targets[train_index] / target_scale,
        sample_weight=recency_weights(reference_time.iloc[train_index], candidate["half_life_days"]),
        eval_set=(values[valid_index], targets[valid_index] / target_scale),
    )
    best_iteration = model.get_best_iteration()
    used_iterations = MAX_ITERATIONS if best_iteration < 0 else best_iteration + 1
    prediction = np.asarray(model.predict(values[valid_index]), dtype=float) * target_scale
    return prediction, used_iterations


def evaluate_candidates(values: np.ndarray, train: pd.DataFrame) -> tuple[str, dict[str, list[int]], pd.DataFrame]:
    """Select the single shared model by strict rolling validation score."""
    targets = train[TARGETS].to_numpy(dtype=float)
    folds = build_folds(train["reference_time"])
    if not folds:
        raise ValueError("No chronological validation folds were created.")

    oof = {name: np.full_like(targets, np.nan) for name in CANDIDATES}
    best_iterations = {name: [] for name in CANDIDATES}
    for fold_number, (label, train_index, valid_index) in enumerate(folds, start=1):
        print(f"Fold {fold_number}/{len(folds)}: validation month {label} ({len(valid_index)} rows)")
        for candidate_number, (name, candidate) in enumerate(CANDIDATES.items()):
            prediction, used_iterations = fold_prediction(
                values,
                targets,
                train["reference_time"],
                train_index,
                valid_index,
                candidate,
                SEED + fold_number * 100 + candidate_number * 11,
            )
            oof[name][valid_index] = prediction
            best_iterations[name].append(used_iterations)
            output_error, duration_error, score = score_pair(targets[valid_index], prediction)
            print(
                f"  {name:11s} half-life={candidate['half_life_days']:>3.0f}d "
                f"output={output_error:.4f} duration={duration_error:.4f} score={score:.2f}"
            )

    rows = []
    candidate_scores = {}
    for name in CANDIDATES:
        observed = np.isfinite(oof[name][:, 0])
        output_error, duration_error, score = score_pair(targets[observed], oof[name][observed])
        candidate_scores[name] = score
        rows.append(
            {
                "candidate": name,
                "half_life_days": CANDIDATES[name]["half_life_days"],
                "oof_wmape_output": output_error,
                "oof_wmape_duration": duration_error,
                "oof_score": score,
                "median_best_iterations": int(np.median(best_iterations[name])),
            }
        )
    selected = max(candidate_scores, key=candidate_scores.get)
    summary = pd.DataFrame(rows).sort_values("oof_score", ascending=False)
    selected_row = summary.loc[summary["candidate"] == selected].iloc[0]
    print(
        f"Selected shared model: {selected}; OOF WMAPE output={selected_row['oof_wmape_output']:.4f}, "
        f"duration={selected_row['oof_wmape_duration']:.4f}, score={selected_row['oof_score']:.2f}"
    )
    return selected, best_iterations, summary


def final_prediction(
    values: np.ndarray,
    test_values: np.ndarray,
    train: pd.DataFrame,
    candidate: dict,
    iterations: int,
) -> np.ndarray:
    """Average three all-history joint models, then return physical units."""
    targets = train[TARGETS].to_numpy(dtype=float)
    target_scale = targets.mean(axis=0)
    weights = recency_weights(train["reference_time"], candidate["half_life_days"])
    predictions = []
    for seed_offset in (0, 101, 303):
        model = make_model(candidate, SEED + 1000 + seed_offset, iterations, use_best_model=False)
        model.fit(values, targets / target_scale, sample_weight=weights)
        predictions.append(np.asarray(model.predict(test_values), dtype=float) * target_scale)
    return np.mean(predictions, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result_multioutput.csv"))
    parser.add_argument("--summary", type=Path, default=Path("multioutput_summary.csv"))
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    train, test, process, events, history = read_inputs(args.data_dir)
    all_samples = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    print("Building causal history_dynamics features...")
    base_features = add_competition_features(build_features(all_samples, process, events, history))
    all_features = enhanced_feature_bundles(base_features)["history_dynamics"]
    values = all_features.iloc[: len(train)].to_numpy(dtype=float)
    test_values = all_features.iloc[len(train) :].to_numpy(dtype=float)
    print(f"Feature matrix: {len(train)} rows x {values.shape[1]} features")

    selected, best_iterations, summary = evaluate_candidates(values, train)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, encoding="utf-8", float_format="%.6f")
    print(f"Wrote multi-output validation summary to {args.summary}")

    final_iterations = max(80, int(np.median(best_iterations[selected])))
    print(
        f"Final shared model: {selected}, half-life={CANDIDATES[selected]['half_life_days']:.0f}d, "
        f"iterations={final_iterations}; averaging 3 seeds"
    )
    prediction = final_prediction(values, test_values, train, CANDIDATES[selected], final_iterations)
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
