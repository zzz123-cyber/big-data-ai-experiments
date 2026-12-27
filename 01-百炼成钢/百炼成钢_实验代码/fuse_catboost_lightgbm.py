"""Strict chronological OOF fusion of the selected CatBoost and LightGBM models.

Every base prediction for a validation month uses only prior observations.  A
prequential audit additionally chooses that month's blend weight using only
OOF predictions from earlier validation months.  Final November weights use
all July--October OOF data, which is information available before the test
period begins.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from feature_ablation import COMPONENTS, enhanced_feature_bundles, tuned_fold_prediction
from select_features_catboost import rank_features
from train_competitive import add_competition_features, build_folds, wmape
from train_lightgbm import CANDIDATES as LGB_CANDIDATES
from train_lightgbm import fit_fold as lightgbm_fold_prediction
from train_lightgbm import make_model as make_lightgbm
from train_submission import TARGETS, build_features, read_inputs
from tune_catboost import CANDIDATES as CAT_CANDIDATES
from tune_catboost import SEED, make_model as make_catboost, recency_weights


FEATURE_COUNTS = {
    "target_output": 468,
    "target_duration": 360,
}
LIGHTGBM_SELECTION = {
    "target_output": "expressive_90",
    "target_duration": "compact_60",
}
BLEND_WEIGHTS = np.round(np.arange(0.0, 1.0001, 0.05), 2)


def choose_columns(
    values: np.ndarray,
    train_index: np.ndarray,
    targets: np.ndarray,
    reference_time: pd.Series,
    target: str,
    ranking_seed: int,
) -> np.ndarray:
    """Use all output features and a training-only Top-360 duration subset."""
    count = FEATURE_COUNTS[target]
    if count >= values.shape[1]:
        return np.arange(values.shape[1])
    target_index = TARGETS.index(target)
    ranking, _ = rank_features(
        values[train_index],
        targets[train_index, target_index],
        reference_time.iloc[train_index],
        target,
        ranking_seed,
    )
    return np.sort(ranking[:count])


def best_catboost_weight(actual: np.ndarray, catboost: np.ndarray, lightgbm: np.ndarray) -> tuple[float, float]:
    """Grid-search WMAPE, preferring CatBoost when weights are tied."""
    errors = []
    for weight in BLEND_WEIGHTS:
        errors.append(wmape(actual, weight * catboost + (1.0 - weight) * lightgbm))
    best_error = min(errors)
    tied_weights = [weight for weight, error in zip(BLEND_WEIGHTS, errors) if error <= best_error + 1e-12]
    return float(max(tied_weights)), float(best_error)


def score_pair(actual: np.ndarray, predictions: np.ndarray) -> tuple[float, float, float]:
    output_error = wmape(actual[:, 0], predictions[:, 0])
    duration_error = wmape(actual[:, 1], predictions[:, 1])
    score = max(0.0, 100.0 * (1.0 - 0.5 * output_error - 0.5 * duration_error))
    return output_error, duration_error, score


def catboost_fold(
    values: np.ndarray,
    targets: np.ndarray,
    reference_time: pd.Series,
    train_index: np.ndarray,
    valid_index: np.ndarray,
    target_index: int,
    columns: np.ndarray,
    fold_number: int,
) -> tuple[np.ndarray, dict[str, int]]:
    target = TARGETS[target_index]
    return tuned_fold_prediction(
        values[train_index][:, columns],
        targets[train_index, target_index],
        reference_time.iloc[train_index],
        values[valid_index][:, columns],
        targets[valid_index, target_index],
        target,
        # Matches the corrected feature-selection experiment's history bundle.
        SEED + fold_number * 1000 + 3 * 100 + target_index * 10,
    )


def lightgbm_fold(
    values: np.ndarray,
    targets: np.ndarray,
    reference_time: pd.Series,
    train_index: np.ndarray,
    valid_index: np.ndarray,
    target_index: int,
    columns: np.ndarray,
    fold_number: int,
) -> tuple[np.ndarray, int]:
    target = TARGETS[target_index]
    name = LIGHTGBM_SELECTION[target]
    candidate_index = list(LGB_CANDIDATES).index(name)
    return lightgbm_fold_prediction(
        values,
        targets,
        reference_time,
        train_index,
        valid_index,
        target_index,
        columns,
        LGB_CANDIDATES[name],
        SEED + fold_number * 1000 + target_index * 100 + candidate_index * 11,
    )


def make_oof_predictions(values: np.ndarray, train: pd.DataFrame):
    """Produce aligned CatBoost and LightGBM OOF predictions and strict audit."""
    targets = train[TARGETS].to_numpy(dtype=float)
    folds = build_folds(train["reference_time"])
    cat_oof = np.full_like(targets, np.nan)
    lgb_oof = np.full_like(targets, np.nan)
    strict_oof = np.full_like(targets, np.nan)
    cat_iterations = {target: {name: [] for name, _ in COMPONENTS[target]} for target in TARGETS}
    lgb_iterations = {target: [] for target in TARGETS}
    fold_rows = []

    for fold_number, (label, train_index, valid_index) in enumerate(folds, start=1):
        print(f"Fold {fold_number}/{len(folds)}: strict validation {label} ({len(valid_index)} rows)")
        for target_index, target in enumerate(TARGETS):
            columns = choose_columns(
                values,
                train_index,
                targets,
                train["reference_time"],
                target,
                SEED + fold_number * 1000 + target_index * 101,
            )
            cat_prediction, iterations = catboost_fold(
                values,
                targets,
                train["reference_time"],
                train_index,
                valid_index,
                target_index,
                columns,
                fold_number,
            )
            lgb_prediction, lgb_iteration = lightgbm_fold(
                values,
                targets,
                train["reference_time"],
                train_index,
                valid_index,
                target_index,
                columns,
                fold_number,
            )
            cat_oof[valid_index, target_index] = cat_prediction
            lgb_oof[valid_index, target_index] = lgb_prediction
            for name, iteration in iterations.items():
                cat_iterations[target][name].append(iteration)
            lgb_iterations[target].append(lgb_iteration)

            past = np.isfinite(cat_oof[:, target_index]) & np.isfinite(lgb_oof[:, target_index])
            past[valid_index] = False
            if past.any():
                strict_weight, _ = best_catboost_weight(
                    targets[past, target_index],
                    cat_oof[past, target_index],
                    lgb_oof[past, target_index],
                )
            else:
                strict_weight = 1.0
            strict_prediction = strict_weight * cat_prediction + (1.0 - strict_weight) * lgb_prediction
            strict_oof[valid_index, target_index] = strict_prediction
            cat_error = wmape(targets[valid_index, target_index], cat_prediction)
            lgb_error = wmape(targets[valid_index, target_index], lgb_prediction)
            strict_error = wmape(targets[valid_index, target_index], strict_prediction)
            print(
                f"  {target:15s} features={len(columns):>3d}; cat={cat_error:.4f}; "
                f"lgb={lgb_error:.4f}; cat_weight={strict_weight:.2f}; strict={strict_error:.4f}"
            )
            fold_rows.append(
                {
                    "stage": "prequential_fold",
                    "fold": label,
                    "target": target,
                    "feature_count": len(columns),
                    "catboost_weight": strict_weight,
                    "catboost_wmape": cat_error,
                    "lightgbm_wmape": lgb_error,
                    "fused_wmape": strict_error,
                }
            )

    observed = np.isfinite(cat_oof).all(axis=1) & np.isfinite(lgb_oof).all(axis=1)
    global_blend = np.zeros_like(targets)
    final_weights = {}
    for target_index, target in enumerate(TARGETS):
        weight, error = best_catboost_weight(
            targets[observed, target_index],
            cat_oof[observed, target_index],
            lgb_oof[observed, target_index],
        )
        final_weights[target] = weight
        global_blend[:, target_index] = (
            weight * cat_oof[:, target_index] + (1.0 - weight) * lgb_oof[:, target_index]
        )
        cat_error = wmape(targets[observed, target_index], cat_oof[observed, target_index])
        lgb_error = wmape(targets[observed, target_index], lgb_oof[observed, target_index])
        print(
            f"Final OOF {target}: cat={cat_error:.4f}; lgb={lgb_error:.4f}; "
            f"cat_weight={weight:.2f}; fused={error:.4f}"
        )
        fold_rows.append(
            {
                "stage": "final_oof_selection",
                "fold": "all",
                "target": target,
                "feature_count": FEATURE_COUNTS[target],
                "catboost_weight": weight,
                "catboost_wmape": cat_error,
                "lightgbm_wmape": lgb_error,
                "fused_wmape": error,
            }
        )

    cat_scores = score_pair(targets[observed], cat_oof[observed])
    lgb_scores = score_pair(targets[observed], lgb_oof[observed])
    global_scores = score_pair(targets[observed], global_blend[observed])
    strict_scores = score_pair(targets[observed], strict_oof[observed])
    print(
        f"CatBoost OOF score={cat_scores[2]:.2f}; LightGBM OOF score={lgb_scores[2]:.2f}; "
        f"global fusion score={global_scores[2]:.2f}; strict prequential fusion score={strict_scores[2]:.2f}"
    )
    return final_weights, cat_iterations, lgb_iterations, pd.DataFrame(fold_rows), cat_oof, lgb_oof, global_blend


def final_catboost_prediction(
    values: np.ndarray,
    test_values: np.ndarray,
    targets: np.ndarray,
    reference_time: pd.Series,
    target: str,
    columns: np.ndarray,
    iteration_history: dict[str, list[int]],
) -> np.ndarray:
    target_index = TARGETS.index(target)
    prediction = np.zeros(len(test_values))
    for component_number, (name, component_weight) in enumerate(COMPONENTS[target]):
        candidate = CAT_CANDIDATES[name]
        iterations = max(80, int(np.median(iteration_history[name])))
        seed_predictions = []
        for seed_offset in (0, 101, 303):
            model = make_catboost(
                candidate,
                seed=SEED + target_index * 1000 + component_number * 100 + seed_offset,
                iterations=iterations,
                use_best_model=False,
            )
            model.fit(
                values[:, columns],
                targets[:, target_index],
                sample_weight=recency_weights(reference_time, candidate["half_life_days"]),
            )
            seed_predictions.append(model.predict(test_values[:, columns]))
        prediction += component_weight * np.mean(seed_predictions, axis=0)
        print(f"Final CatBoost {target}: {name} × {component_weight:.1f}, iterations={iterations}")
    return prediction


def final_lightgbm_prediction(
    values: np.ndarray,
    test_values: np.ndarray,
    targets: np.ndarray,
    reference_time: pd.Series,
    target: str,
    columns: np.ndarray,
    iteration_history: list[int],
) -> np.ndarray:
    target_index = TARGETS.index(target)
    name = LIGHTGBM_SELECTION[target]
    candidate = LGB_CANDIDATES[name]
    iterations = max(80, int(np.median(iteration_history)))
    seed_predictions = []
    weights = recency_weights(reference_time, candidate["half_life_days"])
    for seed_offset in (0, 101, 303):
        model = make_lightgbm(candidate, SEED + target_index * 10000 + seed_offset, iterations)
        model.fit(values[:, columns], targets[:, target_index], sample_weight=weights)
        seed_predictions.append(model.predict(test_values[:, columns]))
    print(f"Final LightGBM {target}: {name}, iterations={iterations}")
    return np.mean(seed_predictions, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result_cat_lgb_fusion.csv"))
    parser.add_argument("--summary", type=Path, default=Path("cat_lgb_fusion_summary.csv"))
    parser.add_argument("--oof", type=Path, default=Path("cat_lgb_oof_predictions.csv"))
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    train, test, process, events, history = read_inputs(args.data_dir)
    all_samples = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    print("Building causal history_dynamics features...")
    base_features = add_competition_features(build_features(all_samples, process, events, history))
    all_features = enhanced_feature_bundles(base_features)["history_dynamics"]
    values = all_features.iloc[: len(train)].to_numpy(dtype=float)
    test_values = all_features.iloc[len(train) :].to_numpy(dtype=float)
    targets = train[TARGETS].to_numpy(dtype=float)
    print(f"Feature matrix: {len(train)} rows x {values.shape[1]} features")

    final_weights, cat_iterations, lgb_iterations, summary, cat_oof, lgb_oof, global_blend = make_oof_predictions(values, train)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, encoding="utf-8", float_format="%.6f")
    observed = np.isfinite(cat_oof).all(axis=1) & np.isfinite(lgb_oof).all(axis=1)
    oof_frame = pd.DataFrame(
        {
            "sample_id": train.loc[observed, "sample_id"].to_numpy(),
            "reference_time": train.loc[observed, "reference_time"].to_numpy(),
            "target_output": targets[observed, 0],
            "target_duration": targets[observed, 1],
            "cat_pred_output": cat_oof[observed, 0],
            "cat_pred_duration": cat_oof[observed, 1],
            "lgb_pred_output": lgb_oof[observed, 0],
            "lgb_pred_duration": lgb_oof[observed, 1],
            "fused_pred_output": global_blend[observed, 0],
            "fused_pred_duration": global_blend[observed, 1],
        }
    )
    args.oof.parent.mkdir(parents=True, exist_ok=True)
    oof_frame.to_csv(args.oof, index=False, encoding="utf-8", float_format="%.6f")
    print(f"Wrote fusion summary to {args.summary}")
    print(f"Wrote aligned OOF predictions to {args.oof}")

    final_prediction = np.zeros((len(test), len(TARGETS)))
    full_index = np.arange(len(train))
    for target_index, target in enumerate(TARGETS):
        columns = choose_columns(
            values,
            full_index,
            targets,
            train["reference_time"],
            target,
            SEED + 9000 + target_index * 101,
        )
        cat_prediction = final_catboost_prediction(
            values,
            test_values,
            targets,
            train["reference_time"],
            target,
            columns,
            cat_iterations[target],
        )
        lgb_prediction = final_lightgbm_prediction(
            values,
            test_values,
            targets,
            train["reference_time"],
            target,
            columns,
            lgb_iterations[target],
        )
        weight = final_weights[target]
        final_prediction[:, target_index] = weight * cat_prediction + (1.0 - weight) * lgb_prediction
        print(f"Final fusion {target}: CatBoost weight={weight:.2f}, LightGBM weight={1.0 - weight:.2f}")

    lower = train[TARGETS].quantile(0.005).to_numpy()
    upper = train[TARGETS].quantile(0.995).to_numpy()
    final_prediction = np.clip(final_prediction, lower, upper)
    submission = pd.DataFrame(
        {
            "sample_id": test["sample_id"].to_numpy(),
            "pred_output": final_prediction[:, 0],
            "pred_duration": final_prediction[:, 1],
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
