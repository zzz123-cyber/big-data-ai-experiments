#!/usr/bin/env python3
"""Choose and apply a CNN/fusion ensemble using leakage-safe OOF predictions.

Pass the CNN baseline run directory first and the CNN-plus-geometry run directory
second. The script searches a coarse blend weight and several optional temporal
smoothers using labelled OOF predictions. OOF smoothing is performed separately
inside every consecutive validation block, then the chosen recipe is applied to
the two test submissions.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class OofData:
    names: list[str]
    targets: np.ndarray
    predictions: np.ndarray
    folds: np.ndarray


@dataclass
class SubmissionData:
    names: list[str]
    predictions: np.ndarray


def numeric_stem(name: str) -> int:
    try:
        return int(Path(name).stem)
    except ValueError as error:
        raise ValueError(f"Expected an integer image filename, got {name!r}") from error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize a baseline/fusion depth ensemble")
    parser.add_argument(
        "--baseline_dir",
        type=Path,
        required=True,
        help="Run directory containing baseline validation_predictions.csv and submission.txt",
    )
    parser.add_argument(
        "--fusion_dir",
        type=Path,
        required=True,
        help="Run directory containing fusion validation_predictions.csv and submission.txt",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--alpha_step",
        type=float,
        default=0.02,
        help="Grid step for fusion weight alpha in [0, 1]. Smaller values tune more finely.",
    )
    parser.add_argument(
        "--smoothing",
        nargs="+",
        default=("none", "mean3", "median3", "mean5", "median5"),
        choices=("none", "mean3", "median3", "mean5", "median5"),
        help="Candidate temporal post-processing methods selected by OOF MAE.",
    )
    parser.add_argument("--max_depth", type=float, default=12.0)
    return parser.parse_args()


def load_oof(run_dir: Path) -> OofData:
    path = run_dir / "validation_predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing OOF predictions: {path}")
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"name", "target_mm", "prediction_mm", "fold"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain columns: {sorted(required)}")
        for row in reader:
            name = row["name"]
            target = float(row["target_mm"])
            prediction = float(row["prediction_mm"])
            fold = int(row["fold"])
            if not np.isfinite(target) or not np.isfinite(prediction):
                raise ValueError(f"Non-finite OOF value for {name} in {path}")
            if fold < 1:
                raise ValueError(f"Invalid fold number for {name} in {path}")
            rows.append((name, target, prediction, fold))
    if not rows or len({row[0] for row in rows}) != len(rows):
        raise ValueError(f"{path} is empty or contains duplicate image names.")
    rows.sort(key=lambda row: numeric_stem(row[0]))
    return OofData(
        names=[row[0] for row in rows],
        targets=np.asarray([row[1] for row in rows], dtype=float),
        predictions=np.asarray([row[2] for row in rows], dtype=float),
        folds=np.asarray([row[3] for row in rows], dtype=int),
    )


def load_submission(run_dir: Path) -> SubmissionData:
    path = run_dir / "submission.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing test submission: {path}")
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"Invalid submission row {line_number} in {path}")
        name, value = fields
        prediction = float(value)
        if not np.isfinite(prediction):
            raise ValueError(f"Non-finite test prediction for {name} in {path}")
        rows.append((name, prediction))
    if not rows or len({row[0] for row in rows}) != len(rows):
        raise ValueError(f"{path} is empty or contains duplicate image names.")
    rows.sort(key=lambda row: numeric_stem(row[0]))
    return SubmissionData(
        names=[row[0] for row in rows],
        predictions=np.asarray([row[1] for row in rows], dtype=float),
    )


def assert_aligned(first_names: list[str], second_names: list[str], description: str) -> None:
    if first_names != second_names:
        missing = sorted(set(first_names).symmetric_difference(second_names))
        detail = f" First mismatched names: {missing[:5]}" if missing else ""
        raise ValueError(f"{description} image names do not align.{detail}")


def smooth(values: np.ndarray, method: str) -> np.ndarray:
    if method == "none":
        return values.copy()
    statistic = "mean" if method.startswith("mean") else "median"
    window = int(method[len(statistic) :])
    radius = window // 2
    padded = np.pad(values, (radius, radius), mode="edge")
    blocks = np.lib.stride_tricks.sliding_window_view(padded, window)
    return np.mean(blocks, axis=1) if statistic == "mean" else np.median(blocks, axis=1)


def smooth_within_validation_blocks(values: np.ndarray, folds: np.ndarray, method: str) -> np.ndarray:
    """Smooth OOF predictions only among images held out by the same model.

    With temporal blocked CV, each fold is one consecutive filename block. This
    prevents an OOF prediction for image i from being smoothed with a neighbour
    predicted by a model that was trained on image i's label.
    """
    if method == "none":
        return values.copy()
    result = np.empty_like(values)
    for fold in np.unique(folds):
        indices = np.flatnonzero(folds == fold)
        if not len(indices) or indices[-1] - indices[0] + 1 != len(indices):
            raise ValueError(
                "Temporal smoothing requires consecutive validation blocks. "
                "Rerun both models with --split_strategy temporal_purged."
            )
        result[indices] = smooth(values[indices], method)
    return result


def main() -> None:
    args = parse_args()
    if not 0.001 <= args.alpha_step <= 1.0:
        raise ValueError("--alpha_step must be between 0.001 and 1.0.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline_oof = load_oof(args.baseline_dir)
    fusion_oof = load_oof(args.fusion_dir)
    assert_aligned(baseline_oof.names, fusion_oof.names, "OOF")
    if not np.allclose(baseline_oof.targets, fusion_oof.targets, atol=1e-7):
        raise ValueError("The baseline and fusion OOF targets differ.")
    if not np.array_equal(baseline_oof.folds, fusion_oof.folds):
        raise ValueError("The baseline and fusion OOF fold assignments differ.")
    baseline_test = load_submission(args.baseline_dir)
    fusion_test = load_submission(args.fusion_dir)
    assert_aligned(baseline_test.names, fusion_test.names, "Test")

    alphas = np.unique(np.append(np.arange(0.0, 1.0 + args.alpha_step / 2, args.alpha_step), 1.0))
    candidates = []
    for alpha in alphas:
        raw_oof = (1.0 - alpha) * baseline_oof.predictions + alpha * fusion_oof.predictions
        for method in args.smoothing:
            prediction = np.clip(
                smooth_within_validation_blocks(raw_oof, baseline_oof.folds, method), 0.0, args.max_depth
            )
            mae = float(np.mean(np.abs(prediction - baseline_oof.targets)))
            candidates.append({"fusion_weight": float(alpha), "smoothing": method, "oof_mae_mm": mae})
    best = min(candidates, key=lambda item: (item["oof_mae_mm"], item["smoothing"] != "none"))

    alpha = best["fusion_weight"]
    raw_oof = (1.0 - alpha) * baseline_oof.predictions + alpha * fusion_oof.predictions
    blended_oof = np.clip(
        smooth_within_validation_blocks(raw_oof, baseline_oof.folds, best["smoothing"]), 0.0, args.max_depth
    )
    raw_test = (1.0 - alpha) * baseline_test.predictions + alpha * fusion_test.predictions
    blended_test = np.clip(smooth(raw_test, best["smoothing"]), 0.0, args.max_depth)

    oof_path = args.output_dir / "oof_ensemble_predictions.csv"
    with oof_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "name",
                "fold",
                "target_mm",
                "baseline_prediction_mm",
                "fusion_prediction_mm",
                "ensemble_prediction_mm",
                "absolute_error_mm",
            )
        )
        for name, fold, target, base, fusion, prediction in zip(
            baseline_oof.names,
            baseline_oof.folds,
            baseline_oof.targets,
            baseline_oof.predictions,
            fusion_oof.predictions,
            blended_oof,
        ):
            writer.writerow(
                (
                    name,
                    int(fold),
                    f"{target:.6f}",
                    f"{base:.6f}",
                    f"{fusion:.6f}",
                    f"{prediction:.6f}",
                    f"{abs(target - prediction):.6f}",
                )
            )

    output_submission = args.output_dir / "submission.txt"
    output_submission.write_text(
        "".join(f"{name} {prediction:.6f}\n" for name, prediction in zip(baseline_test.names, blended_test)),
        encoding="utf-8",
    )
    baseline_mae = float(np.mean(np.abs(baseline_oof.predictions - baseline_oof.targets)))
    fusion_mae = float(np.mean(np.abs(fusion_oof.predictions - fusion_oof.targets)))
    report = {
        "baseline_oof_mae_mm": baseline_mae,
        "fusion_oof_mae_mm": fusion_mae,
        "selected_recipe": best,
        "oof_smoothing_scope": "within_each_temporal_validation_block",
        "candidate_count": len(candidates),
        "top_candidates": sorted(candidates, key=lambda item: item["oof_mae_mm"])[:10],
        "test_row_count": len(blended_test),
        "test_prediction_range_mm": [float(blended_test.min()), float(blended_test.max())],
    }
    (args.output_dir / "ensemble_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Baseline OOF MAE: {baseline_mae:.4f} mm")
    print(f"Fusion OOF MAE:   {fusion_mae:.4f} mm")
    print(
        f"Selected ensemble: fusion_weight={alpha:.2f}, smoothing={best['smoothing']}, "
        f"OOF MAE={best['oof_mae_mm']:.4f} mm"
    )
    print(f"Submission: {output_submission} ({len(blended_test)} rows)")


if __name__ == "__main__":
    main()
