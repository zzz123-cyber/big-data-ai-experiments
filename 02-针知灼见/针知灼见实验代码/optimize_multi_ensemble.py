#!/usr/bin/env python3
"""OOF-selected ensemble for multiple temporal-CV needle-depth models.

All input run directories must have been trained with the same temporal-purged
fold assignments. A coarse simplex grid chooses non-negative model weights on
OOF predictions. Any temporal smoother is evaluated only inside each held-out
validation block, then applied to the continuous test sequence.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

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
            if not np.isfinite(target) or not np.isfinite(prediction) or fold < 1:
                raise ValueError(f"Invalid OOF row for {name} in {path}")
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
        raise FileNotFoundError(f"Missing submission: {path}")
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"Invalid submission row {line_number} in {path}")
        name, value = fields
        prediction = float(value)
        if not np.isfinite(prediction):
            raise ValueError(f"Non-finite prediction for {name} in {path}")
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
    """Apply a smoother only to predictions made by the same held-out fold."""
    if method == "none":
        return values.copy()
    result = np.empty_like(values)
    for fold in np.unique(folds):
        indices = np.flatnonzero(folds == fold)
        if not len(indices) or indices[-1] - indices[0] + 1 != len(indices):
            raise ValueError(
                "Temporal smoothing requires consecutive validation blocks. "
                "Rerun models with --split_strategy temporal_purged."
            )
        result[indices] = smooth(values[indices], method)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OOF-tuned multi-model depth ensemble")
    parser.add_argument(
        "--run_dirs",
        nargs="+",
        type=Path,
        required=True,
        metavar="RUN_DIR",
        help="At least two training-run directories containing OOF predictions and submissions.",
    )
    parser.add_argument(
        "--test_run_dirs",
        nargs="+",
        type=Path,
        metavar="RUN_DIR",
        help=(
            "Optional full-refit run directories used only for test submissions. Supply one directory "
            "per --run_dirs entry; OOF weights are still selected from --run_dirs."
        ),
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--weight_step",
        type=float,
        default=0.10,
        help="Simplex weight resolution. Keep 0.10 for this 57-image training set.",
    )
    parser.add_argument(
        "--smoothing",
        nargs="+",
        default=("none", "mean3", "median3", "mean5", "median5"),
        choices=("none", "mean3", "median3", "mean5", "median5"),
    )
    parser.add_argument("--max_depth", type=float, default=12.0)
    return parser.parse_args()


def simplex_units(total: int, parts: int) -> Iterator[tuple[int, ...]]:
    """Yield all non-negative integer vectors of length parts that sum to total."""
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for tail in simplex_units(total - first, parts - 1):
            yield (first,) + tail


def model_labels(run_dirs: list[Path]) -> list[str]:
    labels = []
    used = set()
    for index, run_dir in enumerate(run_dirs, start=1):
        base = run_dir.name or f"model_{index}"
        label = base
        suffix = 2
        while label in used:
            label = f"{base}_{suffix}"
            suffix += 1
        labels.append(label)
        used.add(label)
    return labels


def recipe_record(
    weights: np.ndarray,
    labels: list[str],
    smoothing: str,
    mae: float,
) -> dict[str, object]:
    return {
        "weights": {label: float(weight) for label, weight in zip(labels, weights)},
        "nonzero_model_count": int(np.count_nonzero(weights)),
        "smoothing": smoothing,
        "oof_mae_mm": float(mae),
    }


def main() -> None:
    args = parse_args()
    if len(args.run_dirs) < 2:
        raise ValueError("Provide at least two directories with --run_dirs.")
    if len(args.run_dirs) > 6:
        raise ValueError("Use no more than six models; more is too easy to overfit on 57 labels.")
    if not 0.05 <= args.weight_step <= 0.5:
        raise ValueError("--weight_step must be between 0.05 and 0.5.")
    units = round(1.0 / args.weight_step)
    if not np.isclose(units * args.weight_step, 1.0, atol=1e-8):
        raise ValueError("--weight_step must divide 1 exactly, for example 0.10 or 0.05.")
    if args.test_run_dirs is not None and len(args.test_run_dirs) != len(args.run_dirs):
        raise ValueError("--test_run_dirs must contain exactly one directory for each --run_dirs entry.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    labels = model_labels(args.run_dirs)
    oof_data = [load_oof(run_dir) for run_dir in args.run_dirs]
    test_run_dirs = args.test_run_dirs if args.test_run_dirs is not None else args.run_dirs
    test_data = [load_submission(run_dir) for run_dir in test_run_dirs]
    reference_oof = oof_data[0]
    reference_test = test_data[0]
    for index in range(1, len(args.run_dirs)):
        assert_aligned(reference_oof.names, oof_data[index].names, "OOF")
        assert_aligned(reference_test.names, test_data[index].names, "Test")
        if not np.allclose(reference_oof.targets, oof_data[index].targets, atol=1e-7):
            raise ValueError("OOF targets differ between run directories.")
        if not np.array_equal(reference_oof.folds, oof_data[index].folds):
            raise ValueError("OOF fold assignments differ between run directories.")

    oof_matrix = np.vstack([item.predictions for item in oof_data])
    test_matrix = np.vstack([item.predictions for item in test_data])
    individual_mae = {
        label: float(np.mean(np.abs(item.predictions - reference_oof.targets)))
        for label, item in zip(labels, oof_data)
    }

    candidates = []
    for integer_weights in simplex_units(units, len(labels)):
        weights = np.asarray(integer_weights, dtype=float) / units
        raw_oof = weights @ oof_matrix
        for method in args.smoothing:
            prediction = np.clip(
                smooth_within_validation_blocks(raw_oof, reference_oof.folds, method),
                0.0,
                args.max_depth,
            )
            mae = float(np.mean(np.abs(prediction - reference_oof.targets)))
            candidates.append(recipe_record(weights, labels, method, mae))

    best = min(
        candidates,
        key=lambda item: (
            float(item["oof_mae_mm"]),
            int(item["nonzero_model_count"]),
            item["smoothing"] != "none",
        ),
    )
    best_weights = np.asarray([best["weights"][label] for label in labels], dtype=float)
    raw_oof = best_weights @ oof_matrix
    ensemble_oof = np.clip(
        smooth_within_validation_blocks(raw_oof, reference_oof.folds, str(best["smoothing"])),
        0.0,
        args.max_depth,
    )
    raw_test = best_weights @ test_matrix
    ensemble_test = np.clip(smooth(raw_test, str(best["smoothing"])), 0.0, args.max_depth)

    oof_path = args.output_dir / "oof_multi_ensemble_predictions.csv"
    with oof_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ("name", "fold", "target_mm")
            + tuple(f"prediction_{label}_mm" for label in labels)
            + ("ensemble_prediction_mm", "absolute_error_mm")
        )
        for row_index, name in enumerate(reference_oof.names):
            model_predictions = tuple(f"{matrix_value:.6f}" for matrix_value in oof_matrix[:, row_index])
            writer.writerow(
                (
                    name,
                    int(reference_oof.folds[row_index]),
                    f"{reference_oof.targets[row_index]:.6f}",
                )
                + model_predictions
                + (
                    f"{ensemble_oof[row_index]:.6f}",
                    f"{abs(reference_oof.targets[row_index] - ensemble_oof[row_index]):.6f}",
                )
            )

    submission_path = args.output_dir / "submission.txt"
    submission_path.write_text(
        "".join(f"{name} {prediction:.6f}\n" for name, prediction in zip(reference_test.names, ensemble_test)),
        encoding="utf-8",
    )
    report = {
        "individual_oof_mae_mm": individual_mae,
        "selected_recipe": best,
        "oof_smoothing_scope": "within_each_temporal_validation_block",
        "weight_step": args.weight_step,
        "oof_run_dirs": [str(path) for path in args.run_dirs],
        "test_run_dirs": [str(path) for path in test_run_dirs],
        "candidate_count": len(candidates),
        "top_candidates": sorted(candidates, key=lambda item: float(item["oof_mae_mm"]))[:10],
        "test_row_count": len(ensemble_test),
        "test_prediction_range_mm": [float(ensemble_test.min()), float(ensemble_test.max())],
    }
    (args.output_dir / "multi_ensemble_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for label, mae in individual_mae.items():
        print(f"{label} OOF MAE: {mae:.4f} mm")
    print(
        f"Selected multi-ensemble: smoothing={best['smoothing']}, "
        f"OOF MAE={best['oof_mae_mm']:.4f} mm"
    )
    print(f"Weights: {json.dumps(best['weights'], ensure_ascii=False)}")
    print(f"Submission: {submission_path} ({len(ensemble_test)} rows)")


if __name__ == "__main__":
    main()
