#!/usr/bin/env python3
"""A completely non-CNN needle-depth regression baseline.

The model contains no PyTorch, torchvision, pretrained network or learned
convolution.  Every image is represented by:

* HOG (histograms of oriented gradients): local edge direction/strength;
* simple colour and intensity statistics; and
* 12 needle-axis / holder / dark-region geometric features.

Within each CV fold, PCA is fitted only on that fold's training appearance
features.  The PCA components and geometry are then predicted with RBF kernel
ridge regression.  This makes a useful low-capacity, independent candidate for
an ensemble when only 57 labelled frames are available.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


LEGACY_GEOMETRY_COLUMNS = (
    "needle_angle",
    "needle_offset",
    "needle_strength",
    "needle_visible_length",
    "needle_t_start",
    "needle_t_end",
    "holder_x",
    "holder_y",
    "holder_edge_area",
    "dark_x",
    "dark_y",
    "dark_area",
)


@dataclass(frozen=True)
class Sample:
    name: str
    path: Path
    target: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HOG + geometry + kernel ridge depth regressor (no CNN)")
    parser.add_argument("--train_dir", type=Path, required=True)
    parser.add_argument("--test_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("runs/hog_geometry_krr"))
    parser.add_argument("--mode", choices=("cv", "full"), default="cv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--split_strategy",
        choices=("temporal_purged", "temporal_forward", "depth_stratified"),
        default="temporal_purged",
    )
    parser.add_argument("--temporal_gap", type=int, default=1)
    parser.add_argument("--forward_min_train", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument(
        "--crop",
        nargs=4,
        type=int,
        default=(960, 350, 1240, 680),
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Needle-region crop in original 1920x1080 coordinates.",
    )
    parser.add_argument("--hog_size", type=int, default=96, help="Square resize before HOG; must divide by --cell_size.")
    parser.add_argument("--cell_size", type=int, default=8)
    parser.add_argument("--orientations", type=int, default=9)
    parser.add_argument("--pca_dim", type=int, default=18)
    parser.add_argument("--geometry_weight", type=float, default=1.0)
    parser.add_argument("--kernel_lambda", type=float, default=0.40)
    parser.add_argument("--kernel_sigma_scale", type=float, default=1.0)
    return parser.parse_args()


def numeric_stem(name: str) -> int:
    try:
        return int(Path(name).stem)
    except ValueError as error:
        raise ValueError(f"Expected integer image filename, got {name!r}") from error


def read_training_samples(train_dir: Path) -> list[Sample]:
    labels = train_dir / "train.txt"
    image_dir = train_dir / "images"
    if not labels.is_file() or not image_dir.is_dir():
        raise FileNotFoundError("Expected train.txt and images/ under --train_dir.")
    samples: list[Sample] = []
    for line_number, line in enumerate(labels.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"Invalid label line {line_number}: {line!r}")
        name, target = fields
        path = image_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing labelled image: {path}")
        samples.append(Sample(name=name, path=path, target=float(target)))
    if len(samples) < 10:
        raise ValueError("At least ten labelled images are required.")
    return sorted(samples, key=lambda sample: numeric_stem(sample.name))


def read_test_paths(test_dir: Path) -> list[Path]:
    image_dir = test_dir / "images"
    if not image_dir.is_dir():
        raise FileNotFoundError("Expected images/ under --test_dir.")
    paths = sorted(image_dir.glob("*.jpg"), key=lambda path: numeric_stem(path.name))
    if not paths:
        raise FileNotFoundError(f"No JPG files found in {image_dir}")
    return paths


def stratified_folds(targets: np.ndarray, folds: int, seed: int) -> list[np.ndarray]:
    if folds < 2 or folds > len(targets):
        raise ValueError("--folds must be between two and the number of labelled images.")
    generator = np.random.default_rng(seed)
    ordered = np.argsort(targets)
    result = [[] for _ in range(folds)]
    for start in range(0, len(ordered), folds):
        block = ordered[start : start + folds].copy()
        generator.shuffle(block)
        for fold, index in enumerate(block):
            result[fold].append(int(index))
    return [np.asarray(indices, dtype=np.int64) for indices in result]


def temporal_block_folds(count: int, folds: int) -> list[np.ndarray]:
    if folds < 2 or folds > count:
        raise ValueError("--folds must be between two and the number of labelled images.")
    return [block.astype(np.int64) for block in np.array_split(np.arange(count), folds) if len(block)]


def temporal_forward_folds(count: int, folds: int, minimum_train_size: int) -> list[np.ndarray]:
    if folds < 1 or minimum_train_size < 5 or minimum_train_size >= count:
        raise ValueError("Invalid --folds or --forward_min_train.")
    block_size = (count - minimum_train_size) // folds
    if block_size < 1:
        raise ValueError("Not enough frames for the requested forward folds.")
    first = count - block_size * folds
    return [np.arange(first + fold * block_size, first + (fold + 1) * block_size) for fold in range(folds)]


def make_folds(count: int, targets: np.ndarray, args: argparse.Namespace):
    indices = np.arange(count, dtype=np.int64)
    if args.split_strategy == "temporal_purged":
        result = []
        for validation in temporal_block_folds(count, args.folds):
            start, end = int(validation.min()), int(validation.max())
            excluded = np.arange(max(0, start - args.temporal_gap), min(count - 1, end + args.temporal_gap) + 1)
            result.append((np.setdiff1d(indices, excluded), validation, np.setdiff1d(excluded, validation)))
        return result
    if args.split_strategy == "temporal_forward":
        result = []
        for validation in temporal_forward_folds(count, args.folds, args.forward_min_train):
            start = int(validation.min())
            train_end = max(0, start - args.temporal_gap)
            result.append((np.arange(train_end), validation, np.arange(train_end, start)))
        return result
    return [
        (np.setdiff1d(indices, validation), validation, np.empty(0, dtype=np.int64))
        for validation in stratified_folds(targets, args.folds, args.seed)
    ]


def weighted_centroid(mask: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    height, width = mask.shape
    count = int(mask.sum())
    if not count:
        return 0.5, 0.5, 0.0
    yy, xx = np.nonzero(mask)
    local_weights = weights[mask]
    total = float(local_weights.sum())
    if total <= 1e-10:
        local_weights = np.ones_like(local_weights)
        total = float(len(local_weights))
    return (
        float(np.dot(xx, local_weights) / total / max(width - 1, 1)),
        float(np.dot(yy, local_weights) / total / max(height - 1, 1)),
        float(count / mask.size),
    )


def extract_legacy_geometry(rgb: np.ndarray) -> np.ndarray:
    """Estimate a constrained needle axis and stable non-neural visual quantities."""
    height, width, _ = rgb.shape
    gray = rgb @ np.array([0.299, 0.587, 0.114])
    yy, xx = np.indices((height, width))
    grad_x = np.zeros_like(gray)
    grad_y = np.zeros_like(gray)
    grad_x[:, 1:-1] = np.abs(gray[:, 2:] - gray[:, :-2])
    grad_y[1:-1, :] = np.abs(gray[2:, :] - gray[:-2, :])
    edge = np.maximum(grad_x, grad_y)
    search = (xx < int(width * 0.82)) & (yy > int(height * 0.14)) & (yy < int(height * 0.88))
    threshold = float(np.percentile(edge[search], 84)) if search.any() else 1.0
    candidates = search & (edge >= max(threshold, 0.025))
    candidate_y, candidate_x = np.nonzero(candidates)
    candidate_weights = edge[candidates]
    if len(candidate_weights) > 7000:
        keep = np.argpartition(candidate_weights, -7000)[-7000:]
        candidate_x, candidate_y, candidate_weights = candidate_x[keep], candidate_y[keep], candidate_weights[keep]

    best_score, best_angle, best_rho = 0.0, 135.0, 0.0
    if len(candidate_weights):
        for degree in range(112, 163, 2):
            angle = np.deg2rad(degree)
            normal_x, normal_y = -np.sin(angle), np.cos(angle)
            rho = np.rint(candidate_x * normal_x + candidate_y * normal_y).astype(int)
            offset = 600
            histogram = np.bincount(rho + offset, weights=candidate_weights, minlength=1200)
            index = int(np.argmax(histogram))
            score = float(histogram[index])
            if score > best_score:
                best_score, best_angle, best_rho = score, float(degree), float(index - offset)

    angle = np.deg2rad(best_angle)
    normal_x, normal_y = -np.sin(angle), np.cos(angle)
    distance = np.abs(xx * normal_x + yy * normal_y - best_rho)
    line = search & (distance < 1.5) & (edge >= max(threshold, 0.025))
    line_y, line_x = np.nonzero(line)
    if len(line_x):
        direction_x, direction_y = np.cos(angle), np.sin(angle)
        position = line_x * direction_x + line_y * direction_y
        start, end = float(position.min()), float(position.max())
    else:
        start = end = 0.0

    holder_region = (
        (xx > int(width * 0.45)) & (xx < int(width * 0.82)) & (yy > int(height * 0.25)) & (yy < int(height * 0.68))
    )
    holder_threshold = float(np.percentile(edge[holder_region], 84)) if holder_region.any() else 1.0
    holder = holder_region & (edge >= max(holder_threshold, 0.025))
    dark_threshold = float(np.percentile(gray[search], 12)) if search.any() else 0.0
    dark = search & (gray < dark_threshold)
    holder_x, holder_y, holder_area = weighted_centroid(holder, edge + 1e-4)
    dark_x, dark_y, dark_area = weighted_centroid(dark, edge + 1e-4)
    diagonal = max(float(np.hypot(width, height)), 1e-6)
    return np.asarray(
        (
            best_angle / 180.0,
            best_rho / diagonal,
            best_score / max(float(candidate_weights.sum()), 1e-6),
            (end - start) / diagonal,
            start / diagonal,
            end / diagonal,
            holder_x,
            holder_y,
            holder_area,
            dark_x,
            dark_y,
            dark_area,
        ),
        dtype=np.float64,
    )


def extract_hog(rgb: np.ndarray, size: int, cell_size: int, orientations: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a normalized HOG vector plus compact colour/intensity statistics."""
    if size <= 0 or cell_size <= 0 or size % cell_size:
        raise ValueError("--hog_size must be positive and divisible by --cell_size.")
    if orientations < 2:
        raise ValueError("--orientations must be at least two.")
    try:
        resampling = Image.Resampling.BILINEAR
    except AttributeError:  # Pillow < 9.1
        resampling = Image.BILINEAR
    image_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    small = np.asarray(Image.fromarray(image_u8).resize((size, size), resampling), dtype=np.float64) / 255.0
    gray = small @ np.array([0.299, 0.587, 0.114])
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    magnitude = np.hypot(gx, gy)
    angle = np.mod(np.arctan2(gy, gx), np.pi)
    bins = np.minimum((angle * orientations / np.pi).astype(int), orientations - 1)
    cells = size // cell_size
    histograms = np.zeros((cells, cells, orientations), dtype=np.float64)
    for cell_y in range(cells):
        for cell_x in range(cells):
            row = slice(cell_y * cell_size, (cell_y + 1) * cell_size)
            column = slice(cell_x * cell_size, (cell_x + 1) * cell_size)
            histograms[cell_y, cell_x] = np.bincount(
                bins[row, column].ravel(), weights=magnitude[row, column].ravel(), minlength=orientations
            )
    histograms /= np.sqrt(np.sum(histograms * histograms, axis=2, keepdims=True) + 1e-6)
    colour = np.concatenate(
        (
            small.mean(axis=(0, 1)),
            small.std(axis=(0, 1)),
            np.quantile(small, (0.15, 0.50, 0.85), axis=(0, 1)).ravel(),
            np.asarray((gray.mean(), gray.std(), magnitude.mean(), magnitude.std()), dtype=np.float64),
        )
    )
    return histograms.ravel(), colour


def extract_features(path: Path, crop: tuple[int, int, int, int], args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB").crop(crop), dtype=np.float64) / 255.0
    hog, colour = extract_hog(rgb, args.hog_size, args.cell_size, args.orientations)
    return np.concatenate((hog, colour)), extract_legacy_geometry(rgb)


def standardize_fit(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[std < 1e-8] = 1.0
    return (values - mean) / std, mean, std


def build_features(
    train_appearance: np.ndarray,
    other_appearance: np.ndarray,
    train_geometry: np.ndarray,
    other_geometry: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    if args.pca_dim < 1:
        raise ValueError("--pca_dim must be at least one.")
    appearance_center = train_appearance.mean(axis=0)
    centered = train_appearance - appearance_center
    _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
    components = min(args.pca_dim, len(train_appearance) - 1, right_vectors.shape[0])
    if components < 1:
        raise ValueError("PCA needs at least two training images.")
    basis = right_vectors[:components]
    train_pca = centered @ basis.T
    other_pca = (other_appearance - appearance_center) @ basis.T
    train_pca, pca_mean, pca_std = standardize_fit(train_pca)
    other_pca = (other_pca - pca_mean) / pca_std
    train_geo, geo_mean, geo_std = standardize_fit(train_geometry)
    other_geo = (other_geometry - geo_mean) / geo_std
    explained = float(np.sum(singular_values[:components] ** 2) / max(np.sum(singular_values ** 2), 1e-12))
    return (
        np.concatenate((train_pca, train_geo * args.geometry_weight), axis=1),
        np.concatenate((other_pca, other_geo * args.geometry_weight), axis=1),
        {"pca_components": int(components), "pca_explained_variance_ratio": explained, "geometry_dim": int(train_geo.shape[1])},
    )


def squared_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_norm = np.sum(left * left, axis=1, keepdims=True)
    right_norm = np.sum(right * right, axis=1, keepdims=True).T
    return np.maximum(left_norm + right_norm - 2.0 * left @ right.T, 0.0)


def kernel_ridge_predict(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    predict_features: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, float]]:
    if args.kernel_lambda <= 0.0 or args.kernel_sigma_scale <= 0.0:
        raise ValueError("--kernel_lambda and --kernel_sigma_scale must both be positive.")
    target_mean = float(train_targets.mean())
    target_std = float(train_targets.std())
    if target_std < 1e-8:
        raise ValueError("Training targets have zero variance.")
    pairwise = squared_distances(train_features, train_features)
    upper = pairwise[np.triu_indices(len(train_features), k=1)]
    upper = upper[upper > 1e-12]
    sigma = (float(np.sqrt(np.median(upper))) if len(upper) else 1.0) * args.kernel_sigma_scale
    sigma = max(sigma, 1e-6)
    kernel = np.exp(-pairwise / (2.0 * sigma * sigma))
    system = kernel + args.kernel_lambda * np.eye(len(train_features))
    normalized = (train_targets - target_mean) / target_std
    try:
        coefficients = np.linalg.solve(system, normalized)
    except np.linalg.LinAlgError:
        coefficients = np.linalg.lstsq(system, normalized, rcond=None)[0]
    prediction_kernel = np.exp(-squared_distances(predict_features, train_features) / (2.0 * sigma * sigma))
    return prediction_kernel @ coefficients * target_std + target_mean, {
        "kernel_sigma": float(sigma),
        "target_mean": target_mean,
        "target_std": target_std,
    }


def write_submission(path: Path, names: Iterable[str], predictions: np.ndarray) -> None:
    names = list(names)
    if len(names) != len(predictions) or not np.isfinite(predictions).all():
        raise ValueError("Submission contains mismatched or non-finite values.")
    path.write_text(
        "".join(f"{name} {max(0.0, float(value)):.6f}\n" for name, value in zip(names, predictions)),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.temporal_gap < 0 or args.geometry_weight < 0:
        raise ValueError("--temporal_gap and --geometry_weight must be non-negative.")
    np.random.seed(args.seed)
    samples = read_training_samples(args.train_dir)
    test_paths = read_test_paths(args.test_dir)
    paths = [sample.path for sample in samples] + test_paths
    names = [path.name for path in paths]
    targets = np.asarray([sample.target for sample in samples], dtype=np.float64)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps({key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, indent=2),
        encoding="utf-8",
    )
    print(f"Model: HOG + legacy geometry + PCA + RBF kernel ridge (no CNN)")
    print(f"Extracting handcrafted features for {len(paths)} images...")
    feature_pairs = [extract_features(path, tuple(args.crop), args) for path in paths]
    appearance = np.vstack([pair[0] for pair in feature_pairs])
    geometry = np.vstack([pair[1] for pair in feature_pairs])
    np.save(args.output_dir / "hog_colour_features.npy", appearance.astype(np.float32))
    with (args.output_dir / "geometry_features.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("name",) + LEGACY_GEOMETRY_COLUMNS)
        for name, row in zip(names, geometry):
            writer.writerow((name,) + tuple(float(value) for value in row))

    train_appearance, test_appearance = appearance[: len(samples)], appearance[len(samples) :]
    train_geometry, test_geometry = geometry[: len(samples)], geometry[len(samples) :]
    test_names = [path.name for path in test_paths]
    if args.mode == "full":
        train_features, test_features, info = build_features(
            train_appearance, test_appearance, train_geometry, test_geometry, args
        )
        predictions, kernel_info = kernel_ridge_predict(train_features, targets, test_features, args)
        model_dir = args.output_dir / "full_model"
        model_dir.mkdir(exist_ok=True)
        (model_dir / "summary.json").write_text(
            json.dumps({**info, **kernel_info, "training_count": len(samples)}, indent=2), encoding="utf-8"
        )
        write_submission(args.output_dir / "submission.txt", test_names, predictions)
        (args.output_dir / "metrics.json").write_text(
            json.dumps({"mode": "full", "model": "hog_geometry_rbf_krr", **info, **kernel_info}, indent=2),
            encoding="utf-8",
        )
        print(f"Submission: {args.output_dir / 'submission.txt'}")
        return

    folds = make_folds(len(samples), targets, args)
    oof = np.full(len(samples), np.nan, dtype=np.float64)
    oof_folds = np.full(len(samples), -1, dtype=np.int64)
    test_prediction = np.zeros(len(test_paths), dtype=np.float64)
    summaries = []
    for fold_number, (train_indices, validation_indices, purged_indices) in enumerate(folds, start=1):
        if len(train_indices) < 5:
            raise ValueError("This split leaves fewer than five training images.")
        validation_names = [samples[index].name for index in validation_indices]
        print(
            f"Fold {fold_number}/{len(folds)}: validation {validation_names[0]}–{validation_names[-1]}; "
            f"train={len(train_indices)}, purged={len(purged_indices)}"
        )
        other_appearance = np.vstack((train_appearance[validation_indices], test_appearance))
        other_geometry = np.vstack((train_geometry[validation_indices], test_geometry))
        fitted_train, fitted_other, feature_info = build_features(
            train_appearance[train_indices], other_appearance, train_geometry[train_indices], other_geometry, args
        )
        other_prediction, kernel_info = kernel_ridge_predict(
            fitted_train, targets[train_indices], fitted_other, args
        )
        validation_prediction = other_prediction[: len(validation_indices)]
        oof[validation_indices] = validation_prediction
        oof_folds[validation_indices] = fold_number
        test_prediction += other_prediction[len(validation_indices) :] / len(folds)
        validation_mae = float(np.mean(np.abs(validation_prediction - targets[validation_indices])))
        print(f"fold_{fold_number}: val_mae={validation_mae:.4f} mm; sigma={kernel_info['kernel_sigma']:.4f}")
        summary = {
            "fold": fold_number,
            "validation_name_range": [validation_names[0], validation_names[-1]],
            "training_count": int(len(train_indices)),
            "purged_count": int(len(purged_indices)),
            "validation_mae_mm": validation_mae,
            **feature_info,
            **kernel_info,
        }
        fold_dir = args.output_dir / f"fold_{fold_number}"
        fold_dir.mkdir(exist_ok=True)
        (fold_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summaries.append(summary)

    observed = ~np.isnan(oof)
    if not observed.any() or (args.split_strategy != "temporal_forward" and not observed.all()):
        raise RuntimeError("The requested CV split did not yield the expected OOF predictions.")
    oof_mae = float(np.mean(np.abs(oof[observed] - targets[observed])))
    with (args.output_dir / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("name", "target_mm", "prediction_mm", "absolute_error_mm", "fold"))
        for index in np.flatnonzero(observed):
            writer.writerow(
                (
                    samples[index].name,
                    f"{targets[index]:.8f}",
                    f"{oof[index]:.8f}",
                    f"{abs(targets[index] - oof[index]):.8f}",
                    int(oof_folds[index]),
                )
            )
    write_submission(args.output_dir / "submission.txt", test_names, test_prediction)
    metrics = {
        "model": "hog_geometry_pca_rbf_kernel_ridge_no_cnn",
        "mode": "cv",
        "oof_mae_mm": oof_mae,
        "oof_count": int(observed.sum()),
        "test_row_count": len(test_paths),
        "test_prediction_range_mm": [float(test_prediction.min()), float(test_prediction.max())],
        "folds": summaries,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Validation MAE: {oof_mae:.4f} mm")
    print(f"Submission: {args.output_dir / 'submission.txt'}")


if __name__ == "__main__":
    main()
