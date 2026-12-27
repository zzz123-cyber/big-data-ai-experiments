#!/usr/bin/env python3
"""Low-variance needle-depth regressor for the small-data setting.

This is intentionally a different model from ``train_depth_regressor.py``:

1. A frozen ImageNet ResNet-18 converts each needle-region crop to a 512-D
   visual descriptor.  No CNN weights are updated on the 57 labelled images.
2. PCA fitted *within each training fold* reduces the descriptor dimension.
3. The PCA descriptor is concatenated with the handcrafted needle geometry.
4. Kernel ridge regression (KRR) predicts insertion depth from the combined
   feature vector.

The fold-only PCA/scaling is important: the validation image never affects a
feature transform used to predict itself.  The output layout matches the
existing multi-model ensemble script:
  <output_dir>/validation_predictions.csv
  <output_dir>/submission.txt
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms
except ImportError as error:
    raise SystemExit(
        "PyTorch and torchvision are required. Install them with:\n"
        "  pip install torch torchvision\n"
        f"Original error: {error}"
    )

# Reuse the proven data reader and the exact legacy geometry extractor.  Keeping
# it in one place prevents the two model families from silently using different
# crops or different interpretations of the 12 handcrafted features.
from train_depth_regressor import (
    GEOMETRY_COLUMNS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LEGACY_GEOMETRY_COLUMNS,
    PHYSICAL_LITE_COLUMNS,
    choose_device,
    make_geometry_cache,
    read_test_paths,
    read_training_samples,
    set_seed,
    stratified_folds,
    temporal_block_folds,
    temporal_forward_folds,
)


class ImagePathDataset(Dataset):
    """Evaluation-only image dataset used for frozen feature extraction."""

    def __init__(self, paths: list[Path], crop: tuple[int, int, int, int], transform):
        self.paths = paths
        self.crop = crop
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        with Image.open(path) as image:
            crop = image.convert("RGB").crop(self.crop)
        return self.transform(crop), path.name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Frozen ResNet-18 + PCA + kernel ridge needle-depth regressor")
    parser.add_argument("--train_dir", type=Path, required=True)
    parser.add_argument("--test_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("runs/kernel_ridge"))
    parser.add_argument("--mode", choices=("cv", "full"), default="cv")
    parser.add_argument("--folds", type=int, default=5, help="Used only in cv mode")
    parser.add_argument(
        "--split_strategy",
        choices=("temporal_purged", "temporal_forward", "depth_stratified"),
        default="temporal_purged",
    )
    parser.add_argument("--temporal_gap", type=int, default=1)
    parser.add_argument("--forward_min_train", type=int, default=24)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, or cpu")
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument(
        "--crop",
        nargs=4,
        type=int,
        default=(960, 350, 1240, 680),
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
    )
    parser.add_argument(
        "--geometry_mode",
        choices=("legacy", "physical_lite", "physical"),
        default="legacy",
        help="legacy is recommended here because it was strongest in the CNN experiments.",
    )
    parser.add_argument("--cnn_only", action="store_true", help="Ablation: omit handcrafted geometry.")
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument(
        "--pca_dim",
        type=int,
        default=20,
        help="Maximum number of fold-fitted image principal components.",
    )
    parser.add_argument(
        "--geometry_weight",
        type=float,
        default=0.80,
        help="Relative weight for standardized geometry before the RBF kernel.",
    )
    parser.add_argument(
        "--kernel_lambda",
        type=float,
        default=0.35,
        help="KRR regularization in standardized-target space; higher is smoother.",
    )
    parser.add_argument(
        "--kernel_sigma_scale",
        type=float,
        default=1.0,
        help="Multiplier on the training-set median pairwise feature distance.",
    )
    return parser.parse_args()


def make_eval_transform():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_frozen_backbone(pretrained: bool, device: torch.device) -> nn.Module:
    try:
        if hasattr(models, "ResNet18_Weights"):
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.resnet18(weights=weights)
        else:
            backbone = models.resnet18(pretrained=pretrained)
    except Exception as error:
        if pretrained:
            raise RuntimeError(
                "Unable to load ImageNet ResNet-18 weights. Ensure they are cached/downloadable, "
                "or explicitly rerun with --no_pretrained."
            ) from error
        raise
    backbone.fc = nn.Identity()
    backbone.to(device).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    return backbone


@torch.inference_mode()
def extract_embeddings(
    paths: list[Path],
    crop: tuple[int, int, int, int],
    backbone: nn.Module,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> tuple[list[str], np.ndarray]:
    loader = DataLoader(
        ImagePathDataset(paths, crop, make_eval_transform()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    all_names: list[str] = []
    batches: list[np.ndarray] = []
    for images, names in loader:
        batches.append(backbone(images.to(device)).cpu().numpy().astype(np.float64))
        all_names.extend(names)
    return all_names, np.vstack(batches)


def standardize_fit(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[std < 1e-8] = 1.0
    return (values - mean) / std, mean, std


def pca_fit_transform(
    train_image_features: np.ndarray,
    other_image_features: np.ndarray,
    pca_dim: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Fit PCA only on a fold's training descriptors, then standardize PCs."""
    if pca_dim < 1:
        raise ValueError("--pca_dim must be at least one.")
    center = train_image_features.mean(axis=0)
    train_centered = train_image_features - center
    _, singular_values, right_vectors = np.linalg.svd(train_centered, full_matrices=False)
    components = min(pca_dim, len(train_image_features) - 1, right_vectors.shape[0])
    if components < 1:
        raise ValueError("PCA needs at least two training images.")
    basis = right_vectors[:components]
    train_projected = train_centered @ basis.T
    other_projected = (other_image_features - center) @ basis.T
    train_scaled, feature_mean, feature_std = standardize_fit(train_projected)
    other_scaled = (other_projected - feature_mean) / feature_std
    retained = float(np.sum(singular_values[:components] ** 2) / max(np.sum(singular_values ** 2), 1e-12))
    return train_scaled, other_scaled, {
        "pca_components": components,
        "pca_explained_variance_ratio": retained,
    }


def build_kernel_features(
    train_image_features: np.ndarray,
    other_image_features: np.ndarray,
    train_geometry: np.ndarray,
    other_geometry: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    train_image, other_image, pca_info = pca_fit_transform(train_image_features, other_image_features, args.pca_dim)
    if args.cnn_only:
        return train_image, other_image, pca_info
    train_geo, geo_mean, geo_std = standardize_fit(train_geometry)
    other_geo = (other_geometry - geo_mean) / geo_std
    train_combined = np.concatenate((train_image, train_geo * args.geometry_weight), axis=1)
    other_combined = np.concatenate((other_image, other_geo * args.geometry_weight), axis=1)
    pca_info["geometry_dim"] = int(train_geo.shape[1])
    return train_combined, other_combined, pca_info


def squared_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_norm = np.sum(left * left, axis=1, keepdims=True)
    right_norm = np.sum(right * right, axis=1, keepdims=True).T
    return np.maximum(left_norm + right_norm - 2.0 * left @ right.T, 0.0)


def choose_sigma(train_features: np.ndarray, scale: float) -> float:
    distances = squared_distances(train_features, train_features)
    upper = distances[np.triu_indices(len(train_features), k=1)]
    nonzero = upper[upper > 1e-12]
    base_sigma = float(np.sqrt(np.median(nonzero))) if len(nonzero) else 1.0
    return max(base_sigma * scale, 1e-6)


def kernel_ridge_predict(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    predict_features: np.ndarray,
    kernel_lambda: float,
    sigma_scale: float,
) -> tuple[np.ndarray, dict[str, float]]:
    if kernel_lambda <= 0.0:
        raise ValueError("--kernel_lambda must be greater than zero.")
    if sigma_scale <= 0.0:
        raise ValueError("--kernel_sigma_scale must be greater than zero.")
    target_mean = float(train_targets.mean())
    target_std = float(train_targets.std())
    if target_std < 1e-8:
        raise ValueError("Training labels have zero variance.")
    normalized_targets = (train_targets - target_mean) / target_std
    sigma = choose_sigma(train_features, sigma_scale)
    train_kernel = np.exp(-squared_distances(train_features, train_features) / (2.0 * sigma * sigma))
    system = train_kernel + kernel_lambda * np.eye(len(train_features), dtype=np.float64)
    try:
        coefficients = np.linalg.solve(system, normalized_targets)
    except np.linalg.LinAlgError:
        coefficients = np.linalg.lstsq(system, normalized_targets, rcond=None)[0]
    prediction_kernel = np.exp(-squared_distances(predict_features, train_features) / (2.0 * sigma * sigma))
    prediction = prediction_kernel @ coefficients * target_std + target_mean
    return prediction, {"kernel_sigma": sigma, "target_mean": target_mean, "target_std": target_std}


def make_folds(sample_count: int, targets: np.ndarray, args: argparse.Namespace):
    all_indices = np.arange(sample_count, dtype=np.int64)
    if args.split_strategy == "temporal_purged":
        folds = []
        for validation in temporal_block_folds(sample_count, args.folds):
            start, end = int(validation.min()), int(validation.max())
            excluded = np.arange(max(0, start - args.temporal_gap), min(sample_count - 1, end + args.temporal_gap) + 1)
            train = np.setdiff1d(all_indices, excluded)
            purged = np.setdiff1d(excluded, validation)
            folds.append((train, validation, purged))
        return folds
    if args.split_strategy == "temporal_forward":
        folds = []
        for validation in temporal_forward_folds(sample_count, args.folds, args.forward_min_train):
            start = int(validation.min())
            train_end = max(0, start - args.temporal_gap)
            folds.append((np.arange(train_end), validation, np.arange(train_end, start)))
        return folds
    return [
        (np.setdiff1d(all_indices, validation), validation, np.empty(0, dtype=np.int64))
        for validation in stratified_folds(targets, args.folds, args.seed)
    ]


def write_submission(path: Path, names: Iterable[str], predictions: np.ndarray) -> None:
    names = list(names)
    predictions = np.asarray(predictions, dtype=float)
    if len(names) != len(predictions) or not np.isfinite(predictions).all():
        raise ValueError("Submission has mismatched or non-finite predictions.")
    path.write_text(
        "".join(f"{name} {max(0.0, value):.6f}\n" for name, value in zip(names, predictions)),
        encoding="utf-8",
    )


def write_geometry_csv(path: Path, names: list[str], cache: dict[str, np.ndarray], columns: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("name",) + columns)
        for name in names:
            writer.writerow((name,) + tuple(float(value) for value in cache[name]))


def main() -> None:
    args = parse_args()
    if args.temporal_gap < 0:
        raise ValueError("--temporal_gap must be zero or greater.")
    if args.geometry_weight < 0.0:
        raise ValueError("--geometry_weight must be zero or greater.")
    set_seed(args.seed)
    device = choose_device(args.device)
    samples = read_training_samples(args.train_dir)
    test_paths = read_test_paths(args.test_dir)
    train_paths = [sample.path for sample in samples]
    all_paths = train_paths + test_paths
    targets = np.asarray([sample.target for sample in samples], dtype=np.float64)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps({key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, indent=2),
        encoding="utf-8",
    )
    print(f"Device: {device}; labelled images: {len(samples)}; test images: {len(test_paths)}")
    print("Model: frozen ImageNet ResNet-18 embeddings + fold-fitted PCA + RBF kernel ridge")

    backbone = build_frozen_backbone(pretrained=not args.no_pretrained, device=device)
    names, embeddings = extract_embeddings(
        all_paths, tuple(args.crop), backbone, device, args.batch_size, args.num_workers
    )
    expected_names = [path.name for path in all_paths]
    if names != expected_names:
        raise RuntimeError("Image order changed while extracting frozen embeddings.")
    image_train = embeddings[: len(samples)]
    image_test = embeddings[len(samples) :]
    np.save(args.output_dir / "frozen_resnet18_embeddings.npy", embeddings.astype(np.float32))

    if args.cnn_only:
        geometry_cache = {path.name: np.zeros(1, dtype=np.float64) for path in all_paths}
        geometry_columns = ("cnn_only_placeholder",)
    else:
        print(f"Extracting {args.geometry_mode} geometry features...")
        geometry_cache = make_geometry_cache(all_paths, tuple(args.crop), geometry_mode=args.geometry_mode)
        geometry_columns = {
            "legacy": LEGACY_GEOMETRY_COLUMNS,
            "physical_lite": PHYSICAL_LITE_COLUMNS,
            "physical": GEOMETRY_COLUMNS,
        }[args.geometry_mode]
    write_geometry_csv(args.output_dir / "geometry_features.csv", expected_names, geometry_cache, geometry_columns)
    geometry_train = np.vstack([geometry_cache[sample.name] for sample in samples]).astype(np.float64)
    geometry_test = np.vstack([geometry_cache[path.name] for path in test_paths]).astype(np.float64)

    test_names = [path.name for path in test_paths]
    if args.mode == "full":
        train_features, test_features, feature_info = build_kernel_features(
            image_train, image_test, geometry_train, geometry_test, args
        )
        prediction, model_info = kernel_ridge_predict(
            train_features, targets, test_features, args.kernel_lambda, args.kernel_sigma_scale
        )
        details = {**feature_info, **model_info, "training_count": len(samples)}
        model_dir = args.output_dir / "full_model"
        model_dir.mkdir(exist_ok=True)
        (model_dir / "summary.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
        write_submission(args.output_dir / "submission.txt", test_names, prediction)
        (args.output_dir / "metrics.json").write_text(
            json.dumps({"mode": "full", "model": "frozen_resnet18_pca_krr", **details}, indent=2),
            encoding="utf-8",
        )
        print(f"Submission: {args.output_dir / 'submission.txt'}")
        return

    folds = make_folds(len(samples), targets, args)
    oof_prediction = np.full(len(samples), np.nan, dtype=np.float64)
    oof_fold = np.full(len(samples), -1, dtype=np.int64)
    average_test_prediction = np.zeros(len(test_paths), dtype=np.float64)
    fold_summaries = []

    for fold_number, (train_indices, validation_indices, purged_indices) in enumerate(folds, start=1):
        if len(train_indices) < 5:
            raise ValueError("This split leaves fewer than five training images.")
        validation_names = [samples[index].name for index in validation_indices]
        print(
            f"Fold {fold_number}/{len(folds)}: validation {validation_names[0]}–{validation_names[-1]}; "
            f"train={len(train_indices)}, purged={len(purged_indices)}"
        )
        other_image = np.vstack((image_train[validation_indices], image_test))
        other_geometry = np.vstack((geometry_train[validation_indices], geometry_test))
        train_features, other_features, feature_info = build_kernel_features(
            image_train[train_indices], other_image, geometry_train[train_indices], other_geometry, args
        )
        other_prediction, kernel_info = kernel_ridge_predict(
            train_features,
            targets[train_indices],
            other_features,
            args.kernel_lambda,
            args.kernel_sigma_scale,
        )
        validation_prediction = other_prediction[: len(validation_indices)]
        test_prediction = other_prediction[len(validation_indices) :]
        oof_prediction[validation_indices] = validation_prediction
        oof_fold[validation_indices] = fold_number
        average_test_prediction += test_prediction / len(folds)
        validation_mae = float(np.mean(np.abs(validation_prediction - targets[validation_indices])))
        print(f"fold_{fold_number}: val_mae={validation_mae:.4f} mm; sigma={kernel_info['kernel_sigma']:.4f}")
        fold_summary = {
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
        (fold_dir / "summary.json").write_text(json.dumps(fold_summary, indent=2), encoding="utf-8")
        fold_summaries.append(fold_summary)

    observed = ~np.isnan(oof_prediction)
    if not observed.any():
        raise RuntimeError("No validation images received a prediction.")
    if args.split_strategy != "temporal_forward" and not observed.all():
        raise RuntimeError("A non-forward CV split must provide OOF predictions for every labelled image.")
    oof_mae = float(np.mean(np.abs(oof_prediction[observed] - targets[observed])))
    with (args.output_dir / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        # These names deliberately match optimize_multi_ensemble.py.
        writer.writerow(("name", "target_mm", "prediction_mm", "absolute_error_mm", "fold"))
        for index in np.flatnonzero(observed):
            writer.writerow(
                (
                    samples[index].name,
                    f"{targets[index]:.8f}",
                    f"{oof_prediction[index]:.8f}",
                    f"{abs(targets[index] - oof_prediction[index]):.8f}",
                    int(oof_fold[index]),
                )
            )
    with (args.output_dir / "test_fold_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("name", "prediction"))
        for name, value in zip(test_names, average_test_prediction):
            writer.writerow((name, f"{value:.8f}"))
    metrics = {
        "model": "frozen_resnet18_pca_rbf_kernel_ridge",
        "mode": "cv",
        "geometry_columns": geometry_columns,
        "oof_mae_mm": oof_mae,
        "oof_count": int(observed.sum()),
        "test_row_count": len(test_paths),
        "test_prediction_range_mm": [float(average_test_prediction.min()), float(average_test_prediction.max())],
        "folds": fold_summaries,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    write_submission(args.output_dir / "submission.txt", test_names, average_test_prediction)
    print(f"Validation MAE: {oof_mae:.4f} mm")
    print(f"Submission: {args.output_dir / 'submission.txt'}")


if __name__ == "__main__":
    main()
