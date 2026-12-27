#!/usr/bin/env python3
"""EfficientNet-B0 dual-ROI needle-depth regression.

This is an independent visual model from the earlier ResNet-18 experiment.
Each frame is viewed twice by a *shared* ImageNet-pretrained EfficientNet-B0:

* detail ROI: needle / skin-contact area;
* context ROI: holder, arm and surrounding insertion context.

The two visual descriptors are fused with the 12 legacy geometric features.
Only the final EfficientNet feature block and the regression head are trainable
by default, which is deliberately conservative for 57 labelled images.

Outputs are compatible with optimize_multi_ensemble.py:
  validation_predictions.csv, submission.txt, metrics.json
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
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms
except ImportError as error:
    raise SystemExit(
        "PyTorch and torchvision are required. Install them with:\n"
        "  pip install torch torchvision\n"
        f"Original error: {error}"
    )

from train_depth_regressor import (
    GEOMETRY_COLUMNS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LEGACY_GEOMETRY_COLUMNS,
    PHYSICAL_LITE_COLUMNS,
    Sample,
    choose_device,
    make_geometry_cache,
    read_test_paths,
    read_training_samples,
    set_seed,
    stratified_folds,
    temporal_block_folds,
    temporal_forward_folds,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EfficientNet-B0 dual-ROI needle-depth regression")
    parser.add_argument("--train_dir", type=Path, required=True)
    parser.add_argument("--test_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("runs/efficientnet_b0_dual_roi"))
    parser.add_argument("--mode", choices=("cv", "full"), default="cv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--split_strategy",
        choices=("temporal_purged", "temporal_forward", "depth_stratified"),
        default="temporal_purged",
    )
    parser.add_argument("--temporal_gap", type=int, default=1)
    parser.add_argument("--forward_min_train", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=2030)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--detail_crop",
        nargs=4,
        type=int,
        default=(960, 350, 1240, 680),
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Tight crop around the needle and skin-contact region.",
    )
    parser.add_argument(
        "--context_crop",
        nargs=4,
        type=int,
        default=(820, 230, 1440, 820),
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Wider crop containing the holder, arm and local context.",
    )
    parser.add_argument(
        "--detail_size",
        type=int,
        default=224,
        help="Square input resolution for the needle-detail branch; use 320 for the high-resolution variant.",
    )
    parser.add_argument(
        "--context_size",
        type=int,
        default=224,
        help="Square input resolution for the wider-context branch.",
    )
    parser.add_argument(
        "--geometry_mode",
        choices=("legacy", "physical_lite", "physical"),
        default="legacy",
        help="legacy is the recommended starting point based on prior experiments.",
    )
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument(
        "--unfreeze_blocks",
        type=int,
        default=1,
        help="Number of final EfficientNet feature blocks to fine-tune; use 0 for a frozen backbone.",
    )
    return parser.parse_args()


def make_transforms(
    detail_size: int,
    context_size: int,
) -> tuple[transforms.Compose, transforms.Compose, transforms.Compose, transforms.Compose]:
    """Build independent transforms for high-resolution detail and context views."""
    if detail_size < 32 or context_size < 32:
        raise ValueError("--detail_size and --context_size must both be at least 32.")

    def train_transform(size: int) -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ColorJitter(brightness=0.06, contrast=0.06, saturation=0.03),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def eval_transform(size: int) -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    return (
        train_transform(detail_size),
        train_transform(context_size),
        eval_transform(detail_size),
        eval_transform(context_size),
    )


class DualRoiDataset(Dataset):
    def __init__(
        self,
        samples: list[Sample],
        detail_transform: transforms.Compose,
        context_transform: transforms.Compose,
        detail_crop: tuple[int, int, int, int],
        context_crop: tuple[int, int, int, int],
        geometry_cache: dict[str, np.ndarray],
        geometry_mean: np.ndarray,
        geometry_std: np.ndarray,
    ):
        self.samples = samples
        self.detail_transform = detail_transform
        self.context_transform = context_transform
        self.detail_crop = detail_crop
        self.context_crop = context_crop
        self.geometry_cache = geometry_cache
        self.geometry_mean = geometry_mean
        self.geometry_std = geometry_std

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with Image.open(sample.path) as image:
            image = image.convert("RGB")
            detail = image.crop(self.detail_crop)
            context = image.crop(self.context_crop)
        geometry = (self.geometry_cache[sample.name] - self.geometry_mean) / self.geometry_std
        return (
            self.detail_transform(detail),
            self.context_transform(context),
            np.float32(sample.target),
            geometry.astype(np.float32),
            sample.name,
        )


class DualRoiTestDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        detail_transform: transforms.Compose,
        context_transform: transforms.Compose,
        detail_crop: tuple[int, int, int, int],
        context_crop: tuple[int, int, int, int],
        geometry_cache: dict[str, np.ndarray],
        geometry_mean: np.ndarray,
        geometry_std: np.ndarray,
    ):
        self.paths = paths
        self.detail_transform = detail_transform
        self.context_transform = context_transform
        self.detail_crop = detail_crop
        self.context_crop = context_crop
        self.geometry_cache = geometry_cache
        self.geometry_mean = geometry_mean
        self.geometry_std = geometry_std

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            detail = image.crop(self.detail_crop)
            context = image.crop(self.context_crop)
        geometry = (self.geometry_cache[path.name] - self.geometry_mean) / self.geometry_std
        return self.detail_transform(detail), self.context_transform(context), geometry.astype(np.float32), path.name


class DualRoiEfficientNet(nn.Module):
    def __init__(self, pretrained: bool, geometry_dim: int, unfreeze_blocks: int):
        super().__init__()
        if unfreeze_blocks < 0:
            raise ValueError("--unfreeze_blocks must be zero or greater.")
        try:
            if hasattr(models, "EfficientNet_B0_Weights"):
                weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
                backbone = models.efficientnet_b0(weights=weights)
            else:
                backbone = models.efficientnet_b0(pretrained=pretrained)
        except Exception as error:
            if pretrained:
                raise RuntimeError(
                    "Unable to load ImageNet EfficientNet-B0 weights. Ensure the server can download/cache them, "
                    "or rerun explicitly with --no_pretrained."
                ) from error
            raise
        feature_dim = backbone.classifier[-1].in_features
        backbone.classifier = nn.Identity()
        for parameter in backbone.parameters():
            parameter.requires_grad = False
        available_blocks = list(backbone.features.children())
        if unfreeze_blocks > len(available_blocks):
            raise ValueError(f"--unfreeze_blocks cannot exceed {len(available_blocks)} for EfficientNet-B0.")
        for block in available_blocks[-unfreeze_blocks:] if unfreeze_blocks else []:
            for parameter in block.parameters():
                parameter.requires_grad = True
        self.backbone = backbone
        self.visual_norm = nn.LayerNorm(feature_dim * 2)
        self.geometry_encoder = nn.Sequential(
            nn.Linear(geometry_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.05),
        )
        self.regressor = nn.Sequential(
            nn.Linear(feature_dim * 2 + 32, 192),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.30),
            nn.Linear(192, 1),
        )

    def forward(self, detail: torch.Tensor, context: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        detail_features = self.backbone(detail)
        context_features = self.backbone(context)
        visual = self.visual_norm(torch.cat((detail_features, context_features), dim=1))
        merged = torch.cat((visual, self.geometry_encoder(geometry)), dim=1)
        return self.regressor(merged)


def freeze_batch_norm(model: nn.Module) -> None:
    """Keep batch-normalization statistics stable for tiny training folds."""
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def set_training_mode(model: DualRoiEfficientNet, freeze_backbone: bool) -> None:
    """Train the head while keeping a fully frozen visual encoder deterministic."""
    model.train()
    freeze_batch_norm(model)
    if freeze_backbone:
        # EfficientNet includes stochastic-depth layers.  They must not perturb
        # fixed visual descriptors when --unfreeze_blocks 0 is requested.
        model.backbone.eval()


def build_folds(sample_count: int, targets: np.ndarray, args: argparse.Namespace):
    all_indices = np.arange(sample_count, dtype=np.int64)
    if args.split_strategy == "temporal_purged":
        result = []
        for validation in temporal_block_folds(sample_count, args.folds):
            start, end = int(validation.min()), int(validation.max())
            excluded = np.arange(max(0, start - args.temporal_gap), min(sample_count - 1, end + args.temporal_gap) + 1)
            result.append((np.setdiff1d(all_indices, excluded), validation, np.setdiff1d(excluded, validation)))
        return result
    if args.split_strategy == "temporal_forward":
        result = []
        for validation in temporal_forward_folds(sample_count, args.folds, args.forward_min_train):
            start = int(validation.min())
            train_end = max(0, start - args.temporal_gap)
            result.append((np.arange(train_end), validation, np.arange(train_end, start)))
        return result
    return [
        (np.setdiff1d(all_indices, validation), validation, np.empty(0, dtype=np.int64))
        for validation in stratified_folds(targets, args.folds, args.seed)
    ]


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    target_mean: float,
    target_std: float,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, list[str]]:
    model.eval()
    predictions, targets, names = [], [], []
    for detail, context, batch_targets, geometry, batch_names in loader:
        output = model(detail.to(device), context.to(device), geometry.to(device)).squeeze(1)
        predictions.extend((output.cpu().numpy() * target_std + target_mean).tolist())
        targets.extend(batch_targets.numpy().tolist())
        names.extend(batch_names)
    prediction_array = np.asarray(predictions)
    target_array = np.asarray(targets)
    return float(np.mean(np.abs(prediction_array - target_array))), prediction_array, target_array, names


@torch.no_grad()
def predict_test(
    model: nn.Module,
    loader: DataLoader,
    target_mean: float,
    target_std: float,
    device: torch.device,
) -> tuple[list[str], np.ndarray]:
    model.eval()
    predictions, names = [], []
    for detail, context, geometry, batch_names in loader:
        output = model(detail.to(device), context.to(device), geometry.to(device)).squeeze(1)
        predictions.extend((output.cpu().numpy() * target_std + target_mean).tolist())
        names.extend(batch_names)
    return names, np.asarray(predictions)


def make_loaders(
    train_samples: list[Sample],
    validation_samples: list[Sample] | None,
    test_paths: list[Path],
    args: argparse.Namespace,
    device: torch.device,
    geometry_cache: dict[str, np.ndarray],
):
    detail_train_transform, context_train_transform, detail_eval_transform, context_eval_transform = make_transforms(
        args.detail_size, args.context_size
    )
    values = np.vstack([geometry_cache[sample.name] for sample in train_samples])
    geometry_mean = values.mean(axis=0)
    geometry_std = values.std(axis=0)
    geometry_std[geometry_std < 1e-6] = 1.0
    common = (tuple(args.detail_crop), tuple(args.context_crop), geometry_cache, geometry_mean, geometry_std)
    train_loader = DataLoader(
        DualRoiDataset(train_samples, detail_train_transform, context_train_transform, *common),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = None
    if validation_samples is not None:
        validation_loader = DataLoader(
            DualRoiDataset(validation_samples, detail_eval_transform, context_eval_transform, *common),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
    test_loader = DataLoader(
        DualRoiTestDataset(test_paths, detail_eval_transform, context_eval_transform, *common),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    return train_loader, validation_loader, test_loader, values.shape[1], geometry_mean, geometry_std


def train_one_fold(
    train_samples: list[Sample],
    validation_samples: list[Sample],
    test_paths: list[Path],
    args: argparse.Namespace,
    device: torch.device,
    fold_dir: Path,
    geometry_cache: dict[str, np.ndarray],
):
    fold_dir.mkdir(parents=True, exist_ok=True)
    target_values = np.asarray([sample.target for sample in train_samples], dtype=np.float32)
    target_mean, target_std = float(target_values.mean()), float(target_values.std())
    if target_std < 1e-6:
        raise ValueError("Training targets have zero variance.")
    train_loader, validation_loader, test_loader, geometry_dim, geometry_mean, geometry_std = make_loaders(
        train_samples, validation_samples, test_paths, args, device, geometry_cache
    )
    assert validation_loader is not None
    model = DualRoiEfficientNet(not args.no_pretrained, geometry_dim, args.unfreeze_blocks).to(device)
    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    loss_fn = nn.SmoothL1Loss(beta=0.5)
    best_mae, best_epoch, stale_epochs = float("inf"), 0, 0
    history = []
    checkpoint_path = fold_dir / "best_model.pt"
    for epoch in range(1, args.epochs + 1):
        set_training_mode(model, freeze_backbone=args.unfreeze_blocks == 0)
        losses = []
        for detail, context, targets, geometry, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(detail.to(device), context.to(device), geometry.to(device)).squeeze(1)
            normalized = (targets.to(device) - target_mean) / target_std
            loss = loss_fn(prediction, normalized)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        validation_mae, _, _, _ = evaluate(model, validation_loader, target_mean, target_std, device)
        scheduler.step(validation_mae)
        learning_rate = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_mae": validation_mae, "lr": learning_rate})
        print(
            f"{fold_dir.name} epoch {epoch:03d}: train_loss={np.mean(losses):.4f} "
            f"val_mae={validation_mae:.4f} lr={learning_rate:.2e}"
        )
        if validation_mae < best_mae:
            best_mae, best_epoch, stale_epochs = validation_mae, epoch, 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "target_mean": target_mean,
                    "target_std": target_std,
                    "geometry_mean": geometry_mean.tolist(),
                    "geometry_std": geometry_std.tolist(),
                    "detail_crop": tuple(args.detail_crop),
                    "context_crop": tuple(args.context_crop),
                    "detail_size": args.detail_size,
                    "context_size": args.context_size,
                    "best_epoch": best_epoch,
                    "best_val_mae": best_mae,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"{fold_dir.name}: early stopping at epoch {epoch}")
                break
    (fold_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    validation_mae, validation_prediction, validation_targets, validation_names = evaluate(
        model, validation_loader, checkpoint["target_mean"], checkpoint["target_std"], device
    )
    test_names, test_prediction = predict_test(
        model, test_loader, checkpoint["target_mean"], checkpoint["target_std"], device
    )
    summary = {
        "best_epoch": checkpoint["best_epoch"],
        "best_val_mae": validation_mae,
        "training_count": len(train_samples),
        "validation_count": len(validation_samples),
    }
    (fold_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return validation_names, validation_prediction, validation_targets, test_names, test_prediction, summary


def train_full_model(
    train_samples: list[Sample],
    test_paths: list[Path],
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
    geometry_cache: dict[str, np.ndarray],
) -> tuple[list[str], np.ndarray]:
    output_dir.mkdir(parents=True, exist_ok=True)
    target_values = np.asarray([sample.target for sample in train_samples], dtype=np.float32)
    target_mean, target_std = float(target_values.mean()), float(target_values.std())
    train_loader, _, test_loader, geometry_dim, geometry_mean, geometry_std = make_loaders(
        train_samples, None, test_paths, args, device, geometry_cache
    )
    model = DualRoiEfficientNet(not args.no_pretrained, geometry_dim, args.unfreeze_blocks).to(device)
    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    loss_fn = nn.SmoothL1Loss(beta=0.5)
    history = []
    for epoch in range(1, args.epochs + 1):
        set_training_mode(model, freeze_backbone=args.unfreeze_blocks == 0)
        losses = []
        for detail, context, targets, geometry, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(detail.to(device), context.to(device), geometry.to(device)).squeeze(1)
            loss = loss_fn(prediction, (targets.to(device) - target_mean) / target_std)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses))})
        print(f"full_model epoch {epoch:03d}: train_loss={np.mean(losses):.4f}")
    torch.save(
        {
            "model_state": model.state_dict(),
            "target_mean": target_mean,
            "target_std": target_std,
            "geometry_mean": geometry_mean.tolist(),
            "geometry_std": geometry_std.tolist(),
            "detail_crop": tuple(args.detail_crop),
            "context_crop": tuple(args.context_crop),
            "detail_size": args.detail_size,
            "context_size": args.context_size,
            "epochs": args.epochs,
        },
        output_dir / "full_model.pt",
    )
    (output_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(
        json.dumps({"epochs": args.epochs, "training_count": len(train_samples)}, indent=2), encoding="utf-8"
    )
    return predict_test(model, test_loader, target_mean, target_std, device)


def write_submission(output_path: Path, names: Iterable[str], predictions: np.ndarray) -> None:
    names = list(names)
    if len(names) != len(predictions) or not np.isfinite(predictions).all():
        raise ValueError("Submission contains mismatched or non-finite predictions.")
    output_path.write_text(
        "".join(f"{name} {max(0.0, float(prediction)):.6f}\n" for name, prediction in zip(names, predictions)),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.temporal_gap < 0:
        raise ValueError("--temporal_gap must be zero or greater.")
    if args.detail_size < 32 or args.context_size < 32:
        raise ValueError("--detail_size and --context_size must both be at least 32.")
    set_seed(args.seed)
    device = choose_device(args.device)
    samples = read_training_samples(args.train_dir)
    test_paths = read_test_paths(args.test_dir)
    targets = np.asarray([sample.target for sample in samples], dtype=float)
    all_paths = [sample.path for sample in samples] + test_paths
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps({key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, indent=2),
        encoding="utf-8",
    )
    print(f"Device: {device}; labelled images: {len(samples)}; test images: {len(test_paths)}")
    print("Model: shared EfficientNet-B0 dual ROI + geometry fusion")
    print(
        f"Detail ROI: {tuple(args.detail_crop)} -> {args.detail_size}x{args.detail_size}; "
        f"context ROI: {tuple(args.context_crop)} -> {args.context_size}x{args.context_size}"
    )
    print(f"Extracting {args.geometry_mode} geometry features...")
    geometry_cache = make_geometry_cache(all_paths, tuple(args.detail_crop), geometry_mode=args.geometry_mode)
    geometry_columns = {
        "legacy": LEGACY_GEOMETRY_COLUMNS,
        "physical_lite": PHYSICAL_LITE_COLUMNS,
        "physical": GEOMETRY_COLUMNS,
    }[args.geometry_mode]
    with (args.output_dir / "geometry_features.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("name",) + tuple(geometry_columns))
        for path in all_paths:
            writer.writerow((path.name,) + tuple(float(value) for value in geometry_cache[path.name]))

    expected_test_names = [path.name for path in test_paths]
    if args.mode == "full":
        names, prediction = train_full_model(
            samples, test_paths, args, device, args.output_dir / "full_model", geometry_cache
        )
        if names != expected_test_names:
            raise RuntimeError("Test image order changed during full-model prediction.")
        write_submission(args.output_dir / "submission.txt", names, prediction)
        (args.output_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "model": "efficientnet_b0_shared_dual_roi_geometry_fusion",
                    "mode": "full",
                    "training_count": len(samples),
                    "test_row_count": len(test_paths),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Submission: {args.output_dir / 'submission.txt'}")
        return

    folds = build_folds(len(samples), targets, args)
    oof_prediction = np.full(len(samples), np.nan, dtype=float)
    oof_fold = np.full(len(samples), -1, dtype=int)
    averaged_test_prediction = np.zeros(len(test_paths), dtype=float)
    fold_summaries = []
    for fold_number, (train_indices, validation_indices, purged_indices) in enumerate(folds, start=1):
        if len(train_indices) < 5:
            raise ValueError("This split leaves fewer than five training images.")
        train_samples = [samples[index] for index in train_indices]
        validation_samples = [samples[index] for index in validation_indices]
        print(
            f"\nFold {fold_number}/{len(folds)}: validation {validation_samples[0].name}–{validation_samples[-1].name}; "
            f"train={len(train_samples)}, purged={len(purged_indices)}"
        )
        result = train_one_fold(
            train_samples, validation_samples, test_paths, args, device, args.output_dir / f"fold_{fold_number}", geometry_cache
        )
        validation_names, validation_prediction, _, test_names, test_prediction, summary = result
        if test_names != expected_test_names:
            raise RuntimeError("Test image order changed between folds.")
        name_to_index = {sample.name: index for index, sample in enumerate(samples)}
        for name, prediction in zip(validation_names, validation_prediction):
            index = name_to_index[name]
            oof_prediction[index] = prediction
            oof_fold[index] = fold_number
        averaged_test_prediction += test_prediction / len(folds)
        summary.update(
            {
                "fold": fold_number,
                "validation_name_range": [validation_samples[0].name, validation_samples[-1].name],
                "purged_count": len(purged_indices),
            }
        )
        fold_summaries.append(summary)

    observed = ~np.isnan(oof_prediction)
    if not observed.any():
        raise RuntimeError("No validation images received OOF predictions.")
    if args.split_strategy != "temporal_forward" and not observed.all():
        raise RuntimeError("A non-forward CV split must yield OOF predictions for every labelled image.")
    oof_mae = float(np.mean(np.abs(oof_prediction[observed] - targets[observed])))
    with (args.output_dir / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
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
    write_submission(args.output_dir / "submission.txt", expected_test_names, averaged_test_prediction)
    metrics = {
        "model": "efficientnet_b0_shared_dual_roi_geometry_fusion",
        "mode": "cv",
        "geometry_columns": geometry_columns,
        "oof_mae_mm": oof_mae,
        "oof_count": int(observed.sum()),
        "test_row_count": len(test_paths),
        "test_prediction_range_mm": [float(averaged_test_prediction.min()), float(averaged_test_prediction.max())],
        "folds": fold_summaries,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Validation MAE: {oof_mae:.4f} mm")
    print(f"Submission: {args.output_dir / 'submission.txt'}")


if __name__ == "__main__":
    main()
