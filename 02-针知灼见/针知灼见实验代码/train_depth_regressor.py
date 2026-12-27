#!/usr/bin/env python3
"""Train and validate a needle-insertion-depth regression model.

The script expects the competition layout:
  <train_dir>/images/*.jpg
  <train_dir>/train.txt
  <test_dir>/images/*.jpg

It uses only the image area around the needle, creates a validation split or
cross-validation folds, saves the best weight for every fold, reports MAE, and
writes a competition-format submission.txt.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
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


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Sample:
    name: str
    path: Path
    target: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Needle depth regression trainer")
    parser.add_argument("--train_dir", type=Path, required=True)
    parser.add_argument("--test_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("runs/needle_depth"))
    parser.add_argument("--mode", choices=("holdout", "cv", "full"), default="cv")
    parser.add_argument("--folds", type=int, default=5, help="Used only in cv mode")
    parser.add_argument(
        "--split_strategy",
        choices=("temporal_purged", "temporal_forward", "depth_stratified"),
        default="temporal_purged",
        help=(
            "temporal_purged keeps each validation fold as a consecutive filename block and "
            "removes its adjacent frames from training; depth_stratified is the earlier random "
            "depth-balanced split; temporal_forward trains only on frames before each validation block."
        ),
    )
    parser.add_argument(
        "--temporal_gap",
        type=int,
        default=1,
        help="Frames excluded on each side of a temporal validation block (temporal_purged only).",
    )
    parser.add_argument(
        "--forward_min_train",
        type=int,
        default=24,
        help="Minimum chronological prefix before the first temporal_forward validation block.",
    )
    parser.add_argument("--val_ratio", type=float, default=0.20, help="Used only in holdout mode")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, or cpu")
    parser.add_argument(
        "--crop",
        nargs=4,
        type=int,
        default=(960, 350, 1240, 680),
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Needle-region crop in original 1920×1080 image coordinates",
    )
    parser.add_argument(
        "--no_pretrained",
        action="store_true",
        help="Do not load ImageNet ResNet-18 weights. Use only if weights cannot be obtained.",
    )
    parser.add_argument(
        "--cnn_only",
        action="store_true",
        help="Disable geometric features and run the ResNet-only baseline for comparison.",
    )
    parser.add_argument(
        "--geometry_mode",
        choices=("legacy", "physical_lite", "physical"),
        default="physical_lite",
        help=(
            "legacy uses the original 12 image-statistic features; physical_lite uses eight "
            "stable needle/skin geometry features; physical uses the full feature set."
        ),
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    return device


def read_training_samples(train_dir: Path) -> list[Sample]:
    label_file = train_dir / "train.txt"
    image_dir = train_dir / "images"
    if not label_file.is_file() or not image_dir.is_dir():
        raise FileNotFoundError("Expected train.txt and images/ under --train_dir.")
    samples = []
    for line_number, line in enumerate(label_file.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"Invalid label line {line_number}: {line!r}")
        name, target_text = fields
        path = image_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing labelled image: {path}")
        samples.append(Sample(name=name, path=path, target=float(target_text)))
    if len(samples) < 10:
        raise ValueError("At least 10 labelled images are required for validation.")
    return sorted(samples, key=lambda sample: int(Path(sample.name).stem))


def read_test_paths(test_dir: Path) -> list[Path]:
    image_dir = test_dir / "images"
    if not image_dir.is_dir():
        raise FileNotFoundError("Expected images/ under --test_dir.")
    paths = sorted(image_dir.glob("*.jpg"), key=lambda path: int(path.stem))
    if not paths:
        raise FileNotFoundError(f"No JPG images found in {image_dir}")
    return paths


def stratified_folds(targets: np.ndarray, folds: int, seed: int) -> list[np.ndarray]:
    """Spread low, medium and high depths across every fold without sklearn."""
    if folds < 2 or folds > len(targets):
        raise ValueError("--folds must be between 2 and the number of labelled images.")
    rng = np.random.default_rng(seed)
    ordered = np.argsort(targets)
    fold_indices = [[] for _ in range(folds)]
    for start in range(0, len(ordered), folds):
        block = ordered[start : start + folds].copy()
        rng.shuffle(block)
        for fold_number, index in enumerate(block):
            fold_indices[fold_number].append(int(index))
    return [np.asarray(indices, dtype=np.int64) for indices in fold_indices]


def temporal_block_folds(sample_count: int, folds: int) -> list[np.ndarray]:
    """Split filename-sorted samples into consecutive, nearly equal validation blocks."""
    if folds < 2 or folds > sample_count:
        raise ValueError("--folds must be between 2 and the number of labelled images.")
    return [block.astype(np.int64) for block in np.array_split(np.arange(sample_count), folds) if len(block)]


def temporal_forward_folds(sample_count: int, folds: int, minimum_train_size: int) -> list[np.ndarray]:
    """Create trailing validation blocks for predicting future video frames.

    For 57 samples, three folds and the default prefix of 24, the blocks are
    24–34, 35–45 and 46–56. Training for each block uses only earlier frames.
    """
    if folds < 1:
        raise ValueError("--folds must be at least 1.")
    if minimum_train_size < 5 or minimum_train_size >= sample_count:
        raise ValueError("--forward_min_train must be at least 5 and smaller than the number of labelled images.")
    validation_size = (sample_count - minimum_train_size) // folds
    if validation_size < 1:
        raise ValueError("Not enough samples after --forward_min_train for the requested number of forward folds.")
    first_start = sample_count - validation_size * folds
    return [
        np.arange(first_start + fold * validation_size, first_start + (fold + 1) * validation_size, dtype=np.int64)
        for fold in range(folds)
    ]


def make_holdout(
    targets: np.ndarray,
    val_ratio: float,
    seed: int,
    split_strategy: str,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.05 <= val_ratio < 0.5:
        raise ValueError("--val_ratio must be in [0.05, 0.5).")
    pseudo_folds = max(2, round(1.0 / val_ratio))
    if split_strategy in {"temporal_purged", "temporal_forward"}:
        # For a one-off holdout, reserving the final chronological block also
        # avoids using future frames to evaluate an earlier frame.
        validation = temporal_block_folds(len(targets), pseudo_folds)[-1]
    else:
        validation = stratified_folds(targets, pseudo_folds, seed)[0]
    training = np.setdiff1d(np.arange(len(targets)), validation)
    return training, validation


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

PHYSICAL_GEOMETRY_COLUMNS = (
    "needle_proximal_x",
    "needle_proximal_y",
    "needle_distal_x",
    "needle_distal_y",
    "hub_anchor_x",
    "hub_anchor_y",
    "hub_dark_area",
    "skin_contact_x",
    "skin_contact_y",
    "skin_contact_axis_position",
    "proximal_to_contact_length",
    "hub_to_contact_length",
    "contact_to_line_end_length",
    "skin_coverage_at_contact",
    "contact_edge_strength",
    "contact_confidence",
    "surface_tangent_sin",
    "surface_tangent_cos",
    "needle_surface_incidence",
)

GEOMETRY_COLUMNS = LEGACY_GEOMETRY_COLUMNS + PHYSICAL_GEOMETRY_COLUMNS

# A deliberately small set for the low-data regime. The first six describe the
# detected needle axis itself; the final two add the two physical quantities
# most closely tied to insertion without relying on skin colour statistics.
PHYSICAL_LITE_COLUMNS = (
    "needle_angle",
    "needle_offset",
    "needle_strength",
    "needle_visible_length",
    "needle_t_start",
    "needle_t_end",
    "hub_to_contact_length",
    "needle_surface_incidence",
)


def weighted_centroid(mask: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    """Return normalized x/y centroid and area for a binary visual mask."""
    height, width = mask.shape
    count = int(mask.sum())
    if count == 0:
        return 0.5, 0.5, 0.0
    yy, xx = np.nonzero(mask)
    local_weights = weights[mask]
    total = float(local_weights.sum())
    if total <= 1e-8:
        local_weights = np.ones_like(local_weights, dtype=float)
        total = float(count)
    x = float(np.dot(xx, local_weights) / total / max(width - 1, 1))
    y = float(np.dot(yy, local_weights) / total / max(height - 1, 1))
    return x, y, float(count / mask.size)


def extract_geometry_features(
    path: Path,
    crop: tuple[int, int, int, int],
    include_physical: bool = True,
) -> np.ndarray:
    """Extract camera-stable image and physically interpretable needle features.

    The axis search only considers the observed down-left needle direction. On
    that axis the proximal end is near the hub and increasing axis position
    moves toward the arm. A skin-colour transition provides an estimated skin
    entry point. These estimates are deliberately supplied as features rather
    than hard constraints: the CNN can discount them if an occlusion defeats a
    detector in an individual frame.
    """
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB").crop(crop), dtype=np.float64) / 255.0
    height, width, _ = rgb.shape
    grey = rgb @ np.array([0.299, 0.587, 0.114])
    yy, xx = np.indices((height, width))

    gradient_x = np.zeros_like(grey)
    gradient_y = np.zeros_like(grey)
    gradient_x[:, 1:-1] = np.abs(grey[:, 2:] - grey[:, :-2])
    gradient_y[1:-1, :] = np.abs(grey[2:, :] - grey[:-2, :])
    edge = np.maximum(gradient_x, gradient_y)

    # Keep the expected needle/contact region while excluding most of the hand
    # and the down-right orange cable on the crop's far right.
    search_region = (
        (xx < int(width * 0.82))
        & (yy > int(height * 0.14))
        & (yy < int(height * 0.88))
    )
    region_edges = edge[search_region]
    threshold = float(np.percentile(region_edges, 84)) if region_edges.size else 1.0
    candidate = search_region & (edge >= max(threshold, 0.025))
    candidate_y, candidate_x = np.nonzero(candidate)
    candidate_weights = edge[candidate]
    if candidate_weights.size > 7000:
        keep = np.argpartition(candidate_weights, -7000)[-7000:]
        candidate_x, candidate_y, candidate_weights = (
            candidate_x[keep],
            candidate_y[keep],
            candidate_weights[keep],
        )

    diagonal = float(np.hypot(width, height))
    best_score, best_angle, best_rho = 0.0, 135.0, 0.0
    if candidate_weights.size:
        for degree in range(112, 163, 2):
            angle = np.deg2rad(degree)
            normal_x, normal_y = -np.sin(angle), np.cos(angle)
            rho = np.rint(candidate_x * normal_x + candidate_y * normal_y).astype(int)
            rho_offset = 600
            histogram = np.bincount(rho + rho_offset, weights=candidate_weights, minlength=1200)
            index = int(np.argmax(histogram))
            score = float(histogram[index])
            if score > best_score:
                best_score, best_angle, best_rho = score, float(degree), float(index - rho_offset)

    angle = np.deg2rad(best_angle)
    normal_x, normal_y = -np.sin(angle), np.cos(angle)
    direction_x, direction_y = np.cos(angle), np.sin(angle)
    line_distance = np.abs(xx * normal_x + yy * normal_y - best_rho)
    line_pixels = search_region & (line_distance < 1.5) & (edge >= max(threshold, 0.025))
    line_y, line_x = np.nonzero(line_pixels)
    if line_x.size:
        line_t = line_x * direction_x + line_y * direction_y
        line_start, line_end = float(line_t.min()), float(line_t.max())
    else:
        line_start = line_end = 0.0

    holder_region = (
        (xx > int(width * 0.45))
        & (xx < int(width * 0.82))
        & (yy > int(height * 0.25))
        & (yy < int(height * 0.68))
    )
    holder_threshold = float(np.percentile(edge[holder_region], 84))
    holder = holder_region & (edge >= max(holder_threshold, 0.025))
    dark_threshold = float(np.percentile(grey[search_region], 12))
    dark = search_region & (grey < dark_threshold)
    holder_x, holder_y, holder_area = weighted_centroid(holder, edge + 1e-4)
    dark_x, dark_y, dark_area = weighted_centroid(dark, edge + 1e-4)
    line_strength = best_score / max(float(candidate_weights.sum()), 1e-6)
    legacy = np.asarray(
        (
            best_angle / 180.0,
            best_rho / diagonal,
            line_strength,
            (line_end - line_start) / diagonal,
            line_start / diagonal,
            line_end / diagonal,
            holder_x,
            holder_y,
            holder_area,
            dark_x,
            dark_y,
            dark_area,
        ),
        dtype=np.float32,
    )
    if not include_physical:
        return legacy

    # A line point can be written as rho * normal + t * direction. The
    # direction is chosen from the connector/hub toward the arm.
    has_axis = bool(line_x.size and best_score > 0.0)
    if has_axis:
        proximal_t, distal_t = line_start, line_end
    else:
        proximal_t = distal_t = 0.0
    proximal_x = best_rho * normal_x + proximal_t * direction_x
    proximal_y = best_rho * normal_y + proximal_t * direction_y
    distal_x = best_rho * normal_x + distal_t * direction_x
    distal_y = best_rho * normal_y + distal_t * direction_y
    if not has_axis:
        proximal_x, proximal_y = width * 0.60, height * 0.45
        distal_x, distal_y = proximal_x, proximal_y

    # Locate a dark connector/hub close to the proximal end of the needle.
    axis_t = xx * direction_x + yy * direction_y
    axis_span = max(distal_t - proximal_t, 8.0)
    hub_region = (
        (line_distance < 16.0)
        & (axis_t >= proximal_t - 10.0)
        & (axis_t <= proximal_t + min(30.0, axis_span * 0.45))
    )
    if hub_region.any():
        hub_dark_threshold = float(np.percentile(grey[hub_region], 35))
        hub_dark = hub_region & (grey <= hub_dark_threshold)
        hub_x, hub_y, hub_area = weighted_centroid(hub_dark, edge + (1.0 - grey) + 1e-4)
        if hub_area <= 1e-5:
            hub_x, hub_y, hub_area = proximal_x / max(width - 1, 1), proximal_y / max(height - 1, 1), 0.0
    else:
        hub_x, hub_y, hub_area = proximal_x / max(width - 1, 1), proximal_y / max(height - 1, 1), 0.0

    # Along a narrow ribbon centred on the needle, find the first sustained
    # skin-like region after the proximal endpoint. This is the estimated X
    # (skin contact) point in the task diagram.
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    skin_like = (
        (red > 0.28)
        & (red > green * 0.98)
        & (green > blue * 1.02)
        & ((red - blue) > 0.035)
    )
    ribbon = (line_distance <= 4.5) & (axis_t >= proximal_t - 12.0) & (axis_t <= distal_t + 20.0)
    contact_t = distal_t
    skin_at_contact = 0.0
    contact_edge = 0.0
    contact_confidence = 0.0
    if has_axis and ribbon.any():
        ribbon_t = np.rint(axis_t[ribbon]).astype(int)
        minimum_t, maximum_t = int(ribbon_t.min()), int(ribbon_t.max())
        length = maximum_t - minimum_t + 1
        bins = ribbon_t - minimum_t
        counts = np.bincount(bins, minlength=length).astype(float)
        skin_counts = np.bincount(bins, weights=skin_like[ribbon].astype(float), minlength=length)
        edge_sums = np.bincount(bins, weights=edge[ribbon], minlength=length)
        skin_profile = np.divide(skin_counts, counts, out=np.zeros_like(skin_counts), where=counts > 0)
        edge_profile = np.divide(edge_sums, counts, out=np.zeros_like(edge_sums), where=counts > 0)
        start_bin = max(0, int(np.ceil(proximal_t + max(5.0, axis_span * 0.15))) - minimum_t)
        end_bin = min(length - 1, int(np.floor(distal_t + min(15.0, axis_span * 0.25))) - minimum_t)
        for index in range(start_bin, max(start_bin, end_bin - 1) + 1):
            upper = min(length, index + 3)
            if upper - index < 2:
                continue
            if counts[index:upper].mean() >= 2.0 and skin_profile[index:upper].mean() >= 0.45:
                contact_t = float(index + minimum_t)
                skin_at_contact = float(skin_profile[index:upper].mean())
                contact_edge = float(edge_profile[index:upper].mean())
                contact_confidence = float(
                    np.clip(0.65 * skin_at_contact + 0.35 * min(contact_edge / 0.08, 1.0), 0.0, 1.0)
                )
                break

    contact_x = best_rho * normal_x + contact_t * direction_x
    contact_y = best_rho * normal_y + contact_t * direction_y
    if not has_axis:
        contact_x, contact_y = proximal_x, proximal_y
    contact_x = float(np.clip(contact_x, 0.0, width - 1.0))
    contact_y = float(np.clip(contact_y, 0.0, height - 1.0))
    hub_axis_position = (hub_x * max(width - 1, 1)) * direction_x + (hub_y * max(height - 1, 1)) * direction_y
    hub_to_contact = abs(contact_t - hub_axis_position)

    # The local edge cloud around X estimates the tangent of the skin surface.
    # The incidence feature is physically meaningful: a shallow needle angle
    # changes the projection from along-needle movement to insertion depth.
    local_dx = xx - contact_x
    local_dy = yy - contact_y
    local_disc = local_dx * local_dx + local_dy * local_dy <= 20.0**2
    if local_disc.any():
        local_threshold = float(np.percentile(edge[local_disc], 80))
        local_edges = local_disc & (edge >= max(local_threshold, 0.025))
    else:
        local_edges = np.zeros_like(edge, dtype=bool)
    if int(local_edges.sum()) >= 6:
        local_weights = edge[local_edges] + 1e-5
        dx_values = local_dx[local_edges]
        dy_values = local_dy[local_edges]
        total_weight = float(local_weights.sum())
        covariance_xx = float(np.dot(local_weights, dx_values * dx_values) / total_weight)
        covariance_yy = float(np.dot(local_weights, dy_values * dy_values) / total_weight)
        covariance_xy = float(np.dot(local_weights, dx_values * dy_values) / total_weight)
        surface_tangent = 0.5 * float(np.arctan2(2.0 * covariance_xy, covariance_xx - covariance_yy))
    else:
        surface_tangent = 0.0
    incidence = abs(float(np.sin(angle - surface_tangent)))

    physical = np.asarray(
        (
            proximal_x / max(width - 1, 1),
            proximal_y / max(height - 1, 1),
            distal_x / max(width - 1, 1),
            distal_y / max(height - 1, 1),
            hub_x,
            hub_y,
            hub_area,
            contact_x / max(width - 1, 1),
            contact_y / max(height - 1, 1),
            contact_t / diagonal,
            max(contact_t - proximal_t, 0.0) / diagonal,
            hub_to_contact / diagonal,
            max(distal_t - contact_t, 0.0) / diagonal,
            skin_at_contact,
            contact_edge,
            contact_confidence,
            np.sin(surface_tangent),
            np.cos(surface_tangent),
            incidence,
        ),
        dtype=np.float32,
    )
    return np.concatenate((legacy, physical)).astype(np.float32)


def make_geometry_cache(
    paths: Iterable[Path],
    crop: tuple[int, int, int, int],
    geometry_mode: str = "physical_lite",
) -> dict[str, np.ndarray]:
    if geometry_mode not in {"legacy", "physical_lite", "physical"}:
        raise ValueError(f"Unknown geometry mode: {geometry_mode}")
    column_to_index = {column: index for index, column in enumerate(GEOMETRY_COLUMNS)}
    lite_indices = np.asarray([column_to_index[column] for column in PHYSICAL_LITE_COLUMNS], dtype=np.int64)
    cache = {}
    for path in paths:
        features = extract_geometry_features(path, crop, include_physical=geometry_mode != "legacy")
        if geometry_mode == "physical_lite":
            features = features[lite_indices]
        cache[path.name] = features
    return cache


class DepthDataset(Dataset):
    def __init__(
        self,
        samples: list[Sample],
        transform: transforms.Compose,
        crop: tuple[int, int, int, int],
        geometry_cache: dict[str, np.ndarray],
        geometry_mean: np.ndarray,
        geometry_std: np.ndarray,
    ):
        self.samples = samples
        self.transform = transform
        self.crop = tuple(crop)
        self.geometry_cache = geometry_cache
        self.geometry_mean = geometry_mean
        self.geometry_std = geometry_std

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with Image.open(sample.path) as image:
            image = image.convert("RGB").crop(self.crop)
        geometry = (self.geometry_cache[sample.name] - self.geometry_mean) / self.geometry_std
        return self.transform(image), np.float32(sample.target), geometry.astype(np.float32), sample.name


class TestDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        transform: transforms.Compose,
        crop: tuple[int, int, int, int],
        geometry_cache: dict[str, np.ndarray],
        geometry_mean: np.ndarray,
        geometry_std: np.ndarray,
    ):
        self.paths = paths
        self.transform = transform
        self.crop = tuple(crop)
        self.geometry_cache = geometry_cache
        self.geometry_mean = geometry_mean
        self.geometry_std = geometry_std

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        with Image.open(path) as image:
            image = image.convert("RGB").crop(self.crop)
        geometry = (self.geometry_cache[path.name] - self.geometry_mean) / self.geometry_std
        return self.transform(image), geometry.astype(np.float32), path.name


def make_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.03),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


class NeedleDepthRegressor(nn.Module):
    def __init__(self, pretrained: bool, geometry_dim: int, use_geometry: bool):
        super().__init__()
        self.use_geometry = use_geometry
        try:
            if hasattr(models, "ResNet18_Weights"):
                weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
                resnet = models.resnet18(weights=weights)
            else:
                # Compatibility with older torchvision installations.
                resnet = models.resnet18(pretrained=pretrained)
        except Exception as error:
            if pretrained:
                raise RuntimeError(
                    "Unable to load ImageNet ResNet-18 weights. Ensure the server can download/cache them, "
                    "or explicitly rerun with --no_pretrained."
                ) from error
            raise

        # Small dataset: retain generic low-level image features and fine-tune
        # only the high-level visual features around the needle.
        for parameter in resnet.parameters():
            parameter.requires_grad = False
        for module in (resnet.layer3, resnet.layer4):
            for parameter in module.parameters():
                parameter.requires_grad = True
        feature_dim = resnet.fc.in_features
        resnet.fc = nn.Identity()
        self.backbone = resnet
        if use_geometry:
            geometry_hidden_dim = 16 if geometry_dim <= len(PHYSICAL_LITE_COLUMNS) else 32
            self.geometry_encoder = nn.Sequential(
                nn.Linear(geometry_dim, geometry_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.05),
            )
            merged_dim = feature_dim + geometry_hidden_dim
        else:
            self.geometry_encoder = None
            merged_dim = feature_dim
        self.regressor = nn.Sequential(
            nn.Linear(merged_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(128, 1),
        )

    def forward(self, image: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        image_features = self.backbone(image)
        if self.use_geometry:
            geometry_features = self.geometry_encoder(geometry)
            image_features = torch.cat((image_features, geometry_features), dim=1)
        return self.regressor(image_features)


def build_model(pretrained: bool, geometry_dim: int, use_geometry: bool) -> nn.Module:
    return NeedleDepthRegressor(pretrained, geometry_dim, use_geometry)


def freeze_batch_norm(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, target_mean: float, target_std: float, device: torch.device):
    model.eval()
    predictions, targets, names = [], [], []
    for images, batch_targets, geometry, batch_names in loader:
        output = model(images.to(device), geometry.to(device)).squeeze(1).cpu().numpy() * target_std + target_mean
        predictions.extend(output.tolist())
        targets.extend(batch_targets.numpy().tolist())
        names.extend(batch_names)
    mae = float(np.mean(np.abs(np.asarray(predictions) - np.asarray(targets))))
    return mae, np.asarray(predictions), np.asarray(targets), names


@torch.no_grad()
def predict_test(model: nn.Module, loader: DataLoader, target_mean: float, target_std: float, device: torch.device):
    model.eval()
    predictions, names = [], []
    for images, geometry, batch_names in loader:
        output = model(images.to(device), geometry.to(device)).squeeze(1).cpu().numpy() * target_std + target_mean
        predictions.extend(output.tolist())
        names.extend(batch_names)
    return names, np.asarray(predictions)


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
    train_transform, eval_transform = make_transforms()
    target_values = np.asarray([sample.target for sample in train_samples], dtype=np.float32)
    target_mean = float(target_values.mean())
    target_std = float(target_values.std())
    if target_std < 1e-6:
        raise ValueError("Training targets have zero variance.")

    geometry_values = np.vstack([geometry_cache[sample.name] for sample in train_samples])
    geometry_mean = geometry_values.mean(axis=0)
    geometry_std = geometry_values.std(axis=0)
    geometry_std[geometry_std < 1e-6] = 1.0
    train_loader = DataLoader(
        DepthDataset(train_samples, train_transform, args.crop, geometry_cache, geometry_mean, geometry_std),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        DepthDataset(validation_samples, eval_transform, args.crop, geometry_cache, geometry_mean, geometry_std),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        TestDataset(test_paths, eval_transform, args.crop, geometry_cache, geometry_mean, geometry_std),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(
        pretrained=not args.no_pretrained,
        geometry_dim=geometry_values.shape[1],
        use_geometry=not args.cnn_only,
    ).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    loss_fn = nn.SmoothL1Loss(beta=0.5)

    best_mae = float("inf")
    best_epoch = 0
    history = []
    stale_epochs = 0
    checkpoint_path = fold_dir / "best_model.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        freeze_batch_norm(model)
        batch_losses = []
        for images, targets, geometry, _ in train_loader:
            normalized_targets = (targets.to(device) - target_mean) / target_std
            optimizer.zero_grad(set_to_none=True)
            prediction = model(images.to(device), geometry.to(device)).squeeze(1)
            loss = loss_fn(prediction, normalized_targets)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))
        validation_mae, _, _, _ = evaluate(model, validation_loader, target_mean, target_std, device)
        scheduler.step(validation_mae)
        learning_rate = optimizer.param_groups[0]["lr"]
        history.append(
            {"epoch": epoch, "train_loss": float(np.mean(batch_losses)), "val_mae": validation_mae, "lr": learning_rate}
        )
        print(
            f"{fold_dir.name} epoch {epoch:03d}: "
            f"train_loss={np.mean(batch_losses):.4f} val_mae={validation_mae:.4f} lr={learning_rate:.2e}"
        )
        if validation_mae < best_mae:
            best_mae = validation_mae
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "target_mean": target_mean,
                    "target_std": target_std,
                    "geometry_mean": geometry_mean.tolist(),
                    "geometry_std": geometry_std.tolist(),
                    "crop": tuple(args.crop),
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

    with (fold_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, ensure_ascii=False, indent=2)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    validation_mae, validation_predictions, validation_targets, validation_names = evaluate(
        model, validation_loader, checkpoint["target_mean"], checkpoint["target_std"], device
    )
    test_names, test_predictions = predict_test(
        model, test_loader, checkpoint["target_mean"], checkpoint["target_std"], device
    )
    fold_summary = {
        "best_epoch": checkpoint["best_epoch"],
        "best_val_mae": validation_mae,
        "train_count": len(train_samples),
        "validation_count": len(validation_samples),
    }
    with (fold_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(fold_summary, handle, ensure_ascii=False, indent=2)
    return validation_names, validation_predictions, validation_targets, test_names, test_predictions, fold_summary


def train_full_model(
    train_samples: list[Sample],
    test_paths: list[Path],
    args: argparse.Namespace,
    device: torch.device,
    model_dir: Path,
    geometry_cache: dict[str, np.ndarray],
):
    """Refit one variant on every labelled frame after forward-CV selection."""
    model_dir.mkdir(parents=True, exist_ok=True)
    train_transform, eval_transform = make_transforms()
    target_values = np.asarray([sample.target for sample in train_samples], dtype=np.float32)
    target_mean = float(target_values.mean())
    target_std = float(target_values.std())
    if target_std < 1e-6:
        raise ValueError("Training targets have zero variance.")
    geometry_values = np.vstack([geometry_cache[sample.name] for sample in train_samples])
    geometry_mean = geometry_values.mean(axis=0)
    geometry_std = geometry_values.std(axis=0)
    geometry_std[geometry_std < 1e-6] = 1.0

    train_loader = DataLoader(
        DepthDataset(train_samples, train_transform, args.crop, geometry_cache, geometry_mean, geometry_std),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        TestDataset(test_paths, eval_transform, args.crop, geometry_cache, geometry_mean, geometry_std),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = build_model(
        pretrained=not args.no_pretrained,
        geometry_dim=geometry_values.shape[1],
        use_geometry=not args.cnn_only,
    ).to(device)
    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    loss_fn = nn.SmoothL1Loss(beta=0.5)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        freeze_batch_norm(model)
        batch_losses = []
        for images, targets, geometry, _ in train_loader:
            normalized_targets = (targets.to(device) - target_mean) / target_std
            optimizer.zero_grad(set_to_none=True)
            prediction = model(images.to(device), geometry.to(device)).squeeze(1)
            loss = loss_fn(prediction, normalized_targets)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))
        train_loss = float(np.mean(batch_losses))
        history.append({"epoch": epoch, "train_loss": train_loss})
        print(f"full_model epoch {epoch:03d}: train_loss={train_loss:.4f}")

    checkpoint_path = model_dir / "full_model.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "target_mean": target_mean,
            "target_std": target_std,
            "geometry_mean": geometry_mean.tolist(),
            "geometry_std": geometry_std.tolist(),
            "crop": tuple(args.crop),
            "epochs": args.epochs,
        },
        checkpoint_path,
    )
    with (model_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, ensure_ascii=False, indent=2)
    test_names, test_predictions = predict_test(model, test_loader, target_mean, target_std, device)
    summary = {"epochs": args.epochs, "training_count": len(train_samples)}
    with (model_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return test_names, test_predictions, summary


def write_submission(output_path: Path, names: Iterable[str], predictions: np.ndarray) -> None:
    names = list(names)
    predictions = np.asarray(predictions, dtype=float)
    if len(names) != len(predictions) or not np.isfinite(predictions).all():
        raise ValueError("Submission contains mismatched or non-finite predictions.")
    output_path.write_text(
        "".join(f"{name} {max(0.0, prediction):.6f}\n" for name, prediction in zip(names, predictions)),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.temporal_gap < 0:
        raise ValueError("--temporal_gap must be zero or greater.")
    set_seed(args.seed)
    device = choose_device(args.device)
    samples = read_training_samples(args.train_dir)
    test_paths = read_test_paths(args.test_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps({key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, indent=2),
        encoding="utf-8",
    )
    targets = np.asarray([sample.target for sample in samples], dtype=float)
    print(f"Device: {device}; labelled images: {len(samples)}; test images: {len(test_paths)}")
    print(f"Target range: {targets.min():.4f}–{targets.max():.4f} mm")
    print(f"Validation split: {args.split_strategy}; temporal gap: {args.temporal_gap} frame(s)")
    all_paths = [sample.path for sample in samples] + test_paths
    if args.cnn_only:
        geometry_cache = {path.name: np.zeros(1, dtype=np.float32) for path in all_paths}
        geometry_columns = ("cnn_only_placeholder",)
        print("Model: ResNet-18 baseline without geometry features")
    else:
        print("Extracting needle-axis, hub and skin-contact geometry features...")
        geometry_cache = make_geometry_cache(all_paths, tuple(args.crop), geometry_mode=args.geometry_mode)
        geometry_columns = {
            "legacy": LEGACY_GEOMETRY_COLUMNS,
            "physical_lite": PHYSICAL_LITE_COLUMNS,
            "physical": GEOMETRY_COLUMNS,
        }[args.geometry_mode]
        print(
            f"Model: ResNet-18 fused with {len(geometry_columns)} {args.geometry_mode} geometry features"
        )
    with (args.output_dir / "geometry_features.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("name",) + tuple(geometry_columns))
        for path in all_paths:
            writer.writerow((path.name,) + tuple(float(value) for value in geometry_cache[path.name]))

    oof_predictions = np.full(len(samples), np.nan, dtype=float)
    oof_folds = np.full(len(samples), -1, dtype=int)
    fold_summaries = []
    averaged_test_predictions = np.zeros(len(test_paths), dtype=float)
    expected_test_names = [path.name for path in test_paths]

    if args.mode == "full":
        print(f"Refitting one model on all {len(samples)} labelled frames for {args.epochs} epochs")
        test_names, test_predictions, summary = train_full_model(
            samples,
            test_paths,
            args,
            device,
            args.output_dir / "full_model",
            geometry_cache,
        )
        if test_names != expected_test_names:
            raise RuntimeError("Test image order changed during full-model prediction.")
        metrics = {
            "model": (
                f"resnet18_{args.geometry_mode}_geometry_fusion" if not args.cnn_only else "resnet18_cnn_only"
            ),
            "mode": "full",
            "geometry_columns": geometry_columns,
            "training_count": len(samples),
            "full_model": summary,
        }
        (args.output_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_submission(args.output_dir / "submission.txt", expected_test_names, test_predictions)
        print(f"Submission: {args.output_dir / 'submission.txt'}")
        return

    if args.mode == "holdout":
        train_indices, validation_indices = make_holdout(
            targets, args.val_ratio, args.seed, args.split_strategy
        )
        folds_to_run = [(train_indices, validation_indices, np.empty(0, dtype=np.int64))]
    else:
        if args.split_strategy == "temporal_purged":
            validation_folds = temporal_block_folds(len(samples), args.folds)
            folds_to_run = []
            all_indices = np.arange(len(samples))
            for validation_indices in validation_folds:
                block_start = int(validation_indices.min())
                block_end = int(validation_indices.max())
                excluded_start = max(0, block_start - args.temporal_gap)
                excluded_end = min(len(samples) - 1, block_end + args.temporal_gap)
                excluded_indices = np.arange(excluded_start, excluded_end + 1, dtype=np.int64)
                train_indices = np.setdiff1d(all_indices, excluded_indices)
                purged_indices = np.setdiff1d(excluded_indices, validation_indices)
                if len(train_indices) < 5:
                    raise ValueError("Temporal gap leaves fewer than five images for training.")
                folds_to_run.append((train_indices, validation_indices, purged_indices))
        elif args.split_strategy == "temporal_forward":
            validation_folds = temporal_forward_folds(len(samples), args.folds, args.forward_min_train)
            folds_to_run = []
            for validation_indices in validation_folds:
                block_start = int(validation_indices.min())
                train_end = max(0, block_start - args.temporal_gap)
                train_indices = np.arange(train_end, dtype=np.int64)
                purged_indices = np.arange(train_end, block_start, dtype=np.int64)
                if len(train_indices) < 5:
                    raise ValueError("Temporal forward split leaves fewer than five images for training.")
                folds_to_run.append((train_indices, validation_indices, purged_indices))
        else:
            validation_folds = stratified_folds(targets, args.folds, args.seed)
            folds_to_run = [
                (np.setdiff1d(np.arange(len(samples)), validation_indices), validation_indices, np.empty(0, dtype=np.int64))
                for validation_indices in validation_folds
            ]

    for fold_number, (train_indices, validation_indices, purged_indices) in enumerate(folds_to_run, start=1):
        print(f"\nFold {fold_number}/{len(folds_to_run)}")
        train_samples = [samples[index] for index in train_indices]
        validation_samples = [samples[index] for index in validation_indices]
        print(
            f"Validation block: {validation_samples[0].name}–{validation_samples[-1].name}; "
            f"train={len(train_samples)}, purged={len(purged_indices)}"
        )
        result = train_one_fold(
            train_samples,
            validation_samples,
            test_paths,
            args,
            device,
            args.output_dir / f"fold_{fold_number}",
            geometry_cache,
        )
        validation_names, validation_predictions, validation_targets, test_names, test_predictions, summary = result
        if test_names != expected_test_names:
            raise RuntimeError("Test image order changed between folds.")
        name_to_index = {sample.name: index for index, sample in enumerate(samples)}
        for name, prediction in zip(validation_names, validation_predictions):
            index = name_to_index[name]
            oof_predictions[index] = prediction
            oof_folds[index] = fold_number
        averaged_test_predictions += test_predictions / len(folds_to_run)
        summary["fold"] = fold_number
        summary["validation_name_range"] = [validation_samples[0].name, validation_samples[-1].name]
        summary["training_count"] = len(train_samples)
        summary["purged_count"] = len(purged_indices)
        fold_summaries.append(summary)

    observed = ~np.isnan(oof_predictions)
    if not observed.any():
        raise RuntimeError("No validation images received an OOF prediction.")
    if args.mode == "cv" and args.split_strategy != "temporal_forward" and not observed.all():
        missing = [samples[index].name for index in np.flatnonzero(~observed)]
        raise RuntimeError(f"Some images did not receive an OOF prediction: {missing[:5]}")
    oof_mae = float(np.mean(np.abs(oof_predictions[observed] - targets[observed])))
    with (args.output_dir / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("name", "target_mm", "prediction_mm", "absolute_error_mm", "fold"))
        for sample, prediction, fold in zip(samples, oof_predictions, oof_folds):
            if not np.isfinite(prediction):
                continue
            error = abs(sample.target - prediction)
            writer.writerow((sample.name, f"{sample.target:.6f}", f"{prediction:.6f}", f"{error:.6f}", fold))
    metrics = {
        "model": (
            f"resnet18_{args.geometry_mode}_geometry_fusion" if not args.cnn_only else "resnet18_cnn_only"
        ),
        "geometry_columns": geometry_columns,
        "split_strategy": args.split_strategy,
        "temporal_gap": args.temporal_gap if args.split_strategy in {"temporal_purged", "temporal_forward"} else 0,
        "forward_min_train": args.forward_min_train if args.split_strategy == "temporal_forward" else None,
        "oof_mae_mm": oof_mae,
        "oof_count": int(observed.sum()),
        "folds": fold_summaries,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    write_submission(args.output_dir / "submission.txt", expected_test_names, averaged_test_predictions)
    print(f"\nValidation MAE: {oof_mae:.4f} mm")
    print(f"Submission: {args.output_dir / 'submission.txt'}")


if __name__ == "__main__":
    main()
