"""Explore image-only regressors for the needle-depth task.

This script keeps the original data intact.  It reports leave-one-out accuracy
on the labelled frames and nearest labelled frames for the test sequence.
"""

from pathlib import Path
import re
from itertools import combinations

import numpy as np
from PIL import Image


ROOT = Path(__file__).parent
ROI = (1000, 420, 1180, 640)
SIZE = (90, 110)


def numeric_stem(path: Path) -> int:
    return int(path.stem)


def read_labels():
    labels = {}
    for line in (ROOT / "train" / "train.txt").read_text(encoding="utf-8").splitlines():
        name, depth = line.split()
        labels[int(Path(name).stem)] = float(depth)
    return labels


def feature(path: Path, roi=ROI, size=SIZE, mode="rgb_grad") -> np.ndarray:
    """RGB detail, greyscale detail and simple spatial differences in the needle ROI."""
    with Image.open(path) as image:
        crop = image.crop(roi).resize(size, Image.Resampling.BILINEAR)
        rgb = np.asarray(crop, dtype=np.float64) / 255.0
    grey = rgb @ np.array([0.299, 0.587, 0.114])
    if mode == "rgb":
        return rgb.ravel()
    if mode == "grey":
        return grey.ravel()
    dx = np.diff(grey, axis=1)
    dy = np.diff(grey, axis=0)
    if mode == "grad":
        return np.concatenate((dx.ravel(), dy.ravel()))
    return np.concatenate((rgb.ravel(), dx.ravel(), dy.ravel()))


def scaled_features(paths, roi=ROI, size=SIZE, mode="rgb_grad"):
    values = np.vstack([feature(path, roi, size, mode) for path in paths])
    center = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale < 0.01] = 0.01
    return (values - center) / scale, center, scale


def distances(query, values):
    return np.mean((values - query) ** 2, axis=1)


def knn_predict(query, train_x, train_y, k=3):
    d = distances(query, train_x)
    nearest = np.argsort(d)[:k]
    weights = 1.0 / np.maximum(d[nearest], 1e-7)
    return float(np.dot(weights, train_y[nearest]) / weights.sum()), nearest, d[nearest]


def loo_mae(values, labels, k):
    norms = np.mean(values * values, axis=1)
    matrix = norms[:, None] + norms[None, :] - 2.0 * (values @ values.T) / values.shape[1]
    matrix = np.maximum(matrix, 0.0)
    np.fill_diagonal(matrix, np.inf)
    predictions = []
    for i in range(len(labels)):
        nearest = np.argsort(matrix[i])[:k]
        weights = 1.0 / np.maximum(matrix[i, nearest], 1e-7)
        prediction = float(np.dot(weights, labels[nearest]) / weights.sum())
        predictions.append(prediction)
    return float(np.mean(np.abs(np.asarray(predictions) - labels))), predictions


def pairwise_distance(values):
    norms = np.mean(values * values, axis=1)
    return np.maximum(
        norms[:, None] + norms[None, :] - 2.0 * (values @ values.T) / values.shape[1],
        0.0,
    )


def kernel_ridge_loo(values, labels, bandwidth, ridge):
    distance = pairwise_distance(values)
    base = np.median(distance[np.triu_indices_from(distance, 1)])
    kernel = np.exp(-distance / (base * bandwidth))
    predictions = []
    for i in range(len(labels)):
        keep = np.arange(len(labels)) != i
        alpha = np.linalg.solve(kernel[np.ix_(keep, keep)] + ridge * np.eye(keep.sum()), labels[keep])
        predictions.append(float(kernel[i, keep] @ alpha))
    return float(np.mean(np.abs(np.asarray(predictions) - labels))), predictions


def kernel_ridge_predict(test_x, train_x, train_y, bandwidth, ridge):
    train_distance = pairwise_distance(train_x)
    base = np.median(train_distance[np.triu_indices_from(train_distance, 1)])
    train_kernel = np.exp(-train_distance / (base * bandwidth))
    alpha = np.linalg.solve(train_kernel + ridge * np.eye(len(train_y)), train_y)
    query_distance = distances(test_x, train_x)
    return float(np.exp(-query_distance / (base * bandwidth)) @ alpha)


def smooth_series(values, window, statistic="mean"):
    """Centered, edge-padded temporal smoothing for contiguous video frames."""
    radius = window // 2
    padded = np.pad(np.asarray(values), (radius, radius), mode="edge")
    chunks = np.lib.stride_tricks.sliding_window_view(padded, window)
    return np.median(chunks, axis=1) if statistic == "median" else np.mean(chunks, axis=1)


def hough_line(path: Path, crop=(1000, 420, 1180, 640)):
    """Find the strongest down-left edge line near the insertion point."""
    with Image.open(path) as image:
        rgb = np.asarray(image.crop(crop).convert("RGB"), dtype=np.float64)
    grey = rgb @ np.array([0.299, 0.587, 0.114])
    gx = np.zeros_like(grey)
    gy = np.zeros_like(grey)
    gx[:, 1:-1] = np.abs(grey[:, 2:] - grey[:, :-2])
    gy[1:-1, :] = np.abs(grey[2:, :] - grey[:-2, :])
    edge = np.maximum(gx, gy)
    yy, xx = np.indices(edge.shape)
    # Exclude the right-side cable and most of the shiny holder.
    mask = (xx < 145) & (yy > 40) & (yy < 190) & (edge > 10)
    x = xx[mask].astype(float)
    y = yy[mask].astype(float)
    weights = edge[mask]
    best = None
    for degree in range(115, 161):
        theta = np.deg2rad(degree)
        normal_x, normal_y = -np.sin(theta), np.cos(theta)
        rho = np.rint(x * normal_x + y * normal_y).astype(int) + 500
        score = np.bincount(rho, weights=weights, minlength=1000)
        index = int(np.argmax(score))
        candidate = float(score[index])
        if best is None or candidate > best[0]:
            best = (candidate, degree, index - 500)
    _, degree, rho = best
    theta = np.deg2rad(degree)
    normal_x, normal_y = -np.sin(theta), np.cos(theta)
    direction_x, direction_y = np.cos(theta), np.sin(theta)
    distance_to_line = np.abs(xx * normal_x + yy * normal_y - rho)
    selected = (distance_to_line < 1.5) & (edge > 10) & (xx < 150) & (yy > 40) & (yy < 200)
    t = xx[selected] * direction_x + yy[selected] * direction_y
    return degree, rho, float(t.min()), float(t.max()), float(t.max() - t.min())


def main():
    label_map = read_labels()
    train_ids = sorted(label_map)
    train_paths = [ROOT / "train" / "images" / f"{identifier}.jpg" for identifier in train_ids]
    train_y = np.asarray([label_map[identifier] for identifier in train_ids])
    configs = [
        ("main", (1000, 420, 1180, 640), (90, 110), "rgb_grad"),
        ("main-small", (1000, 420, 1180, 640), (60, 73), "rgb"),
        ("main-large", (1000, 420, 1180, 640), (120, 147), "rgb"),
        ("focused", (1030, 450, 1160, 600), (90, 105), "rgb_grad"),
        ("needle", (1040, 470, 1145, 585), (100, 110), "rgb_grad"),
        ("wider", (970, 350, 1220, 680), (100, 132), "rgb_grad"),
        ("main-rgb", (1000, 420, 1180, 640), (90, 110), "rgb"),
        ("upper", (1050, 420, 1180, 550), (100, 108), "rgb"),
        ("left-line", (1010, 480, 1125, 610), (100, 113), "rgb"),
        ("skin-line", (1000, 500, 1130, 630), (100, 100), "rgb"),
        ("holder-line", (1020, 440, 1160, 590), (100, 107), "rgb"),
        ("all-needle", (950, 400, 1200, 660), (115, 120), "rgb"),
        ("main-grey", (1000, 420, 1180, 640), (90, 110), "grey"),
        ("main-grad", (1000, 420, 1180, 640), (90, 110), "grad"),
    ]
    scores = []
    for name, roi, size, mode in configs:
        values, _, _ = scaled_features(train_paths, roi, size, mode)
        score = min((loo_mae(values, train_y, k)[0], k) for k in (1, 2, 3, 4, 5, 7, 9))
        scores.append((score[0], name, score[1], roi, size, mode))
        print(f"{name}: best LOO MAE={score[0]:.4f} (k={score[1]})")
    _, name, k, roi, size, mode = min(scores)
    print(f"Selected: {name}, k={k}, ROI={roi}, resize={size}, mode={mode}")
    config_lookup = {item[0]: item[1:] for item in configs}
    k_lookup = {item[1]: item[2] for item in scores}
    ensemble_names = ["main-small", "main-rgb", "all-needle", "wider", "skin-line", "holder-line"]
    loo_predictions = {}
    for candidate_name in ensemble_names:
        candidate_roi, candidate_size, candidate_mode = config_lookup[candidate_name]
        candidate_x, _, _ = scaled_features(train_paths, candidate_roi, candidate_size, candidate_mode)
        loo_predictions[candidate_name] = np.asarray(
            loo_mae(candidate_x, train_y, k_lookup[candidate_name])[1]
        )
    ensemble_scores = []
    for count in range(2, 5):
        for members in combinations(ensemble_names, count):
            estimate = np.mean([loo_predictions[member] for member in members], axis=0)
            ensemble_scores.append((float(np.mean(np.abs(estimate - train_y))), members))
    ensemble_mae, ensemble_members = min(ensemble_scores)
    print(f"Unweighted ensemble LOO MAE={ensemble_mae:.4f} ({', '.join(ensemble_members)})")
    ensemble_loo = np.mean([loo_predictions[member] for member in ensemble_members], axis=0)
    smoothing_scores = [(ensemble_mae, 1, "none")]
    for window in (3, 5, 7):
        for statistic in ("mean", "median"):
            estimate = smooth_series(ensemble_loo, window, statistic)
            smoothing_scores.append((float(np.mean(np.abs(estimate - train_y))), window, statistic))
    print("Temporal LOO:", "; ".join(
        f"{statistic}{window}={score:.4f}" for score, window, statistic in smoothing_scores
    ))
    train_x, center, scale = scaled_features(train_paths, roi, size, mode)

    print("Hough candidates (frame: depth, angle, length):")
    for identifier, path, depth in zip(train_ids[::5], train_paths[::5], train_y[::5]):
        angle, _, _, _, length = hough_line(path)
        print(f"  {identifier}: {depth:.2f}, {angle}°, {length:.1f}px")
    kernel_scores = []
    for bandwidth in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        for ridge in (0.001, 0.01, 0.1, 1.0, 10.0):
            score, _ = kernel_ridge_loo(train_x, train_y, bandwidth, ridge)
            kernel_scores.append((score, bandwidth, ridge))
    kernel_score, bandwidth, ridge = min(kernel_scores)
    print(f"RBF kernel LOO MAE={kernel_score:.4f} (bandwidth={bandwidth}, ridge={ridge})")

    test_paths = sorted((ROOT / "test" / "images").glob("*.jpg"), key=numeric_stem)
    test_raw = np.vstack([feature(path, roi, size, mode) for path in test_paths])
    test_x = (test_raw - center) / scale
    for position in (0, 10, 25, 50, 75, 100, 125, 150, 175, 199):
        prediction, nearest, d = knn_predict(test_x[position], train_x, train_y, k=k)
        kernel_prediction = kernel_ridge_predict(test_x[position], train_x, train_y, bandwidth, ridge)
        matches = ", ".join(
            f"{train_ids[index]}:{train_y[index]:.2f} ({distance:.3f})"
            for index, distance in zip(nearest, d)
        )
        print(f"test {numeric_stem(test_paths[position])}: knn={prediction:.3f}, rbf={kernel_prediction:.3f}; {matches}")

    ensemble_test_predictions = []
    for member in ensemble_members:
        member_roi, member_size, member_mode = config_lookup[member]
        member_train_x, member_center, member_scale = scaled_features(
            train_paths, member_roi, member_size, member_mode
        )
        member_test_raw = np.vstack(
            [feature(path, member_roi, member_size, member_mode) for path in test_paths]
        )
        member_test_x = (member_test_raw - member_center) / member_scale
        member_predictions = [
            knn_predict(row, member_train_x, train_y, k=k_lookup[member])[0]
            for row in member_test_x
        ]
        ensemble_test_predictions.append(member_predictions)
    raw_predictions = np.mean(ensemble_test_predictions, axis=0)
    final_predictions = np.clip(smooth_series(raw_predictions, 3, "mean"), 0.0, 12.0)

    template_names = [line.split()[0] for line in (ROOT / "sample_submission.txt").read_text().splitlines()]
    test_names = [path.name for path in test_paths]
    if template_names != test_names:
        raise ValueError("The submission template names do not match the test-image names.")
    output = ROOT / "submission.txt"
    output.write_text(
        "".join(f"{name} {depth:.6f}\n" for name, depth in zip(test_names, final_predictions)),
        encoding="utf-8",
    )
    print(
        f"Wrote {output.name}: {len(final_predictions)} rows, "
        f"range {final_predictions.min():.3f}–{final_predictions.max():.3f} mm"
    )
    print("Final samples:", ", ".join(
        f"{name}={depth:.3f}" for name, depth in zip(test_names[::25], final_predictions[::25])
    ))


if __name__ == "__main__":
    main()
