"""Build a point-in-time feature set and a submission for the course challenge.

Every feature is calculated using data at or before each row's reference_time.
In particular, history targets are only exposed after their batch end_time.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_SEED = 20260915
TARGETS = ["target_output", "target_duration"]


def read_inputs(data_dir: Path):
    train = pd.read_csv(data_dir / "samples_train.csv", parse_dates=["reference_time"])
    test = pd.read_csv(data_dir / "samples_test.csv", parse_dates=["reference_time"])
    process = pd.read_csv(data_dir / "process_hourly.csv", parse_dates=["timestamp"])
    events = pd.read_csv(data_dir / "event_records.csv", parse_dates=["event_time"])
    history = pd.read_csv(
        data_dir / "history.csv", parse_dates=["reference_time", "end_time"]
    )
    return train, test, process, events, history


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    ref = result["reference_time"]
    hour = ref.dt.hour + ref.dt.minute / 60.0
    weekday = ref.dt.dayofweek
    result["line_l2"] = (result["line_id"] == "L2").astype(float)
    result["elapsed_days"] = (ref - pd.Timestamp("2024-03-01")).dt.total_seconds() / 86400.0
    result["hour"] = hour
    result["weekday"] = weekday
    result["day_of_month"] = ref.dt.day
    result["month"] = ref.dt.month
    result["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    result["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    result["weekday_sin"] = np.sin(2 * np.pi * weekday / 7.0)
    result["weekday_cos"] = np.cos(2 * np.pi * weekday / 7.0)
    result["batch_number"] = pd.to_numeric(result["batch_id"].str.extract(r"(\d+)")[0])
    return result


def process_features(process: pd.DataFrame) -> pd.DataFrame:
    process = process.sort_values("timestamp").copy()
    process_columns = [column for column in process.columns if column != "timestamp"]
    indexed = process.set_index("timestamp")
    additions = []
    for hours in (6, 24, 72):
        stats = indexed[process_columns].rolling(
            f"{hours}h", min_periods=2, closed="both"
        ).agg(["mean", "std", "min", "max"])
        stats.columns = [f"process_{hours}h_{name}_{stat}" for name, stat in stats.columns]
        additions.append(stats)
    return pd.concat([indexed, *additions], axis=1).reset_index()


def event_window_features(base: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Add latest event, its age, and causal event-window summaries."""
    events = events.sort_values("event_time").copy()
    event_columns = [column for column in events.columns if column != "event_time"]
    latest = events.copy()
    latest["previous_event_time"] = latest["event_time"].shift(1)
    for column in event_columns:
        latest[f"event_delta_{column}"] = latest[column].diff()

    result = pd.merge_asof(
        base,
        latest,
        left_on="reference_time",
        right_on="event_time",
        direction="backward",
    )
    result["event_age_minutes"] = (
        result["reference_time"] - result["event_time"]
    ).dt.total_seconds() / 60.0
    result["event_gap_minutes"] = (
        result["event_time"] - result["previous_event_time"]
    ).dt.total_seconds() / 60.0
    result = result.drop(columns=["event_time", "previous_event_time"])

    event_times = events["event_time"].to_numpy(dtype="datetime64[ns]")
    event_values = events[event_columns].to_numpy(dtype=float)
    cumulative = np.vstack([np.zeros((1, len(event_columns))), np.cumsum(event_values, axis=0)])
    cumulative_sq = np.vstack(
        [np.zeros((1, len(event_columns))), np.cumsum(event_values**2, axis=0)]
    )
    refs = result["reference_time"].to_numpy(dtype="datetime64[ns]")
    extra = {}
    for hours in (3, 12, 24, 72):
        right = np.searchsorted(event_times, refs, side="right")
        left = np.searchsorted(event_times, refs - np.timedelta64(hours, "h"), side="left")
        count = right - left
        extra[f"event_{hours}h_count"] = count.astype(float)
        sums = cumulative[right] - cumulative[left]
        sums_sq = cumulative_sq[right] - cumulative_sq[left]
        means = np.divide(
            sums,
            count[:, None],
            out=np.full_like(sums, np.nan),
            where=count[:, None] > 0,
        )
        variances = np.divide(
            sums_sq,
            count[:, None],
            out=np.full_like(sums_sq, np.nan),
            where=count[:, None] > 0,
        ) - means**2
        stds = np.sqrt(np.maximum(variances, 0.0))
        for index, column in enumerate(event_columns):
            extra[f"event_{hours}h_{column}_mean"] = means[:, index]
            extra[f"event_{hours}h_{column}_std"] = stds[:, index]
    return pd.concat([result, pd.DataFrame(extra, index=result.index)], axis=1)


def history_features(base: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Join only batches that had ended by each sample's reference_time."""
    history = history.sort_values(["line_id", "end_time"]).copy()
    history["completed_batch_count"] = history.groupby("line_id").cumcount() + 1
    feature_columns = ["line_id", "end_time", "completed_batch_count"]
    for target in TARGETS:
        history[f"history_last_{target}"] = history[target]
        feature_columns.append(f"history_last_{target}")
        for count in (3, 10, 30):
            grouped = history.groupby("line_id")[target]
            mean_name = f"history_{target}_mean_{count}"
            std_name = f"history_{target}_std_{count}"
            history[mean_name] = grouped.transform(
                lambda values: values.rolling(count, min_periods=1).mean()
            )
            history[std_name] = grouped.transform(
                lambda values: values.rolling(count, min_periods=2).std()
            )
            feature_columns.extend([mean_name, std_name])

    joined_parts = []
    for line in sorted(base["line_id"].unique()):
        left = base.loc[base["line_id"] == line].sort_values("reference_time")
        right = history.loc[history["line_id"] == line, feature_columns].sort_values("end_time")
        joined = pd.merge_asof(
            left,
            right,
            left_on="reference_time",
            right_on="end_time",
            direction="backward",
        )
        joined["history_age_minutes"] = (
            joined["reference_time"] - joined["end_time"]
        ).dt.total_seconds() / 60.0
        joined_parts.append(joined.drop(columns=["line_id_y", "end_time"]))
    result = pd.concat(joined_parts, axis=0, ignore_index=True)
    return result.rename(columns={"line_id_x": "line_id"})


def build_features(
    samples: pd.DataFrame,
    process: pd.DataFrame,
    events: pd.DataFrame,
    history: pd.DataFrame,
) -> pd.DataFrame:
    """Return numeric, point-in-time features in the original sample order."""
    base = samples[["sample_id", "batch_id", "line_id", "reference_time"]].copy()
    base["_row_order"] = np.arange(len(base))
    base = add_calendar_features(base).sort_values("reference_time")
    base = pd.merge_asof(
        base,
        process_features(process),
        left_on="reference_time",
        right_on="timestamp",
        direction="backward",
    ).drop(columns="timestamp")
    base = event_window_features(base, events)
    base = history_features(base, history)
    identifiers = {"sample_id", "batch_id", "line_id", "reference_time", "_row_order"}
    feature_columns = [column for column in base.columns if column not in identifiers]
    features = base.sort_values("_row_order")[feature_columns].copy()
    return features.replace([np.inf, -np.inf], np.nan)


@dataclass
class TreeNode:
    prediction: np.ndarray
    feature: int = -1
    threshold: float = 0.0
    left: int = -1
    right: int = -1


class RandomSplitForest:
    """Small dependency-free Extra-Trees style multi-output regression forest."""

    def __init__(
        self,
        n_trees: int = 48,
        max_depth: int = 8,
        min_leaf: int = 12,
        max_features: int = 16,
        split_candidates: int = 2,
        recent_half_life_days: float = 90.0,
        seed: int = RANDOM_SEED,
    ):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.max_features = max_features
        self.split_candidates = split_candidates
        self.recent_half_life_days = recent_half_life_days
        self.seed = seed
        self.trees: list[list[TreeNode]] = []

    def fit(self, features: np.ndarray, targets: np.ndarray, elapsed_days: np.ndarray):
        self.feature_medians = np.nanmedian(features, axis=0)
        values = np.where(np.isnan(features), self.feature_medians, features)
        self.target_scale = np.maximum(targets.mean(axis=0), 1.0)
        scaled_targets = targets / self.target_scale
        age = elapsed_days - np.nanmax(elapsed_days)
        weights = np.exp(np.log(0.5) * (-age) / self.recent_half_life_days)
        weights = weights / weights.sum()
        rng = np.random.default_rng(self.seed)
        self.trees = []
        n_rows, n_features = values.shape

        for tree_number in range(self.n_trees):
            # Weighted bootstrap emphasizes recent operating conditions without using the future.
            root_rows = rng.choice(n_rows, size=n_rows, replace=True, p=weights)
            nodes: list[TreeNode] = []

            def grow(rows: np.ndarray, depth: int) -> int:
                y = scaled_targets[rows]
                node_index = len(nodes)
                nodes.append(TreeNode(prediction=y.mean(axis=0)))
                if depth >= self.max_depth or len(rows) < 2 * self.min_leaf:
                    return node_index
                if np.all(np.var(y, axis=0) < 1e-12):
                    return node_index

                selected_features = rng.choice(
                    n_features, size=min(self.max_features, n_features), replace=False
                )
                best_loss = np.inf
                best_feature = -1
                best_threshold = 0.0
                best_mask = None
                for feature in selected_features:
                    column = values[rows, feature]
                    low, high = np.quantile(column, [0.05, 0.95])
                    if not np.isfinite(low) or high <= low:
                        continue
                    thresholds = rng.uniform(low, high, size=self.split_candidates)
                    for threshold in thresholds:
                        mask = column <= threshold
                        left_count = int(mask.sum())
                        right_count = len(rows) - left_count
                        if left_count < self.min_leaf or right_count < self.min_leaf:
                            continue
                        left_y = y[mask]
                        right_y = y[~mask]
                        left_loss = ((left_y - left_y.mean(axis=0)) ** 2).sum()
                        right_loss = ((right_y - right_y.mean(axis=0)) ** 2).sum()
                        loss = left_loss + right_loss
                        if loss < best_loss:
                            best_loss = loss
                            best_feature = int(feature)
                            best_threshold = float(threshold)
                            best_mask = mask
                if best_mask is None:
                    return node_index
                left_index = grow(rows[best_mask], depth + 1)
                right_index = grow(rows[~best_mask], depth + 1)
                nodes[node_index].feature = best_feature
                nodes[node_index].threshold = best_threshold
                nodes[node_index].left = left_index
                nodes[node_index].right = right_index
                return node_index

            grow(root_rows, 0)
            self.trees.append(nodes)
            if (tree_number + 1) % 30 == 0:
                print(f"  fitted {tree_number + 1}/{self.n_trees} trees")
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        values = np.where(np.isnan(features), self.feature_medians, features)
        prediction = np.zeros((len(values), len(self.target_scale)))
        for nodes in self.trees:
            for row_number, row in enumerate(values):
                node_number = 0
                while nodes[node_number].feature >= 0:
                    node = nodes[node_number]
                    node_number = node.left if row[node.feature] <= node.threshold else node.right
                prediction[row_number] += nodes[node_number].prediction
        return prediction / len(self.trees) * self.target_scale


def ridge_predict(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    predict_features: np.ndarray,
    alpha: float = 120.0,
) -> np.ndarray:
    medians = np.nanmedian(train_features, axis=0)
    train_values = np.where(np.isnan(train_features), medians, train_features)
    predict_values = np.where(np.isnan(predict_features), medians, predict_features)
    mean = train_values.mean(axis=0)
    scale = train_values.std(axis=0)
    scale[scale < 1e-12] = 1.0
    train_values = (train_values - mean) / scale
    predict_values = (predict_values - mean) / scale
    train_values = np.column_stack([np.ones(len(train_values)), train_values])
    predict_values = np.column_stack([np.ones(len(predict_values)), predict_values])
    penalty = np.eye(train_values.shape[1]) * alpha
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(
        train_values.T @ train_values + penalty, train_values.T @ train_targets
    )
    return predict_values @ coefficients


def wmape(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    return np.abs(predicted - actual).sum(axis=0) / actual.sum(axis=0)


def validate(features: pd.DataFrame, train: pd.DataFrame):
    """One true future holdout: train through August, validate September--October."""
    cutoff = pd.Timestamp("2024-09-01")
    mask = (train["reference_time"] < cutoff).to_numpy()
    x = features.to_numpy(dtype=float)
    y = train[TARGETS].to_numpy(dtype=float)
    elapsed = features["elapsed_days"].to_numpy(dtype=float)

    forest = RandomSplitForest(n_trees=24, seed=RANDOM_SEED).fit(x[mask], y[mask], elapsed[mask])
    forest_prediction = forest.predict(x[~mask])
    ridge_prediction = ridge_predict(x[mask], y[mask], x[~mask])
    blend_prediction = 0.75 * forest_prediction + 0.25 * ridge_prediction
    for name, prediction in [
        ("forest", forest_prediction),
        ("ridge", ridge_prediction),
        ("blend", blend_prediction),
    ]:
        errors = wmape(y[~mask], prediction)
        score = max(0.0, 100.0 * (1.0 - errors.mean()))
        print(
            f"validation {name:6s}: WMAPE output={errors[0]:.4f}, "
            f"duration={errors[1]:.4f}, score={score:.2f}"
        )
    return blend_prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result.csv"))
    arguments = parser.parse_args()

    train, test, process, events, history = read_inputs(arguments.data_dir)
    all_samples = pd.concat(
        [train.drop(columns=TARGETS), test], axis=0, ignore_index=True
    )
    print("Building point-in-time features...")
    all_features = build_features(all_samples, process, events, history)
    train_features = all_features.iloc[: len(train)].reset_index(drop=True)
    test_features = all_features.iloc[len(train) :].reset_index(drop=True)
    print(f"Feature matrix: {train_features.shape[0]} training rows x {train_features.shape[1]} features")

    validate(train_features, train)

    print("Fitting final forest...")
    x_train = train_features.to_numpy(dtype=float)
    x_test = test_features.to_numpy(dtype=float)
    y_train = train[TARGETS].to_numpy(dtype=float)
    elapsed = train_features["elapsed_days"].to_numpy(dtype=float)
    forest = RandomSplitForest(n_trees=48, seed=RANDOM_SEED + 1).fit(x_train, y_train, elapsed)
    forest_prediction = forest.predict(x_test)
    ridge_prediction = ridge_predict(x_train, y_train, x_test)
    prediction = 0.75 * forest_prediction + 0.25 * ridge_prediction
    # Both targets are physically non-negative. Bounds suppress implausible extrapolation only.
    lower = np.quantile(y_train, 0.005, axis=0)
    upper = np.quantile(y_train, 0.995, axis=0)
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
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(arguments.output, index=False, encoding="utf-8", float_format="%.3f")
    print(f"Wrote {len(submission)} rows to {arguments.output}")
    print(submission.describe().loc[["min", "mean", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
