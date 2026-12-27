"""Leakage-safe sequence LSTM benchmark for the industrial forecasting task.

For each batch, the model reads the preceding hourly process sequence and a
compact set of causal calendar/event/history features.  It jointly predicts
output and duration, while all validation folds keep their chronological
information boundary.  This is an experimental neural baseline; compare its
rolling score with result_features.csv before considering submission.
"""

from __future__ import annotations

import argparse
import random
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:  # pragma: no cover - depends on the Ubuntu environment
    raise SystemExit(
        "PyTorch is required for the LSTM experiment. Install it with: "
        "python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu"
    ) from exc

from feature_ablation import enhanced_feature_bundles
from train_competitive import add_competition_features, build_folds, wmape
from train_submission import TARGETS, build_features, read_inputs


SEED = 20260915


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_process_sequences(
    samples: pd.DataFrame, process: pd.DataFrame, sequence_hours: int
) -> tuple[np.ndarray, np.ndarray]:
    """Create right-aligned, past-only hourly sequences for each reference time."""
    ordered = process.sort_values("timestamp")
    process_columns = [column for column in ordered.columns if column != "timestamp"]
    timestamps = ordered["timestamp"].to_numpy(dtype="datetime64[ns]")
    process_values = ordered[process_columns].to_numpy(dtype=np.float32)
    sequence = np.full((len(samples), sequence_hours, len(process_columns)), np.nan, dtype=np.float32)
    lengths = np.zeros(len(samples), dtype=np.int64)
    references = samples["reference_time"].to_numpy(dtype="datetime64[ns]")
    for row_number, reference_time in enumerate(references):
        right = int(np.searchsorted(timestamps, reference_time, side="right"))
        length = min(sequence_hours, right)
        if length == 0:
            raise ValueError(f"No process observation exists at or before sample row {row_number}.")
        sequence[row_number, :length] = process_values[right - length : right]
        lengths[row_number] = length
    return sequence, lengths


def select_static_columns(features: pd.DataFrame) -> list[str]:
    """Use bounded calendar plus causal event/history state.

    Do not feed raw elapsed time or cumulative batch counters to the neural
    branch.  The test month is entirely later than training, so those features
    force an unconstrained neural extrapolation that a chronological
    validation split cannot safely justify.
    """
    calendar = [
        "line_l2",
        "hour",
        "weekday",
        "day_of_month",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
    ]
    dynamic = [
        column
        for column in features.columns
        if column.startswith("event_") or column.startswith("history_")
    ]
    columns = list(dict.fromkeys(calendar + dynamic))
    missing = [column for column in columns if column not in features.columns]
    if missing:
        raise ValueError(f"Expected static features are missing: {missing}")
    return columns


@dataclass
class FoldScaler:
    sequence_median: np.ndarray
    sequence_mean: np.ndarray
    sequence_std: np.ndarray
    static_median: np.ndarray
    static_lower: np.ndarray
    static_upper: np.ndarray
    static_mean: np.ndarray
    static_std: np.ndarray
    target_scale: np.ndarray

    @classmethod
    def fit(
        cls,
        sequence: np.ndarray,
        lengths: np.ndarray,
        static: np.ndarray,
        targets: np.ndarray,
    ) -> "FoldScaler":
        step_mask = np.arange(sequence.shape[1])[None, :] < lengths[:, None]
        observed_sequence = sequence[step_mask]
        sequence_median = np.nanmedian(observed_sequence, axis=0)
        sequence_filled = np.where(np.isnan(observed_sequence), sequence_median, observed_sequence)
        sequence_mean = sequence_filled.mean(axis=0)
        sequence_std = sequence_filled.std(axis=0)
        sequence_std[sequence_std < 1e-6] = 1.0

        # Neural layers extrapolate beyond the training range.  Limit static
        # covariates to robust training-only bounds before scaling; this is
        # particularly important for event/history aggregates in a future
        # test month.  Bounds are recomputed within each chronological fold.
        static_lower = np.nanquantile(static, 0.01, axis=0)
        static_upper = np.nanquantile(static, 0.99, axis=0)
        static_limited = np.clip(static, static_lower, static_upper)
        static_median = np.nanmedian(static_limited, axis=0)
        static_filled = np.where(np.isnan(static_limited), static_median, static_limited)
        static_mean = static_filled.mean(axis=0)
        static_std = static_filled.std(axis=0)
        static_std[static_std < 1e-6] = 1.0
        target_scale = targets.mean(axis=0)
        target_scale[target_scale < 1e-6] = 1.0
        return cls(
            sequence_median.astype(np.float32),
            sequence_mean.astype(np.float32),
            sequence_std.astype(np.float32),
            static_median.astype(np.float32),
            static_lower.astype(np.float32),
            static_upper.astype(np.float32),
            static_mean.astype(np.float32),
            static_std.astype(np.float32),
            target_scale.astype(np.float32),
        )

    def transform_inputs(self, sequence: np.ndarray, static: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sequence_filled = np.where(np.isnan(sequence), self.sequence_median, sequence)
        sequence_scaled = (sequence_filled - self.sequence_mean) / self.sequence_std
        static_limited = np.clip(static, self.static_lower, self.static_upper)
        static_filled = np.where(np.isnan(static_limited), self.static_median, static_limited)
        static_scaled = (static_filled - self.static_mean) / self.static_std
        # A final cap prevents a near-constant training feature from producing
        # an arbitrarily large activation because of numerical scaling.
        static_scaled = np.clip(static_scaled, -5.0, 5.0)
        return sequence_scaled.astype(np.float32), static_scaled.astype(np.float32)


class ProcessLSTM(nn.Module):
    def __init__(self, sequence_features: int, static_features: int, hidden_size: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=sequence_features,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.static_network = nn.Sequential(
            nn.Linear(static_features, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size + 32, 48),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(48, 2),
        )

    def forward(
        self, sequence: torch.Tensor, lengths: torch.Tensor, static: torch.Tensor
    ) -> torch.Tensor:
        packed = pack_padded_sequence(
            sequence, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        return self.head(torch.cat([hidden[-1], self.static_network(static)], dim=1))


def make_loader(
    sequence: np.ndarray,
    lengths: np.ndarray,
    static: np.ndarray,
    targets: np.ndarray | None,
    sample_weights: np.ndarray | None,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    tensors: list[torch.Tensor] = [
        torch.from_numpy(sequence),
        torch.from_numpy(lengths.astype(np.int64)),
        torch.from_numpy(static),
    ]
    if targets is not None:
        tensors.append(torch.from_numpy(targets.astype(np.float32)))
    if sample_weights is not None:
        tensors.append(torch.from_numpy(sample_weights.astype(np.float32)))
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.no_grad():
        for sequence, lengths, static, *_ in loader:
            prediction = model(sequence.to(device), lengths.to(device), static.to(device))
            predictions.append(prediction.cpu().numpy())
    return np.vstack(predictions)


def fit_model(
    train_sequence: np.ndarray,
    train_lengths: np.ndarray,
    train_static: np.ndarray,
    train_targets: np.ndarray,
    train_time: pd.Series,
    valid_sequence: np.ndarray,
    valid_lengths: np.ndarray,
    valid_static: np.ndarray,
    valid_targets: np.ndarray,
    *,
    hidden_size: int,
    dropout: float,
    epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, int]:
    """Fit one chronological fold and return raw-scale validation predictions."""
    set_seed(seed)
    scaler = FoldScaler.fit(train_sequence, train_lengths, train_static, train_targets)
    train_sequence, train_static = scaler.transform_inputs(train_sequence, train_static)
    valid_sequence, valid_static = scaler.transform_inputs(valid_sequence, valid_static)
    normalized_train_targets = train_targets / scaler.target_scale
    normalized_valid_targets = valid_targets / scaler.target_scale
    age_days = (train_time - train_time.max()).dt.total_seconds().to_numpy() / 86400.0
    sample_weights = np.exp(np.log(0.5) * (-age_days) / 60.0).astype(np.float32)

    train_loader = make_loader(
        train_sequence,
        train_lengths,
        train_static,
        normalized_train_targets,
        sample_weights,
        batch_size,
        True,
    )
    valid_loader = make_loader(
        valid_sequence,
        valid_lengths,
        valid_static,
        normalized_valid_targets,
        None,
        batch_size,
        False,
    )
    model = ProcessLSTM(
        train_sequence.shape[2], train_static.shape[1], hidden_size, dropout
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    best_loss = np.inf
    best_epoch = 1
    best_state = None
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for sequence, lengths, static, targets, weights in train_loader:
            optimizer.zero_grad()
            prediction = model(sequence.to(device), lengths.to(device), static.to(device))
            absolute_error = torch.abs(prediction - targets.to(device)).mean(dim=1)
            loss = (absolute_error * weights.to(device)).sum() / weights.to(device).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        valid_prediction = predict_loader(model, valid_loader, device)
        valid_loss = float(np.abs(valid_prediction - normalized_valid_targets).mean())
        if valid_loss < best_loss - 1e-5:
            best_loss = valid_loss
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError("LSTM training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    return predict_loader(model, valid_loader, device) * scaler.target_scale, best_epoch


def fit_full_model(
    train_sequence: np.ndarray,
    train_lengths: np.ndarray,
    train_static: np.ndarray,
    train_targets: np.ndarray,
    train_time: pd.Series,
    test_sequence: np.ndarray,
    test_lengths: np.ndarray,
    test_static: np.ndarray,
    *,
    hidden_size: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    """Fit a fixed-epoch final model using all labeled data."""
    set_seed(seed)
    scaler = FoldScaler.fit(train_sequence, train_lengths, train_static, train_targets)
    train_sequence, train_static = scaler.transform_inputs(train_sequence, train_static)
    test_sequence, test_static = scaler.transform_inputs(test_sequence, test_static)
    normalized_targets = train_targets / scaler.target_scale
    age_days = (train_time - train_time.max()).dt.total_seconds().to_numpy() / 86400.0
    sample_weights = np.exp(np.log(0.5) * (-age_days) / 60.0).astype(np.float32)
    train_loader = make_loader(
        train_sequence,
        train_lengths,
        train_static,
        normalized_targets,
        sample_weights,
        batch_size,
        True,
    )
    test_loader = make_loader(
        test_sequence, test_lengths, test_static, None, None, batch_size, False
    )
    model = ProcessLSTM(
        train_sequence.shape[2], train_static.shape[1], hidden_size, dropout
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        for sequence, lengths, static, targets, weights in train_loader:
            optimizer.zero_grad()
            prediction = model(sequence.to(device), lengths.to(device), static.to(device))
            absolute_error = torch.abs(prediction - targets.to(device)).mean(dim=1)
            loss = (absolute_error * weights.to(device)).sum() / weights.to(device).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
    return predict_loader(model, test_loader, device) * scaler.target_scale


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("result_lstm.csv"))
    parser.add_argument("--summary", type=Path, default=Path("lstm_summary.csv"))
    parser.add_argument("--sequence-hours", type=int, default=72)
    parser.add_argument("--hidden-size", type=int, default=48)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.sequence_hours < 6:
        raise ValueError("--sequence-hours must be at least 6.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    train, test, process, events, history = read_inputs(args.data_dir)
    all_samples = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    print("Building causal static features and process sequences...")
    base_features = add_competition_features(build_features(all_samples, process, events, history))
    all_features = enhanced_feature_bundles(base_features)["history_dynamics"]
    static_columns = select_static_columns(all_features)
    sequence, lengths = build_process_sequences(all_samples, process, args.sequence_hours)
    static = all_features[static_columns].to_numpy(dtype=np.float32)
    train_size = len(train)
    train_sequence, test_sequence = sequence[:train_size], sequence[train_size:]
    train_lengths, test_lengths = lengths[:train_size], lengths[train_size:]
    train_static, test_static = static[:train_size], static[train_size:]
    targets = train[TARGETS].to_numpy(dtype=np.float32)
    print(
        f"LSTM inputs: {train_size} training rows, {args.sequence_hours} hourly steps × "
        f"{sequence.shape[2]} process variables, {len(static_columns)} static features"
    )

    oof = np.full_like(targets, np.nan)
    summary_rows = []
    best_epochs = []
    folds = build_folds(train["reference_time"])
    for fold_number, (label, train_index, valid_index) in enumerate(folds, start=1):
        prediction, best_epoch = fit_model(
            train_sequence[train_index],
            train_lengths[train_index],
            train_static[train_index],
            targets[train_index],
            train.loc[train_index, "reference_time"],
            train_sequence[valid_index],
            train_lengths[valid_index],
            train_static[valid_index],
            targets[valid_index],
            hidden_size=args.hidden_size,
            dropout=args.dropout,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            seed=SEED + fold_number * 100,
            device=device,
        )
        oof[valid_index] = prediction
        errors = [wmape(targets[valid_index, index], prediction[:, index]) for index in range(2)]
        best_epochs.append(best_epoch)
        summary_rows.append(
            {
                "month": label,
                "rows": len(valid_index),
                "best_epoch": best_epoch,
                "wmape_output": errors[0],
                "wmape_duration": errors[1],
                "score": max(0.0, 100.0 * (1.0 - np.mean(errors))),
            }
        )
        print(
            f"Fold {fold_number}/{len(folds)} {label}: best_epoch={best_epoch}, "
            f"output={errors[0]:.4f}, duration={errors[1]:.4f}"
        )

    observed = np.isfinite(oof[:, 0])
    errors = [wmape(targets[observed, index], oof[observed, index]) for index in range(2)]
    score = max(0.0, 100.0 * (1.0 - np.mean(errors)))
    # Use the cross-validation early-stopping signal for the final fit.  A
    # fixed lower bound of 20 can be much longer than every rolling fold's
    # optimum on this small data set, which makes the final model overfit.
    final_epochs = max(5, int(np.floor(np.median(best_epochs) + 0.5)))
    print(
        f"LSTM rolling validation: WMAPE output={errors[0]:.4f}, "
        f"duration={errors[1]:.4f}, score={score:.2f}"
    )
    print(f"Final LSTM epochs: {final_epochs}; averaging 3 seeds")
    summary = pd.DataFrame(summary_rows)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, encoding="utf-8", float_format="%.6f")
    print(f"Wrote LSTM validation summary to {args.summary}")

    final_predictions = []
    for seed_offset in (0, 101, 303):
        final_predictions.append(
            fit_full_model(
                train_sequence,
                train_lengths,
                train_static,
                targets,
                train["reference_time"],
                test_sequence,
                test_lengths,
                test_static,
                hidden_size=args.hidden_size,
                dropout=args.dropout,
                epochs=final_epochs,
                batch_size=args.batch_size,
                seed=SEED + 1000 + seed_offset,
                device=device,
            )
        )
    prediction = np.mean(final_predictions, axis=0)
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
