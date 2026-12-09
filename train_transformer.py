"""
Train a shared 1D Transformer to predict next-day adjusted-close returns.

Run from the project directory:
    python train_transformer.py
Optional:
    python train_transformer.py --epochs 20 --batch-size 512
"""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


PRICE_COLUMNS = ["Adj Close", "Open", "High", "Low", "Close"]
FEATURE_COLUMNS = [
    "Adj Close_return",
    "Open_return",
    "High_return",
    "Low_return",
    "Close_return",
    "log_volume_change",
]


class StockWindowDataset(Dataset):
    """Creates each 30-day window when it is requested, to limit memory use."""

    def __init__(self, series, samples, indices, target_scaled, window):
        self.series = series
        self.samples = samples
        self.indices = indices
        self.target_scaled = target_scaled
        self.window = window

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        sample_id = int(self.indices[item])
        symbol_id, start, _, _, _ = self.samples[sample_id]
        x = self.series[symbol_id][start : start + self.window]
        y = torch.tensor(self.target_scaled[sample_id], dtype=torch.float32)
        return x, y


class TransformerModel(nn.Module):
    """Small Transformer encoder for a fixed window of daily features."""

    def __init__(self, number_of_features, window, hidden_size=64, num_layers=2, dropout=0.10):
        super().__init__()
        self.input_projection = nn.Linear(number_of_features, hidden_size)
        self.position_embedding = nn.Parameter(torch.zeros(1, window, hidden_size))
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=4,
            dim_feedforward=hidden_size * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.normalization = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.input_projection(x)
        x = x + self.position_embedding[:, : x.size(1), :]
        encoded = self.encoder(x)
        last_day = self.normalization(encoded[:, -1, :])
        return self.output(self.dropout(last_day)).squeeze(1)


class DirectionAwareMSELoss(nn.Module):
    """MSE plus direction BCE and a conditional small-magnitude penalty."""

    def __init__(self, target_mean, target_std, direction_weight=0.5,
                 magnitude_weight=0.5, actual_threshold=0.01, prediction_floor=0.0025):
        super().__init__()
        self.target_mean = float(target_mean)
        self.target_std = float(target_std)
        self.direction_weight = float(direction_weight)
        self.magnitude_weight = float(magnitude_weight)
        self.actual_threshold = float(actual_threshold)
        self.prediction_floor = float(prediction_floor)

    def forward(self, prediction, target):
        actual_target = target * self.target_std + self.target_mean
        predicted_return = prediction * self.target_std + self.target_mean
        direction_target = (actual_target >= 0).to(dtype=prediction.dtype)
        direction_logits = prediction + self.target_mean / self.target_std
        regression_loss = nn.functional.mse_loss(prediction, target)
        direction_loss = nn.functional.binary_cross_entropy_with_logits(
            direction_logits, direction_target
        )
        eligible = (actual_target.abs() > self.actual_threshold).to(dtype=prediction.dtype)
        shortfall = nn.functional.relu(self.prediction_floor - predicted_return.abs()) / max(self.target_std, 1e-8)
        magnitude_loss = (eligible * shortfall.square()).sum() / eligible.sum().clamp_min(1.0)
        return (regression_loss + self.direction_weight * direction_loss
                + self.magnitude_weight * magnitude_loss)

def evaluate(model, loader, loss_fn, device, target_mean, target_std, description):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    progress = tqdm(loader, desc=description, unit="batch", dynamic_ncols=True, leave=False, mininterval=1.0)
    with torch.no_grad():
        for x, y in progress:
            x, y = x.to(device), y.to(device)
            prediction = model(x)
            loss = loss_fn(prediction, y)
            count = len(y)
            total_loss += loss.item() * count
            prediction_return = prediction * target_std + target_mean
            actual_return = y * target_std + target_mean
            total_correct += ((prediction_return >= 0) == (actual_return >= 0)).sum().item()
            total_count += count
            progress.set_postfix(
                loss=f"{total_loss / total_count:.4f}",
                dir_acc=f"{100 * total_correct / total_count:.2f}%",
                refresh=False,
            )
    return total_loss / max(total_count, 1), total_correct / max(total_count, 1)


def main():
    global FEATURE_COLUMNS
    parser = argparse.ArgumentParser()
    project_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--data",
        type=Path,
        default=project_dir / "data" / "sp500_stocks_updated_2026-12-06.csv",
        help="Updated stock CSV",
    )
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--target-horizon", choices=("close_to_close", "open_to_close"), default="close_to_close",
                        help="Return predicted for the next trading day.")
    parser.add_argument("--width", type=int, default=64, help="Must be divisible by 4 attention heads")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--feature-set", choices=("all", "close_only", "bar_volume", "price_only"), default="all")
    parser.add_argument("--loss", choices=("mse", "huber", "direction_mse", "direction_magnitude"), default="mse")
    parser.add_argument("--direction-weight", type=float, default=0.5, help="Weight for direction BCE in direction-aware losses.")
    parser.add_argument("--magnitude-weight", type=float, default=0.5)
    parser.add_argument("--actual-threshold", type=float, default=0.01)
    parser.add_argument("--prediction-floor", type=float, default=0.0025)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument(
        "--monitor",
        choices=("mse", "direction"),
        default="mse",
        help="Validation metric for checkpoint selection and early stopping",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir", type=Path, default=project_dir / "outputs" / "transformer"
    )
    args = parser.parse_args()
    if args.loss in ("direction_mse", "direction_magnitude") and args.monitor != "direction":
        raise ValueError("Use --monitor direction with direction-aware losses.")
    feature_sets = {
        "all": ["Adj Close_return", "Open_return", "High_return", "Low_return", "Close_return", "log_volume_change"],
        "close_only": ["Adj Close_return"],
        "bar_volume": ["Open_return", "High_return", "Low_return", "Close_return", "log_volume_change"],
        "price_only": ["Adj Close_return", "Open_return", "High_return", "Low_return", "Close_return"],
    }
    FEATURE_COLUMNS = feature_sets[args.feature_set]

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not args.data.exists():
        raise FileNotFoundError(f"Could not find data file: {args.data}")

    df = pd.read_csv(args.data, parse_dates=["Date"])
    required = {"Date", "Symbol", "Adj Close", "Open", "High", "Low", "Close", "Volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)
    if df.duplicated(["Symbol", "Date"]).any():
        raise ValueError("Found duplicate Symbol/Date rows.")
    if df[list(required)].isna().any().any():
        raise ValueError("Found missing values in required data columns.")

    grouped = df.groupby("Symbol", sort=False)
    for column in PRICE_COLUMNS:
        df[column + "_return"] = grouped[column].pct_change(fill_method=None)

    df["log_volume"] = np.log1p(df["Volume"].clip(lower=0))
    df["log_volume_change"] = df.groupby("Symbol", sort=False)["log_volume"].diff()
    if args.target_horizon == "close_to_close":
        df["target_return"] = (
            df.groupby("Symbol", sort=False)["Adj Close"].shift(-1) / df["Adj Close"] - 1
        )
    else:
        next_open = df.groupby("Symbol", sort=False)["Open"].shift(-1)
        next_close = df.groupby("Symbol", sort=False)["Close"].shift(-1)
        df["target_return"] = next_close / next_open - 1
    df["target_date"] = df.groupby("Symbol", sort=False)["Date"].shift(-1)

    trading_dates = np.sort(df["Date"].drop_duplicates().to_numpy())
    if len(trading_dates) < 100:
        raise ValueError("Not enough distinct dates to make chronological splits.")
    train_end = pd.Timestamp(trading_dates[int(0.70 * (len(trading_dates) - 1))])
    validation_end = pd.Timestamp(trading_dates[int(0.85 * (len(trading_dates) - 1))])

    # Fit feature and target scaling on training-era observations only.
    train_feature_rows = df.loc[
        (df["Date"] <= train_end), FEATURE_COLUMNS
    ].dropna().to_numpy(dtype=np.float32)
    feature_mean = train_feature_rows.mean(axis=0)
    feature_std = train_feature_rows.std(axis=0)
    feature_std[feature_std < 1e-8] = 1.0

    # Samples store stock id, window start, target return, persistence prediction,
    # and target date. Windows themselves are created lazily by the Dataset.
    symbols = []
    series = []
    samples = []
    for symbol, group in df.groupby("Symbol", sort=True):
        group = group.dropna(subset=FEATURE_COLUMNS + ["target_return", "target_date"])
        if len(group) <= args.window:
            continue
        raw_features = group[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        scaled_features = (raw_features - feature_mean) / feature_std
        symbol_id = len(symbols)
        symbols.append(symbol)
        series.append(torch.from_numpy(scaled_features.astype(np.float32)))

        targets = group["target_return"].to_numpy(dtype=np.float32)
        # Last observed daily return is the persistence baseline prediction.
        baseline = (group["Adj Close_return"] if args.target_horizon == "close_to_close"
                    else group["Close"] / group["Open"] - 1).to_numpy(dtype=np.float32)
        target_dates = pd.to_datetime(group["target_date"]).to_numpy(dtype="datetime64[ns]")

        for end in range(args.window - 1, len(group)):
            if not np.isfinite(targets[end]) or not np.isfinite(baseline[end]):
                continue
            start = end - args.window + 1
            samples.append(
                (symbol_id, start, targets[end], baseline[end], target_dates[end])
            )

    if not samples:
        raise ValueError("No training windows were created. Check the CSV and window size.")

    target_values = np.asarray([sample[2] for sample in samples], dtype=np.float32)
    baseline_values = np.asarray([sample[3] for sample in samples], dtype=np.float32)
    target_dates = np.asarray([sample[4] for sample in samples], dtype="datetime64[ns]")

    train_mask = target_dates <= train_end.to_datetime64()
    validation_mask = (target_dates > train_end.to_datetime64()) & (
        target_dates <= validation_end.to_datetime64()
    )
    test_mask = target_dates > validation_end.to_datetime64()
    train_indices = np.flatnonzero(train_mask)
    validation_indices = np.flatnonzero(validation_mask)
    test_indices = np.flatnonzero(test_mask)

    if min(len(train_indices), len(validation_indices), len(test_indices)) == 0:
        raise ValueError("One of the chronological splits contains no examples.")

    target_mean = float(target_values[train_indices].mean())
    target_std = float(target_values[train_indices].std())
    if target_std < 1e-8:
        target_std = 1.0
    target_scaled = (target_values - target_mean) / target_std

    train_ds = StockWindowDataset(series, samples, train_indices, target_scaled, args.window)
    validation_ds = StockWindowDataset(
        series, samples, validation_indices, target_scaled, args.window
    )
    test_ds = StockWindowDataset(series, samples, test_indices, target_scaled, args.window)

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, generator=generator
    )
    validation_loader = DataLoader(
        validation_ds, batch_size=args.batch_size, shuffle=False
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.width % 4:
        raise ValueError("Transformer width must be divisible by 4 attention heads.")
    model = TransformerModel(len(FEATURE_COLUMNS), args.window, args.width, args.layers, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_fn = (nn.MSELoss() if args.loss == "mse" else
               nn.SmoothL1Loss() if args.loss == "huber" else
               DirectionAwareMSELoss(target_mean, target_std, args.direction_weight,
                                     args.magnitude_weight if args.loss == "direction_magnitude" else 0.0,
                                     args.actual_threshold, args.prediction_floor))

    best_validation_loss = float("inf")
    best_validation_direction_accuracy = float("nan")
    best_monitor_value = float("inf") if args.monitor == "mse" else float("-inf")
    best_state = None
    epochs_without_improvement = 0

    print(f"Stocks: {len(symbols)} | Examples: train={len(train_ds):,}, "
          f"validation={len(validation_ds):,}, test={len(test_ds):,}")
    print(f"Train targets through {train_end.date()}, validation through "
          f"{validation_end.date()}, test through {pd.Timestamp(target_dates[test_indices].max()).date()}")
    print(f"Device: {device}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        total_correct = 0
        count = 0
        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{args.epochs}",
            unit="batch",
            dynamic_ncols=True,
            mininterval=2.0,
            ascii=True,
        )
        for batch_index, (x, y) in enumerate(progress, start=1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = loss_fn(prediction, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_count = len(y)
            running_loss += loss.item() * batch_count
            prediction_return = prediction.detach() * target_std + target_mean
            actual_return = y.detach() * target_std + target_mean
            total_correct += ((prediction_return >= 0) == (actual_return >= 0)).sum().item()
            count += batch_count
            progress.set_postfix(
                loss=f"{running_loss / count:.4f}",
                dir_acc=f"{100 * total_correct / count:.2f}%",
                refresh=False,
            )
            report_every = max(1, len(train_loader) // 10)
            if batch_index % report_every == 0 or batch_index == len(train_loader):
                print(
                    f"Progress epoch {epoch}/{args.epochs}: "
                    f"{batch_index}/{len(train_loader)} batches "
                    f"({100 * batch_index / len(train_loader):.0f}%) | "
                    f"loss={running_loss / count:.4f} | "
                    f"direction accuracy={100 * total_correct / count:.2f}%",
                    flush=True,
                )

        train_loss = running_loss / max(count, 1)
        train_direction_accuracy = total_correct / max(count, 1)
        validation_loss, validation_direction_accuracy = evaluate(
            model,
            validation_loader,
            loss_fn,
            device,
            target_mean,
            target_std,
            description=f"Validation {epoch}/{args.epochs}",
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train objective={train_loss:.5f}, direction accuracy="
            f"{train_direction_accuracy * 100:.2f}% | "
            f"validation objective={validation_loss:.5f}, direction accuracy="
            f"{validation_direction_accuracy * 100:.2f}%"
        )

        monitor_value = (
            validation_loss if args.monitor == "mse" else validation_direction_accuracy
        )
        improved = (
            monitor_value < best_monitor_value
            if args.monitor == "mse"
            else monitor_value > best_monitor_value
        )
        if improved:
            best_monitor_value = monitor_value
            best_validation_loss = validation_loss
            best_validation_direction_accuracy = validation_direction_accuracy
            best_state = copy.deepcopy(
                {key: value.detach().cpu() for key, value in model.state_dict().items()}
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping: validation {args.monitor} did not improve.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a model checkpoint.")
    model.load_state_dict(best_state)
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "transformer_model.pt"
    torch.save({"model_state_dict": best_state, "feature_columns": FEATURE_COLUMNS,
                "feature_mean": feature_mean, "feature_std": feature_std,
                "target_mean": target_mean, "target_std": target_std,
                "window": args.window, "width": args.width, "layers": args.layers,
                "dropout": args.dropout, "symbols": symbols,
                "train_end": str(train_end.date()), "validation_end": str(validation_end.date()),
                "target_horizon": args.target_horizon}, checkpoint_path)
    val_prediction_scaled = []
    with torch.no_grad():
        for val_x, _ in validation_loader:
            val_prediction_scaled.extend(model(val_x.to(device)).cpu().numpy())
    val_prediction = np.asarray(val_prediction_scaled) * target_std + target_mean
    pd.DataFrame({
        "Symbol": [symbols[samples[i][0]] for i in validation_indices],
        "TargetDate": pd.to_datetime(target_dates[validation_indices]).strftime("%Y-%m-%d"),
        "ActualReturn": target_values[validation_indices],
        "Prediction": val_prediction,
    }).to_csv(args.output_dir / "validation_predictions.csv", index=False)
    if args.skip_test:
        val_actual = target_values[validation_indices]
        val_persistence = baseline_values[validation_indices]
        val_prediction_scaled = []
        with torch.no_grad():
            for val_x, _ in validation_loader:
                val_prediction_scaled.extend(model(val_x.to(device)).cpu().numpy())
        val_prediction = np.asarray(val_prediction_scaled) * target_std + target_mean
        val_error = val_prediction - val_actual
        pd.DataFrame({
            "Symbol": [symbols[samples[i][0]] for i in validation_indices],
            "TargetDate": pd.to_datetime(target_dates[validation_indices]).strftime("%Y-%m-%d"),
            "ActualReturn": val_actual,
            "Prediction": val_prediction,
        }).to_csv(args.output_dir / "validation_predictions.csv", index=False)
        with open(args.output_dir / "metrics.json", "w", encoding="utf-8") as file:
            json.dump({"architecture": "transformer", "target_horizon": args.target_horizon, "window_days": args.window,
                       "width": args.width, "layers": args.layers, "dropout": args.dropout,
                       "feature_set": args.feature_set, "loss": args.loss,
                       "direction_loss_weight": args.direction_weight if args.loss in ("direction_mse", "direction_magnitude") else None,
                       "magnitude_loss_weight": args.magnitude_weight if args.loss == "direction_magnitude" else None,
                       "actual_return_threshold": args.actual_threshold if args.loss == "direction_magnitude" else None,
                       "prediction_magnitude_floor": args.prediction_floor if args.loss == "direction_magnitude" else None,
                       "checkpoint_selected_by": args.monitor,
                       "validation_loss_at_selected_checkpoint": best_validation_loss,
                       "validation_direction_accuracy_percent": best_validation_direction_accuracy * 100,
                       "validation_model_mae_percent": float(np.mean(np.abs(val_error)) * 100),
                       "validation_model_rmse_percent": float(np.sqrt(np.mean(val_error ** 2)) * 100),
                       "validation_zero_return_mae_percent": float(np.mean(np.abs(val_actual)) * 100),
                       "validation_zero_return_direction_accuracy_percent": float(np.mean(val_actual >= 0) * 100),
                       "validation_persistence_mae_percent": float(np.mean(np.abs(val_persistence - val_actual)) * 100),
                       "validation_persistence_direction_accuracy_percent": float(np.mean((val_persistence >= 0) == (val_actual >= 0)) * 100),
                       "stocks": len(symbols), "train_end": str(train_end.date()),
                       "validation_end": str(validation_end.date()), "device": str(device)},
                      file, indent=2)
        print(f"Saved validation-only ablation result in: {args.output_dir}")
        return

    predictions_scaled = []
    with torch.no_grad():
        for x, _ in test_loader:
            predictions_scaled.extend(model(x.to(device)).cpu().numpy())
    predictions = np.asarray(predictions_scaled, dtype=np.float32) * target_std + target_mean
    actual = target_values[test_indices]
    baseline = baseline_values[test_indices]

    def metrics(predicted):
        error = predicted - actual
        return {
            "MAE_percent": float(np.mean(np.abs(error)) * 100),
            "RMSE_percent": float(np.sqrt(np.mean(error**2)) * 100),
            "direction_accuracy_percent": float(
                np.mean((predicted >= 0) == (actual >= 0)) * 100
            ),
        }

    transformer_metrics = metrics(predictions)
    baseline_metrics = metrics(baseline)
    zero_return_metrics = metrics(np.zeros_like(actual))
    print("Transformer test metrics:", json.dumps(transformer_metrics, indent=2))
    print("Persistence baseline test metrics:", json.dumps(baseline_metrics, indent=2))
    print("Zero-return baseline test metrics:", json.dumps(zero_return_metrics, indent=2))
    print("For direction accuracy, a zero forecast is counted as up.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    prediction_frame = pd.DataFrame(
        {
            "Symbol": [symbols[samples[i][0]] for i in test_indices],
            "TargetDate": pd.to_datetime(target_dates[test_indices]).strftime("%Y-%m-%d"),
            "ActualReturn": actual,
            "TransformerPrediction": predictions,
            "BaselinePrediction": baseline,
            "ZeroReturnPrediction": np.zeros_like(actual),
        }
    )
    prediction_frame.to_csv(args.output_dir / "test_predictions.csv", index=False)
    summary = {
        "data_file": str(args.data),
        "target_horizon": args.target_horizon,
        "stocks": len(symbols),
        "window_days": args.window,
        "train_end": str(train_end.date()),
        "validation_end": str(validation_end.date()),
        "test_start": str(pd.Timestamp(target_dates[test_indices].min()).date()),
        "test_end": str(pd.Timestamp(target_dates[test_indices].max()).date()),
        "transformer": transformer_metrics,
        "persistence_baseline": baseline_metrics,
        "zero_return_baseline": zero_return_metrics,
        "zero_prediction_direction_rule": "A zero forecast is counted as up.",
        "checkpoint_selected_by": args.monitor,
        "validation_objective_at_selected_checkpoint": best_validation_loss,
        "validation_mse_at_selected_checkpoint": best_validation_loss if args.loss == "mse" else None,
        "validation_direction_accuracy_at_selected_checkpoint_percent":
            best_validation_direction_accuracy * 100,
        "device": str(device),
    }
    with open(args.output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"Saved model and results in: {args.output_dir}")


if __name__ == "__main__":
    main()
