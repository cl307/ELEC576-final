"""Date-block bootstrap for validation-only ablation predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
ABLATION_DIR = ROOT / "outputs" / "ablations"


def block_bootstrap_ci(values, block_length=20, repetitions=2000, seed=2026):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(values)
    blocks_needed = int(np.ceil(n / block_length))
    estimates = np.empty(repetitions, dtype=float)
    for rep in range(repetitions):
        starts = rng.integers(0, n, size=blocks_needed)
        indices = np.concatenate([
            (start + np.arange(block_length)) % n for start in starts
        ])[:n]
        estimates[rep] = values[indices].mean()
    return np.quantile(estimates, [0.025, 0.975])


def main():
    prediction_files = sorted(ABLATION_DIR.glob("*/validation_predictions.csv"))
    if not prediction_files:
        raise SystemExit("No validation prediction files were found.")

    aggregate_rows = []
    yearly_rows = []
    for path in prediction_files:
        frame = pd.read_csv(path, parse_dates=["TargetDate"])
        actual = frame["ActualReturn"].to_numpy()
        predicted = frame["Prediction"].to_numpy()
        model_correct = (predicted >= 0) == (actual >= 0)
        zero_correct = actual >= 0  # zero forecast is counted as up
        model_abs_error = np.abs(predicted - actual)
        zero_abs_error = np.abs(actual)
        frame["ModelCorrect"] = model_correct.astype(float)
        frame["ZeroCorrect"] = zero_correct.astype(float)
        frame["AccuracyGain"] = frame["ModelCorrect"] - frame["ZeroCorrect"]
        frame["MAEGain"] = zero_abs_error - model_abs_error

        daily = frame.groupby("TargetDate", sort=True).agg(
            AccuracyGain=("AccuracyGain", "mean"),
            MAEGain=("MAEGain", "mean"),
            ModelAccuracy=("ModelCorrect", "mean"),
            ZeroAccuracy=("ZeroCorrect", "mean"),
        )
        acc_ci = block_bootstrap_ci(daily["AccuracyGain"].to_numpy())
        mae_ci = block_bootstrap_ci(daily["MAEGain"].to_numpy(), seed=2027)
        model_accuracy = float(model_correct.mean() * 100)
        zero_accuracy = float(zero_correct.mean() * 100)
        model_mae = float(model_abs_error.mean() * 100)
        zero_mae = float(zero_abs_error.mean() * 100)
        aggregate_rows.append({
            "run": path.parent.name,
            "observations": len(frame),
            "validation_dates": len(daily),
            "model_direction_accuracy_percent": model_accuracy,
            "always_up_accuracy_percent": zero_accuracy,
            "accuracy_gain_percentage_points": model_accuracy - zero_accuracy,
            "accuracy_gain_95pct_CI_low_pp": float(acc_ci[0] * 100),
            "accuracy_gain_95pct_CI_high_pp": float(acc_ci[1] * 100),
            "model_MAE_percent": model_mae,
            "zero_return_MAE_percent": zero_mae,
            "MAE_improvement_percentage_points": zero_mae - model_mae,
            "MAE_improvement_95pct_CI_low_pp": float(mae_ci[0] * 100),
            "MAE_improvement_95pct_CI_high_pp": float(mae_ci[1] * 100),
            "bootstrap_block_trading_days": 20,
            "bootstrap_repetitions": 2000,
        })

        frame["Year"] = frame["TargetDate"].dt.year
        for year, yearly in frame.groupby("Year", sort=True):
            yearly_rows.append({
                "run": path.parent.name,
                "year": int(year),
                "model_direction_accuracy_percent": float(yearly["ModelCorrect"].mean() * 100),
                "always_up_accuracy_percent": float(yearly["ZeroCorrect"].mean() * 100),
                "accuracy_gain_percentage_points": float(yearly["AccuracyGain"].mean() * 100),
                "model_MAE_percent": float(np.abs(yearly["Prediction"] - yearly["ActualReturn"]).mean() * 100),
                "zero_return_MAE_percent": float(np.abs(yearly["ActualReturn"]).mean() * 100),
            })

    aggregate_path = ABLATION_DIR / "validation_uncertainty.csv"
    yearly_path = ABLATION_DIR / "validation_by_year.csv"
    pd.DataFrame(aggregate_rows).to_csv(aggregate_path, index=False)
    pd.DataFrame(yearly_rows).to_csv(yearly_path, index=False)
    print(f"Saved date-block results: {aggregate_path}")
    print(f"Saved yearly results: {yearly_path}")
    print(pd.DataFrame(aggregate_rows).to_string(index=False))


if __name__ == "__main__":
    main()
