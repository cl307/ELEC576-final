"""Build a readable report from the completed validation-only ablation."""
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "ablations"


def pct(value, digits=3):
    return f"{float(value):.{digits}f}"


def row_for(run_name):
    return json.loads((OUT / run_name / "metrics.json").read_text(encoding="utf-8"))


def main():
    results = pd.read_csv(OUT / "ablation_summary.csv")
    uncertainty = pd.read_csv(OUT / "validation_uncertainty.csv")
    valid_mse = results[(results.loss == "mse") & (results.monitor.fillna("mse") == "mse")]
    window_rows = results[results.run.str.startswith("window_")]
    capacity_rows = results[results.run.str.startswith(("capacity_", "depth_"))]

    lines = [
        "# Stock forecasting ablation results",
        "",
        "## Result in brief",
        "",
        "The 42-run screening sweep found small differences in validation forecast error, but no dependable improvement in daily direction accuracy over predicting the more common class (up). Window length and model capacity change the numerical scores slightly; neither fixes the weak directional signal. The date-block intervals include zero for every saved candidate checked below.",
        "",
        "The best return-error configuration in the short screening runs was a shared CNN using 60 trading days, width 32, two convolution layers, all six features, and MSE. Its validation direction accuracy was 51.46%, below the always-up baseline of 51.77%. The best direction score was the 10-day, 3-layer LSTM at 51.85%, only 0.08 percentage points above that baseline; its date-block confidence interval includes zero.",
        "",
        "## Experimental setup",
        "",
        "- Data: 157 stocks from `sp500_stocks_updated_2026-12-06.csv`.",
        "- Chronological split: training targets through 2021-11-02; validation targets through 2024-05-17 (638 dates, 100,166 stock-date observations).",
        "- Every ablation used the same date split, train-fitted feature/target scaling, batch size 512, seed 42, up to 8 epochs, and patience 2. Additional seed checks used seeds 7 and 123 for two leading CNN candidates.",
        "- The ablation sweep skipped test-set evaluation. The test results from earlier model runs were already viewed, so they should be described as exploratory rather than a fresh untouched holdout.",
        "- `validation_loss` is standardized MSE for MSE runs. Huber loss values are on a different scale and are not ranked against MSE.",
        "",
        "## Window-length sweep",
        "",
        "Each row used the original width 64 and depth 2 for that model family. The selected window minimizes validation MSE within that family.",
        "",
        "| Model | Best window | Validation MSE | Direction accuracy |",
        "|---|---:|---:|---:|",
    ]
    for arch in ("cnn", "lstm", "transformer"):
        group = window_rows[window_rows.arch == arch]
        best = group.loc[group.validation_loss.astype(float).idxmin()]
        lines.append(f"| {arch.upper()} | {int(best.window)} days | {pct(best.validation_loss, 5)} | {pct(best.validation_direction_accuracy_percent, 2)}% |")
    lines += [
        "",
        "The results do not point to one universally correct lookback. CNN error decreased through 60 days; the LSTM was nearly tied at 5 and 10 days; the Transformer favored 60 days by a small margin. Direction accuracy did not move consistently with window length.",
        "",
        "## Width and depth",
        "",
        "The capacity sweep selected each family’s lookback using its window results, then varied width and/or depth.",
        "",
        "| Model | Best screened setting | Validation MSE | Direction accuracy |",
        "|---|---|---:|---:|",
    ]
    for arch in ("cnn", "lstm", "transformer"):
        family = pd.concat([window_rows[window_rows.arch == arch], capacity_rows[capacity_rows.arch == arch]])
        family = family[(family.loss == "mse") & (family.monitor.fillna("mse") == "mse")]
        best = family.loc[family.validation_loss.astype(float).idxmin()]
        desc = f"{int(best.window)} days, width {int(best.width)}, depth {int(best.layers)}"
        lines.append(f"| {arch.upper()} | {desc} | {pct(best.validation_loss, 5)} | {pct(best.validation_direction_accuracy_percent, 2)}% |")
    lines += [
        "",
        "Reducing CNN width from 64 to 32 gave the lowest screened MSE; width 128 was worse. The LSTM’s 3-layer version ranked best by validation MSE, while width 128 overfit more. A 128-wide Transformer reduced validation MSE modestly versus widths 32 and 64, but its direction accuracy remained at the always-up baseline. Increasing capacity is therefore not a general solution.",
        "",
        "## Features, loss, and training choices",
        "",
        "All runs below use the screened CNN setting unless noted.",
        "",
        "| Ablation | Validation MSE or objective | Direction accuracy |",
        "|---|---:|---:|",
    ]
    for tag in ("feature_", "loss_", "monitor_", "lr_", "decay_", "dropout_"):
        for _, r in results[results.run.str.startswith(tag)].iterrows():
            label = r.run.replace("_cnn_w60_d2_h32", "").replace("_s42", "")
            value_label = pct(r.validation_loss, 5)
            if r.loss == "huber":
                value_label += " (Huber objective; not comparable to MSE)"
            lines.append(f"| `{label}` | {value_label} | {pct(r.validation_direction_accuracy_percent, 2)}% |")
    lines += [
        "",
        "The three reduced feature groups were close in validation MSE to the full six-feature input. Changing learning rate, weight decay, or dropout also produced small error differences and inconsistent direction scores. The Huber run did not improve direction accuracy over always-up.",
        "",
        "### Seed sensitivity",
        "",
        "| CNN configuration | Seed | Validation MSE | Direction accuracy |",
        "|---|---:|---:|---:|",
    ]
    seed_rows = results[results.run.str.startswith(("seed7_", "seed123_"))]
    for _, r in seed_rows.iterrows():
        config = "dropout 0.4" if "drop0.4" in r.run else "dropout 0.2"
        lines.append(f"| {config} | {int(r.seed)} | {pct(r.validation_loss, 5)} | {pct(r.validation_direction_accuracy_percent, 2)}% |")
    lines += [
        "",
        "Across seeds, MSE stayed close while direction accuracy moved by several tenths of a percentage point. That variation is larger than many apparent differences between settings.",
        "",
        "## Baseline and uncertainty check",
        "",
        "On validation, predicting zero return has MAE 1.41650% and direction accuracy 51.771%. Persistence has MAE 2.02949% and direction accuracy 50.649%. The zero-return direction score is 51.771% because zero predictions are counted as up and the validation sample has that share of positive returns.",
        "",
        "The following intervals compare model predictions with the zero-return/always-up baseline. They use a paired circular moving-block bootstrap over 638 dates, resampling 20-trading-day blocks 2,000 times; this keeps stocks from the same date together and preserves short-range time dependence.",
        "",
        "| Validation candidate | Direction gain (pp) | 95% block CI (pp) | MAE gain (percentage points) | 95% block CI |",
        "|---|---:|---:|---:|---:|",
    ]
    uncertainty_runs = [
        "dropout_cnn_w60_d2_h32_drop0.4_s42",
        "validation_cnn_direction",
        "validation_huber_cnn",
        "validation_lstm_bestdir",
    ]
    for name in uncertainty_runs:
        u = uncertainty.loc[uncertainty.run == name].iloc[0]
        lines.append(
            f"| `{name}` | {pct(u.accuracy_gain_percentage_points, 3)} | "
            f"[{pct(u.accuracy_gain_95pct_CI_low_pp, 3)}, {pct(u.accuracy_gain_95pct_CI_high_pp, 3)}] | "
            f"{pct(u.MAE_improvement_percentage_points, 6)} | "
            f"[{pct(u.MAE_improvement_95pct_CI_low_pp, 6)}, {pct(u.MAE_improvement_95pct_CI_high_pp, 6)}] |"
        )
    lines += [
        "",
        "Every interval includes zero. The LSTM point estimate is the largest direction gain, but its uncertainty is much larger than the 0.08-point estimate. The lowest-MAE CNN candidate improves MAE by only about 0.00064 percentage points, and its interval also includes zero. These results do not establish a reliable improvement over the simple baselines.",
        "",
        "The LSTM direction gain also changes by year: about +0.28 percentage points in the short 2021 validation fragment, +0.25 in 2022, then -0.07 in both 2023 and 2024. This is not a stable gain across market periods.",
        "",
        "## Conclusion and next step",
        "",
        "The 30-day window was not the clear cause of weak performance: the validation MSE preferred 10 days for the LSTM and 60 days for the CNN and Transformer. Model size was not simply too small: smaller CNNs and a wider Transformer each had the best MSE within their families, while several larger settings overfit. Across the ablation, directional performance remained near the validation class baseline.",
        "",
        "For the course project, freeze the comparison and report the negative but informative result: these price/volume inputs and daily horizon did not produce a statistically clear directional gain. Do not describe the small validation MSE differences as evidence of profitability. A separate trading backtest with costs would be required to make any profit claim.",
        "",
        "## Files",
        "",
        "- `ablation_summary.csv`: all 42 screening runs.",
        "- `validation_uncertainty.csv`: paired date-block bootstrap results.",
        "- `validation_by_year.csv`: yearly validation breakdown.",
        "- Per-run `metrics.json`, model checkpoints, and validation predictions are stored in their run folders.",
    ]

    lines = [
        "For capacity ablations, each model family used its best lookback from the window sweep, then varied width and depth."
        if line.startswith("The capacity sweep selected") else
        "Reducing CNN width from 64 to 32 gave the lowest screened MSE; width 128 was worse. The 3-layer LSTM ranked best by validation MSE, while width 128 overfit more. A 128-wide Transformer reduced validation MSE modestly versus widths 32 and 64, but its direction accuracy remained at the always-up baseline. Increasing capacity is therefore not a general solution."
        if line.startswith("Reducing CNN width") else line
        for line in lines
    ]
    report_path = OUT / "ablation_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
