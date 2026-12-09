"""Train and evaluate Random Forest and SMA 10/50 baselines on existing project data."""
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "sp500_stocks_updated_2026-12-06.csv"
NEURAL_ROOT = ROOT / "outputs" / "open_to_close_direction"
OUT = ROOT / "outputs" / "classical_benchmarks"
FEATURES = ["Adj Close_return", "Open_return", "High_return", "Low_return",
            "Close_return", "log_volume_change"]
WINDOW = 30
BUDGET = 10000.0
RF_CONFIGS = [{"max_depth": 10, "min_samples_leaf": 100},
              {"max_depth": 18, "min_samples_leaf": 30}]


def neural_predictions(split):
    names = {"cnn": "CNNPrediction", "lstm": "LSTMPrediction",
             "transformer": "TransformerPrediction"}
    result = None
    for name, out_col in names.items():
        frame = pd.read_csv(NEURAL_ROOT / name / f"{split}_predictions.csv",
                            parse_dates=["TargetDate"])
        pred_col = "Prediction" if split == "validation" else out_col
        frame = frame[["Symbol", "TargetDate", "ActualReturn", pred_col]].rename(
            columns={pred_col: out_col})
        if result is None:
            result = frame
        else:
            check = result[["Symbol", "TargetDate", "ActualReturn"]].merge(
                frame[["Symbol", "TargetDate", "ActualReturn"]],
                on=["Symbol", "TargetDate"], suffixes=("_left", "_right"),
                validate="one_to_one")
            if np.nanmax(np.abs(check.ActualReturn_left - check.ActualReturn_right)) > 1e-6:
                raise ValueError("Neural predictions disagree on actual returns.")
            result = result.merge(frame.drop(columns="ActualReturn"),
                                  on=["Symbol", "TargetDate"], validate="one_to_one")
    return result


def make_windows():
    data = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    data = data.sort_values(["Symbol", "Date"]).reset_index(drop=True)
    if data.duplicated(["Symbol", "Date"]).any():
        raise ValueError("Duplicate Symbol/Date rows.")
    by_stock = data.groupby("Symbol", sort=False)
    for col in ["Adj Close", "Open", "High", "Low", "Close"]:
        data[col + "_return"] = by_stock[col].pct_change(fill_method=None)
    data["log_volume_change"] = data.groupby("Symbol", sort=False)["Volume"].transform(
        lambda x: np.log1p(x.clip(lower=0)).diff())
    data["IntradayReturn"] = data.Close / data.Open - 1
    data["TargetReturn"] = (
        data.groupby("Symbol", sort=False).Close.shift(-1)
        / data.groupby("Symbol", sort=False).Open.shift(-1) - 1)
    data["TargetDate"] = data.groupby("Symbol", sort=False).Date.shift(-1)
    data["SMA10"] = data.groupby("Symbol", sort=False)["Adj Close"].transform(
        lambda x: x.rolling(10, min_periods=10).mean())
    data["SMA50"] = data.groupby("Symbol", sort=False)["Adj Close"].transform(
        lambda x: x.rolling(50, min_periods=50).mean())
    data["SMALong"] = (data.SMA10 > data.SMA50).fillna(False)

    unique_dates = np.sort(data.Date.drop_duplicates().to_numpy())
    train_end = pd.Timestamp(unique_dates[int(0.70 * (len(unique_dates) - 1))])
    val_end = pd.Timestamp(unique_dates[int(0.85 * (len(unique_dates) - 1))])
    means = data.loc[data.Date <= train_end, FEATURES].dropna().mean().to_numpy(np.float32)
    stds = data.loc[data.Date <= train_end, FEATURES].dropna().std().to_numpy(np.float32)
    stds[stds < 1e-8] = 1.0

    valid_groups = []
    n = 0
    for symbol, group in data.groupby("Symbol", sort=True):
        group = group.dropna(subset=FEATURES + ["TargetReturn", "TargetDate"])
        if len(group) >= WINDOW:
            valid_groups.append((symbol, group))
            n += len(group) - WINDOW + 1
    x = np.empty((n, WINDOW * len(FEATURES)), dtype=np.float32)
    records, offset = [], 0
    for symbol, group in valid_groups:
        a = group[FEATURES].to_numpy(np.float32)
        a = (a - means) / stds
        w = np.lib.stride_tricks.sliding_window_view(a, WINDOW, axis=0).transpose(0, 2, 1)
        m = len(w)
        x[offset:offset + m] = w.reshape(m, -1)
        tail = group.iloc[WINDOW - 1:]
        records.append(pd.DataFrame({
            "Symbol": symbol,
            "TargetDate": pd.to_datetime(tail.TargetDate.to_numpy()),
            "ActualReturn": tail.TargetReturn.to_numpy(np.float32),
            "PreviousDayPrediction": tail.IntradayReturn.to_numpy(np.float32),
            "SMALong": tail.SMALong.to_numpy(bool),
        }))
        offset += m
    meta = pd.concat(records, ignore_index=True)
    masks = {
        "train": meta.TargetDate <= train_end,
        "validation": (meta.TargetDate > train_end) & (meta.TargetDate <= val_end),
        "test": meta.TargetDate > val_end,
    }
    idx = {k: np.flatnonzero(v.to_numpy()) for k, v in masks.items()}
    split = {"train_end": train_end, "validation_end": val_end,
             "test_end": pd.Timestamp(meta.loc[masks["test"], "TargetDate"].max())}
    return data, meta, x, idx, split


def train_rf(x, y, train_idx, val_idx):
    rng = np.random.default_rng(42)
    fit_idx = train_idx
    if len(fit_idx) > 120000:
        fit_idx = np.sort(rng.choice(fit_idx, 120000, replace=False))
    best, rows = None, []
    for i, config in enumerate(RF_CONFIGS, 1):
        print(f"RF configuration {i}/{len(RF_CONFIGS)}: {config}; "
              f"{len(fit_idx):,} train windows", flush=True)
        model = RandomForestRegressor(
            n_estimators=100, max_features=0.5, max_samples=0.30,
            bootstrap=True, n_jobs=min(4, os.cpu_count() or 1),
            random_state=42, verbose=1, **config)
        model.fit(x[fit_idx], y[fit_idx])
        pv = model.predict(x[val_idx])
        mse = float(np.mean((pv - y[val_idx]) ** 2))
        rows.append({"configuration": i, **config, "training_rows": len(fit_idx),
                     "validation_MSE": mse})
        if best is None or mse < best["mse"]:
            best = {"model": model, "validation": pv, "mse": mse, "config": config}
    return best, pd.DataFrame(rows)


def calculate_forecast_metrics(frame, models):
    rows = []
    for split, g in frame.groupby("Split", sort=False):
        y = g.ActualReturn.to_numpy(float)
        for col in models + ["PreviousDayPrediction", "ZeroPrediction"]:
            p = g[col].to_numpy(float)
            rows.append({"split": split, "model": col.replace("Prediction", ""),
                         "n": len(g),
                         "MAE_percent": np.mean(np.abs(p-y))*100,
                         "RMSE_percent": np.sqrt(np.mean((p-y)**2))*100,
                         "direction_accuracy_percent": np.mean((p >= 0) == (y >= 0))*100})
    return pd.DataFrame(rows)


def portfolio_row(name, values, active):
    v = np.asarray(values, float)
    curve = np.r_[BUDGET, v]
    return {"strategy": name, "ending_value": v[-1],
            "return_percent": (v[-1]/BUDGET-1)*100,
            "max_drawdown_percent": np.min(curve/np.maximum.accumulate(curve)-1)*100,
            "active_stock_days": int(active)}


def simulate(frame, data, symbols, split):
    p = frame[(frame.Split == split) & frame.Symbol.isin(symbols)].copy()
    dates = sorted(p.TargetDate.unique())
    bars = data.loc[data.Symbol.isin(symbols) & data.Date.isin(dates),
                    ["Symbol", "Date", "Open", "Close", "Adj Close"]].copy()
    bars["AdjustedOpen"] = bars.Open * bars["Adj Close"] / bars.Close
    bars = bars.rename(columns={"Date": "TargetDate", "Adj Close": "AdjustedClose"})
    p = p.merge(bars[["Symbol", "TargetDate", "AdjustedOpen", "AdjustedClose"]],
                on=["Symbol", "TargetDate"], validate="one_to_one")
    count = p.groupby("Symbol").TargetDate.nunique()
    if (count.reindex(symbols) != len(dates)).any():
        raise ValueError(f"Incomplete SMA/portfolio data in {split}.")
    syms = list(symbols)
    y = p.pivot(index="TargetDate", columns="Symbol", values="ActualReturn").reindex(
        index=dates, columns=syms).to_numpy(float)
    cash_per_stock = BUDGET/len(syms)
    daily = pd.DataFrame({"Date": pd.to_datetime(dates)})
    signal_cols = {
        "CNN long/cash": "CNNPrediction",
        "LSTM long/cash": "LSTMPrediction",
        "Transformer long/cash": "TransformerPrediction",
        "Random Forest long/cash": "RandomForestPrediction",
        "Previous-day long/cash": "PreviousDayPrediction",
    }
    active = {}
    for name, col in signal_cols.items():
        s = p.pivot(index="TargetDate", columns="Symbol", values=col).reindex(
            index=dates, columns=syms).to_numpy(float) > 0
        daily[name] = (cash_per_stock*np.cumprod(np.where(s, 1+y, 1), axis=0)).sum(axis=1)
        active[name] = s.sum()
    sma = p.pivot(index="TargetDate", columns="Symbol", values="SMALong").reindex(
        index=dates, columns=syms).to_numpy(bool)
    daily["SMA 10/50 long/cash"] = (
        cash_per_stock*np.cumprod(np.where(sma, 1+y, 1), axis=0)
    ).sum(axis=1)
    active["SMA 10/50 long/cash"] = sma.sum()
    daily["Always invested intraday"] = (cash_per_stock*np.cumprod(1+y, axis=0)).sum(axis=1)
    active["Always invested intraday"] = y.size
    first_open = p.groupby("Symbol").AdjustedOpen.first().reindex(syms).to_numpy(float)
    closes = p.pivot(index="TargetDate", columns="Symbol", values="AdjustedClose").reindex(
        index=dates, columns=syms).to_numpy(float)
    daily["Buy and hold basket"] = (cash_per_stock*closes/first_open).sum(axis=1)
    daily["Cash"] = BUDGET
    rows = [portfolio_row(col, daily[col], active.get(col, 0))
            for col in daily.columns if col != "Date"]
    return daily, pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, meta, x, idx, split = make_windows()
    y = meta.ActualReturn.to_numpy(np.float32)
    print(f"Examples train/validation/test: {len(idx['train']):,}/"
          f"{len(idx['validation']):,}/{len(idx['test']):,}", flush=True)
    print(f"Dates: train through {split['train_end'].date()}, validation through "
          f"{split['validation_end'].date()}, test through {split['test_end'].date()}",
          flush=True)

    model_path = OUT/"random_forest.joblib"
    search_path = OUT/"random_forest_validation_search.csv"
    if model_path.exists() and search_path.exists():
        rf_model = joblib.load(model_path)
        rf_search = pd.read_csv(search_path)
        rf = {"model": rf_model, "validation": rf_model.predict(x[idx["validation"]])}
        print("Reusing the completed validation-selected Random Forest.", flush=True)
    else:
        rf, rf_search = train_rf(x, y, idx["train"], idx["validation"])
        rf_search.to_csv(search_path, index=False)
        joblib.dump(rf["model"], model_path)
    print(f"Selected RF validation configuration: {rf_search.iloc[rf_search.validation_MSE.argmin()].to_dict()}",
          flush=True)
    rf_test = rf["model"].predict(x[idx["test"]])

    pred = meta[["Symbol", "TargetDate", "ActualReturn", "PreviousDayPrediction", "SMALong"]].copy()
    pred["Split"] = np.where(pred.TargetDate <= split["train_end"], "train",
                      np.where(pred.TargetDate <= split["validation_end"], "validation", "test"))
    pred["RandomForestPrediction"] = np.nan
    pred.loc[idx["validation"], "RandomForestPrediction"] = rf["validation"]
    pred.loc[idx["test"], "RandomForestPrediction"] = rf_test
    pred["ZeroPrediction"] = 0.0
    nn = pd.concat([neural_predictions("validation"), neural_predictions("test")],
                   ignore_index=True)
    pred = pred.merge(nn.drop(columns="ActualReturn"),
                      on=["Symbol", "TargetDate"], how="left", validate="one_to_one")
    eval_frame = pred[pred.Split.isin(["validation", "test"])].copy()
    eval_frame["EnsemblePrediction"] = eval_frame[
        ["CNNPrediction", "LSTMPrediction", "TransformerPrediction"]].mean(axis=1)
    model_cols = ["CNNPrediction", "LSTMPrediction", "TransformerPrediction",
                  "EnsemblePrediction", "RandomForestPrediction"]
    if eval_frame[model_cols].isna().any().any():
        raise ValueError(f"Missing predictions: {eval_frame[model_cols].isna().sum().to_dict()}")

    metrics = calculate_forecast_metrics(eval_frame, model_cols)
    metrics.to_csv(OUT/"forecast_metrics.csv", index=False)
    pred[pred.Split == "validation"].to_csv(OUT/"validation_predictions.csv", index=False)
    pred[pred.Split == "test"].to_csv(OUT/"test_predictions.csv", index=False)

    test = eval_frame[eval_frame.Split == "test"]
    test_dates = sorted(test.TargetDate.unique())
    counts = test.groupby("Symbol").TargetDate.nunique()
    symbols = sorted(counts[counts == len(test_dates)].index)
    val = eval_frame[eval_frame.Split == "validation"]
    val_dates = sorted(val.TargetDate.unique())
    val_counts = val.groupby("Symbol").TargetDate.nunique()
    symbols = [s for s in symbols if val_counts.get(s, 0) == len(val_dates)]
    if not symbols:
        raise ValueError("No complete-coverage stocks for portfolio comparison.")

    strategy_metrics, daily_frames = [], []
    for part in ("validation", "test"):
        daily, sm = simulate(eval_frame, data, symbols, part)
        daily.insert(0, "Split", part)
        daily_frames.append(daily)
        strategy_metrics.append(sm.assign(Split=part))
    strategies = pd.concat(strategy_metrics, ignore_index=True)
    strategies.to_csv(OUT/"strategy_metrics.csv", index=False)
    pd.concat(daily_frames, ignore_index=True).to_csv(OUT/"strategy_daily_values.csv", index=False)

    report = [
        "# Random Forest and SMA 10/50 comparison", "",
        f"Data: existing stock dataset; {data.Symbol.nunique()} symbols. No external data added.",
        f"Target: next-session open-to-close return; {WINDOW}-day feature window.",
        f"Train through {split['train_end'].date()}, validation through "
        f"{split['validation_end'].date()}, test through {split['test_end'].date()}.",
        "The shared Random Forest uses the same six stock-derived features as the neural models, "
        "flattened over 30 days. It samples up to 120,000 training windows and validation MSE "
        "selects between two small configurations. SMA 10/50 uses adjusted close and the prior "
        "close signal to avoid using the target day's close. These are practical adaptations of "
        "Liu (2026), not exact reproductions.", "",
        "No fees or slippage are included. Model/SMA strategies trade intraday; buy-and-hold "
        "also earns overnight returns. Always-invested intraday is included as a matched-horizon "
        "reference. Strategy portfolios use stocks with complete validation and test coverage.", "",
        "## Forecast metrics", "", metrics.to_markdown(index=False, floatfmt=".3f"), "",
        "## Strategy results", "", strategies.to_markdown(index=False, floatfmt=".3f"), "",
        "## Random Forest validation selection", "",
        pd.read_csv(OUT/"random_forest_validation_search.csv").to_markdown(index=False, floatfmt=".6f"), "",
        "The test dates have been examined in earlier project work; treat this as exploratory, "
        "not a fresh independent holdout."
    ]
    (OUT/"report.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    print("\nFORECAST METRICS\n"+metrics.to_string(index=False, float_format=lambda v:f"{v:.3f}"))
    print("\nSTRATEGY METRICS\n"+strategies.to_string(index=False, float_format=lambda v:f"{v:.3f}"))
    print(f"\nSaved to {OUT}", flush=True)


if __name__ == "__main__":
    main()

