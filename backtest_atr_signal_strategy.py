"""Backtest model signals with ATR stop/target exits and a confirmed signal exit."""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PRED_ROOT = ROOT / "outputs" / "direction_magnitude_loss"
OUT_DIR = PRED_ROOT / "atr_strategy"
STARTING_BUDGET = 10_000.0
SEED = 576
ATR_PERIOD = 14
STOP_ATR = 1.0
TARGET_ATR = 2.0
NEGATIVE_DAYS_TO_EXIT = 2
ENTRY_THRESHOLDS = (0.0, 0.0005, 0.0010, 0.0015, 0.0025)


def load_bars():
    bars = pd.read_csv(ROOT / "data" / "sp500_stocks_updated_2026-12-06.csv",
                       parse_dates=["Date"])
    bars = bars.sort_values(["Symbol", "Date"]).copy()
    factor = bars["Adj Close"] / bars["Close"]
    bars["AdjOpen"] = bars["Open"] * factor
    bars["AdjHigh"] = bars["High"] * factor
    bars["AdjLow"] = bars["Low"] * factor
    bars["AdjClose"] = bars["Adj Close"]
    previous_close = bars.groupby("Symbol")["AdjClose"].shift(1)
    true_range = pd.concat([
        bars["AdjHigh"] - bars["AdjLow"],
        (bars["AdjHigh"] - previous_close).abs(),
        (bars["AdjLow"] - previous_close).abs(),
    ], axis=1).max(axis=1)
    bars["ATR14"] = true_range.groupby(bars["Symbol"]).transform(
        lambda x: x.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()
    ).groupby(bars["Symbol"]).shift(1)
    return bars[["Symbol", "Date", "AdjOpen", "AdjHigh", "AdjLow", "AdjClose", "ATR14"]]


def prepare_predictions(bars, split):
    frames = []
    for model in ("cnn", "lstm", "transformer"):
        df = pd.read_csv(PRED_ROOT / model / f"{split}_predictions.csv",
                         parse_dates=["TargetDate"])
        column = {"cnn": "CNNPrediction", "lstm": "LSTMPrediction",
                  "transformer": "TransformerPrediction"}[model]
        if "Prediction" in df:
            pred_col = "Prediction"
        else:
            pred_col = column
        frames.append(df[["Symbol", "TargetDate", pred_col]].rename(
            columns={pred_col: column}))
    panel = frames[0].merge(frames[1], on=["Symbol", "TargetDate"], validate="one_to_one")
    panel = panel.merge(frames[2], on=["Symbol", "TargetDate"], validate="one_to_one")
    panel = panel.merge(bars, left_on=["Symbol", "TargetDate"], right_on=["Symbol", "Date"],
                        how="inner", validate="one_to_one").drop(columns="Date")
    panel["AveragePrediction"] = panel[["CNNPrediction", "LSTMPrediction",
                                          "TransformerPrediction"]].mean(axis=1)
    return panel.sort_values(["Symbol", "TargetDate"]).reset_index(drop=True)


def simulate(panel, symbols, prediction_column, threshold):
    sleeve = STARTING_BUDGET / len(symbols)
    per_date_values = {}
    trade_count = 0
    exit_reasons = {"stop_loss": 0, "take_profit": 0, "two_negative_signals": 0, "end_of_period": 0}
    for symbol in symbols:
        group = panel[panel.Symbol == symbol].sort_values("TargetDate")
        cash = sleeve
        shares = 0.0
        in_position = False
        stop_price = target_price = None
        negative_streak = 0
        for row in group.itertuples(index=False):
            pred = float(getattr(row, prediction_column))
            negative_streak = negative_streak + 1 if pred < 0 else 0
            open_price = float(row.AdjOpen)
            high_price = float(row.AdjHigh)
            low_price = float(row.AdjLow)
            close_price = float(row.AdjClose)
            exited_today = False

            if in_position:
                # Overnight gaps are realized before an open-time signal exit.
                if open_price <= stop_price:
                    cash = shares * open_price
                    shares, in_position, exited_today = 0.0, False, True
                    exit_reasons["stop_loss"] += 1
                elif open_price >= target_price:
                    cash = shares * open_price
                    shares, in_position, exited_today = 0.0, False, True
                    exit_reasons["take_profit"] += 1
                elif negative_streak >= NEGATIVE_DAYS_TO_EXIT:
                    cash = shares * open_price
                    shares, in_position, exited_today = 0.0, False, True
                    exit_reasons["two_negative_signals"] += 1
                else:
                    hit_stop = low_price <= stop_price
                    hit_target = high_price >= target_price
                    if hit_stop:  # Conservative when both levels are touched in one daily bar.
                        cash = shares * stop_price
                        shares, in_position, exited_today = 0.0, False, True
                        exit_reasons["stop_loss"] += 1
                    elif hit_target:
                        cash = shares * target_price
                        shares, in_position, exited_today = 0.0, False, True
                        exit_reasons["take_profit"] += 1

            if not in_position and not exited_today and pred > threshold:
                atr = float(row.ATR14)
                if np.isfinite(atr) and atr > 0:
                    shares = cash / open_price
                    cash = 0.0
                    in_position = True
                    stop_price = open_price - STOP_ATR * atr
                    target_price = open_price + TARGET_ATR * atr
                    hit_stop = low_price <= stop_price
                    hit_target = high_price >= target_price
                    if hit_stop:  # Same-day stop/target ambiguity: stop first.
                        cash = shares * stop_price
                        shares, in_position = 0.0, False
                        exit_reasons["stop_loss"] += 1
                        exited_today = True
                    elif hit_target:
                        cash = shares * target_price
                        shares, in_position = 0.0, False
                        exit_reasons["take_profit"] += 1
                        exited_today = True

            value = shares * close_price if in_position else cash
            date_key = pd.Timestamp(row.TargetDate)
            per_date_values[date_key] = per_date_values.get(date_key, 0.0) + value

        if in_position:
            cash = shares * float(group.iloc[-1].AdjClose)
            exit_reasons["end_of_period"] += 1
        trade_count += sum(exit_reasons.values())

    dates = sorted(per_date_values)
    equity = [STARTING_BUDGET] + [per_date_values[d] for d in dates]
    return dates, equity, exit_reasons


def buy_hold_equity(panel, symbols):
    sleeve = STARTING_BUDGET / len(symbols)
    selected = panel[panel.Symbol.isin(symbols)].copy()
    first_open = selected.groupby("Symbol").AdjOpen.first()
    selected["SleeveValue"] = sleeve * selected.AdjClose / selected.Symbol.map(first_open)
    series = selected.groupby("TargetDate").SleeveValue.sum().sort_index()
    return [STARTING_BUDGET] + series.tolist()


def metrics(name, equity, dates, reasons=None):
    curve = np.asarray(equity, dtype=float)
    end = float(curve[-1])
    peak = np.maximum.accumulate(curve)
    elapsed_days = max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days, 1)
    return {
        "strategy": name,
        "starting_budget": STARTING_BUDGET,
        "ending_budget": round(end, 2),
        "profit_dollars": round(end - STARTING_BUDGET, 2),
        "total_return_percent": round((end / STARTING_BUDGET - 1) * 100, 4),
        "annualized_return_percent": round(((end / STARTING_BUDGET) ** (365.25 / elapsed_days) - 1) * 100, 4),
        "max_drawdown_percent": round(float((curve / peak - 1).min() * 100), 4),
        "exit_counts": reasons,
    }


def main():
    bars = load_bars()
    validation = prepare_predictions(bars, "validation")
    test = prepare_predictions(bars, "test")
    test_dates = test.TargetDate.nunique()
    complete_test_symbols = sorted(
        test.groupby("Symbol").TargetDate.nunique().loc[lambda x: x == test_dates].index
    )
    validation_dates = validation.TargetDate.nunique()
    complete_validation_symbols = sorted(
        validation.groupby("Symbol").TargetDate.nunique().loc[lambda x: x == validation_dates].index
    )
    tune_symbols = sorted(set(complete_test_symbols) & set(complete_validation_symbols))

    signal_columns = {
        "CNN": ("CNNPrediction", "CNNPrediction"),
        "LSTM": ("LSTMPrediction", "LSTMPrediction"),
        "Transformer": ("TransformerPrediction", "TransformerPrediction"),
    }
    chosen_thresholds = {}
    validation_selection = {}
    for name, (column, _) in signal_columns.items():
        candidates = []
        for cutoff in ENTRY_THRESHOLDS:
            dates, equity, reasons = simulate(validation, tune_symbols, column, cutoff)
            candidates.append((equity[-1], cutoff, dates, equity, reasons))
        best = max(candidates, key=lambda x: (x[0], x[1]))
        chosen_thresholds[name] = best[1]
        validation_selection[name] = {
            "entry_threshold_percent": best[1] * 100,
            "validation_ending_budget": round(float(best[0]), 2),
        }

    test_three = ["EL", "RTX", "WEC"]
    if not set(test_three).issubset(set(complete_test_symbols)):
        test_three = random.Random(SEED).sample(complete_test_symbols, 3)
    portfolios = []
    equity_paths = {}
    for name, (column, _) in signal_columns.items():
        cutoff = chosen_thresholds[name]
        for label, symbols in (("Three-stock sample", test_three),
                               ("All complete stocks", complete_test_symbols)):
            dates, equity, reasons = simulate(test, symbols, column, cutoff)
            strategy_name = f"{label}: {name} ATR stop/target"
            portfolios.append(metrics(strategy_name, equity, dates, reasons))
            equity_paths[strategy_name] = equity[1:]
    for label, symbols in (("Three-stock sample", test_three),
                           ("All complete stocks", complete_test_symbols)):
        equity = buy_hold_equity(test, symbols)
        dates = sorted(test[test.Symbol.isin(symbols)].TargetDate.unique())
        strategy_name = f"{label}: buy-and-hold"
        portfolios.append(metrics(strategy_name, equity, dates))
        equity_paths[strategy_name] = equity[1:]

    result = {
        "test_start": str(test.TargetDate.min().date()),
        "test_end": str(test.TargetDate.max().date()),
        "test_dates": test_dates,
        "three_stock_sample": test_three,
        "all_complete_stock_count": len(complete_test_symbols),
        "validation_threshold_selection": validation_selection,
        "candidate_thresholds_percent": [x * 100 for x in ENTRY_THRESHOLDS],
        "stop_loss_atr_multiple": STOP_ATR,
        "take_profit_atr_multiple": TARGET_ATR,
        "atr_period_days": ATR_PERIOD,
        "consecutive_negative_signals_to_exit": NEGATIVE_DAYS_TO_EXIT,
        "fees": "None. No slippage, taxes, borrowing costs, or interest on cash.",
        "execution": "Signal formed using data through the prior close; entry and signal exits at target-day open. ATR is calculated through the prior close. Stop/target use adjusted daily OHLC; if both are touched, stop is assumed first. Gap-through exits fill at the opening price.",
        "notes": [
            "The predicted target is next-day open-to-close return. Holding across dates adds overnight exposure, which is not directly predicted.",
            "Entry cutoff was chosen on validation by ending portfolio value; test results are exploratory and the test period was previously inspected.",
            "Daily OHLC cannot identify the intraday order when stop and target are both touched; this simulation uses the conservative stop-first assumption.",
        ],
        "strategies": portfolios,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    dates = sorted(test.TargetDate.unique())
    daily = pd.DataFrame({"TargetDate": [str(pd.Timestamp(x).date()) for x in dates]})
    for name, values in equity_paths.items():
        daily[name] = values
    daily.to_csv(OUT_DIR / "daily_equity.csv", index=False)
    pd.DataFrame(portfolios).to_csv(OUT_DIR / "strategy_metrics.csv", index=False)

    report = [
        "# ATR stop/target model-signal backtest", "",
        f"**Test:** {result['test_start']} to {result['test_end']} ({test_dates} trading days)",
        f"**Three-stock sample:** {', '.join(test_three)}; **all-stock universe:** {len(complete_test_symbols)} complete stocks",
        "**Costs:** no fees, slippage, taxes, borrowing costs, or cash interest.", "",
        "## Rules", "",
        "For each model, enter at the next open when its predicted return exceeds an entry cutoff selected on validation. Hold through one negative forecast; exit at the next open after two consecutive negative forecasts. Also exit at a fixed stop-loss 1 ATR below entry or take-profit 2 ATR above entry, using 14-day ATR known at entry. After an exit, require a fresh qualifying positive signal to re-enter. No short positions are used.", "",
        "The test-period buy-and-hold benchmark buys at the first test-day adjusted open and holds through the final adjusted close. All portfolios start at $10,000 and divide capital equally among included stocks.", "",
        "## Validation-selected entry cutoffs", "",
        "| Model | Entry cutoff | Validation ending budget |", "|---|---:|---:|",
    ]
    for name, choice in validation_selection.items():
        report.append(f"| {name} | {choice['entry_threshold_percent']:.2f}% | ${choice['validation_ending_budget']:,.2f} |")
    report += ["", "## Test results", "",
               "| Strategy | Ending budget | P/L | Return | Max drawdown | Exit counts (SL / TP / 2 negative / end) |",
               "|---|---:|---:|---:|---:|---|"]
    for row in portfolios:
        r = row.get("exit_counts") or {}
        exit_text = f"{r.get('stop_loss',0)} / {r.get('take_profit',0)} / {r.get('two_negative_signals',0)} / {r.get('end_of_period',0)}"
        report.append(f"| {row['strategy']} | ${row['ending_budget']:,.2f} | ${row['profit_dollars']:,.2f} | {row['total_return_percent']:.2f}% | {row['max_drawdown_percent']:.2f}% | {exit_text} |")
    report += ["", "## Limitations", "",
               "The forecast target is next-day open-to-close return, while positions held for multiple days also earn overnight returns that the model was not trained to predict. Daily OHLC data cannot show the order of stop and target hits within a day; when both are touched, the backtest assumes the stop happened first. Test results are exploratory because this period was previously inspected. The no-fee results are not live-trading estimates."]
    (OUT_DIR / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(pd.DataFrame(portfolios)[["strategy", "ending_budget", "profit_dollars",
                                   "total_return_percent", "max_drawdown_percent", "exit_counts"]].to_string(index=False))
    print("Validation thresholds (%):", {k: round(v * 100, 3) for k, v in chosen_thresholds.items()})
    print("Saved results to", OUT_DIR)


if __name__ == "__main__":
    main()
