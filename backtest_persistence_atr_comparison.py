"""Compare prior-day persistence with the latest ATR-managed model strategy."""
import json
from pathlib import Path

import pandas as pd

import backtest_atr_signal_strategy as atr


ROOT = Path(__file__).resolve().parent
PRED_ROOT = ROOT / "outputs" / "direction_magnitude_loss"
ATR_DIR = PRED_ROOT / "atr_strategy"
BALANCED_DIR = ATR_DIR / "balanced_scenarios"
OUT_DIR = ATR_DIR / "persistence_comparison"


def add_persistence_signal(panel):
    bars = pd.read_csv(ROOT / "data" / "sp500_stocks_updated_2026-12-06.csv",
                       parse_dates=["Date"]).sort_values(["Symbol", "Date"])
    bars["PriorSessionReturn"] = bars["Close"] / bars["Open"] - 1
    bars["TargetDate"] = bars.groupby("Symbol")["Date"].shift(-1)
    prior = bars.dropna(subset=["TargetDate"])[["Symbol", "TargetDate", "PriorSessionReturn"]]
    return panel.merge(prior, on=["Symbol", "TargetDate"], how="inner", validate="one_to_one")


def main():
    bars = atr.load_bars()
    validation = add_persistence_signal(atr.prepare_predictions(bars, "validation"))
    test = add_persistence_signal(atr.prepare_predictions(bars, "test"))
    test_date_count = test.TargetDate.nunique()
    complete_test = sorted(
        test.groupby("Symbol").TargetDate.nunique().loc[lambda x: x == test_date_count].index
    )
    validation_date_count = validation.TargetDate.nunique()
    complete_val = sorted(
        validation.groupby("Symbol").TargetDate.nunique().loc[lambda x: x == validation_date_count].index
    )
    tune_symbols = sorted(set(complete_test) & set(complete_val))

    previous_summary = json.loads((ATR_DIR / "summary.json").read_text(encoding="utf-8"))
    model_cutoffs = {model: item["entry_threshold_percent"] / 100
                     for model, item in previous_summary["validation_threshold_selection"].items()}
    candidate_cutoffs = atr.ENTRY_THRESHOLDS
    val_choices = []
    for cutoff in candidate_cutoffs:
        dates, equity, reasons = atr.simulate(
            validation, tune_symbols, "PriorSessionReturn", cutoff
        )
        val_choices.append((equity[-1], cutoff))
    _, prior_cutoff = max(val_choices, key=lambda item: (item[0], item[1]))
    validation_prior_end = max(val_choices)[0]

    full_rows = []
    full_date_list = sorted(test.TargetDate.unique())
    for model, column in (("CNN", "CNNPrediction"), ("LSTM", "LSTMPrediction"),
                          ("Transformer", "TransformerPrediction"),
                          ("Previous-day baseline", "PriorSessionReturn")):
        cutoff = prior_cutoff if model == "Previous-day baseline" else model_cutoffs[model]
        dates, equity, reasons = atr.simulate(test, complete_test, column, cutoff)
        full_rows.append(atr.metrics(model, equity, dates, reasons))
        full_rows[-1]["entry_threshold_percent"] = cutoff * 100
    bh_equity = atr.buy_hold_equity(test, complete_test)
    full_rows.append(atr.metrics("Buy-and-hold", bh_equity, full_date_list))
    full_frame = pd.DataFrame(full_rows)

    model_cases_path = BALANCED_DIR / "balanced_window_results.csv"
    model_cases = pd.read_csv(model_cases_path)
    cases = model_cases.drop_duplicates("case_id")[
        ["case_id", "Symbol", "start_date", "end_date", "scenario", "buy_hold_return_percent"]
    ]
    baseline_cases = []
    for case in cases.to_dict("records"):
        start = pd.Timestamp(case["start_date"])
        end = pd.Timestamp(case["end_date"])
        window = test[(test.Symbol == case["Symbol"]) &
                      (test.TargetDate >= start) & (test.TargetDate <= end)].copy()
        dates, equity, reasons = atr.simulate(
            window, [case["Symbol"]], "PriorSessionReturn", prior_cutoff
        )
        strategy_return = (equity[-1] / atr.STARTING_BUDGET - 1) * 100
        buy_hold_return = float(window.iloc[-1].AdjClose / window.iloc[0].AdjOpen - 1) * 100
        baseline_cases.append({
            **case,
            "model": "Previous-day baseline",
            "entry_threshold_percent": prior_cutoff * 100,
            "strategy_return_percent": strategy_return,
            "buy_hold_return_percent": buy_hold_return,
            "excess_vs_buy_hold_percentage_points": strategy_return - buy_hold_return,
            "beat_buy_hold": strategy_return > buy_hold_return,
            "stop_loss_exits": reasons["stop_loss"],
            "take_profit_exits": reasons["take_profit"],
            "negative_signal_exits": reasons["two_negative_signals"],
        })
    cases_frame = pd.concat([model_cases, pd.DataFrame(baseline_cases)], ignore_index=True)
    scenario_summary = cases_frame.groupby(["scenario", "model"], as_index=False).agg(
        cases=("case_id", "nunique"),
        mean_strategy_return_percent=("strategy_return_percent", "mean"),
        median_strategy_return_percent=("strategy_return_percent", "median"),
        mean_buy_hold_return_percent=("buy_hold_return_percent", "mean"),
        mean_excess_percentage_points=("excess_vs_buy_hold_percentage_points", "mean"),
        median_excess_percentage_points=("excess_vs_buy_hold_percentage_points", "median"),
        cases_beating_buy_hold=("beat_buy_hold", "sum"),
    )
    scenario_summary["share_beating_buy_hold_percent"] = (
        100 * scenario_summary.cases_beating_buy_hold / scenario_summary.cases
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    full_frame.to_csv(OUT_DIR / "full_period_metrics.csv", index=False)
    cases_frame.to_csv(OUT_DIR / "balanced_window_results.csv", index=False)
    scenario_summary.to_csv(OUT_DIR / "balanced_scenario_summary.csv", index=False)
    result = {
        "test_start": str(test.TargetDate.min().date()),
        "test_end": str(test.TargetDate.max().date()),
        "complete_stock_count": len(complete_test),
        "previous_day_baseline_definition": "Use the previous session's unadjusted close/open - 1 return to predict the target day's open-to-close return, matching the training code's persistence baseline.",
        "previous_day_validation_selected_entry_threshold_percent": prior_cutoff * 100,
        "previous_day_validation_ending_budget": validation_prior_end,
        "strategy": "Same 14-day ATR process: 1 ATR stop, 2 ATR target, exit after two consecutive negative forecasts; entry cutoff selected on validation.",
        "balanced_window_count_per_scenario": int(
            cases_frame.drop_duplicates("case_id").scenario.value_counts().min()
        ),
        "full_period_results": full_rows,
        "balanced_scenario_results": scenario_summary.to_dict("records"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    report = [
        "# Previous-day baseline versus models: ATR strategy", "",
        f"**Test period:** {result['test_start']} to {result['test_end']}; {len(complete_test)} complete-coverage stocks.",
        f"**Previous-day baseline:** predicts today's open-to-close return using yesterday's close/open - 1 return. Its entry cutoff ({prior_cutoff * 100:.2f}%) was selected on validation.",
        "**Trading rules for every signal:** enter if forecast exceeds its validation-selected cutoff; 1x ATR stop; 2x ATR target; exit after two consecutive negative forecasts. No fees or slippage.", "",
        "## Full test period", "",
        "| Signal | Ending value | Return | Max drawdown |", "|---|---:|---:|---:|",
    ]
    for row in full_rows:
        report.append(f"| {row['strategy']} | ${row['ending_budget']:,.2f} | {row['total_return_percent']:+.2f}% | {row['max_drawdown_percent']:.2f}% |")
    report += ["", "## Equal-count 20-day scenarios", "",
               "Each model and the previous-day baseline are evaluated on the same 646 rising, 646 falling, and 646 flat/choppy stock-windows used in the preceding balanced analysis.", "",
               "| Scenario | Signal | Mean return | Buy-and-hold mean | Mean difference | Beat hold |", "|---|---|---:|---:|---:|---:|"]
    for row in scenario_summary.sort_values(["scenario", "model"]).itertuples(index=False):
        report.append(f"| {row.scenario} | {row.model} | {row.mean_strategy_return_percent:+.2f}% | {row.mean_buy_hold_return_percent:+.2f}% | {row.mean_excess_percentage_points:+.2f} pp | {row.cases_beating_buy_hold}/{row.cases} ({row.share_beating_buy_hold_percent:.1f}%) |")
    report += ["", "Results are exploratory: the test period has been inspected previously, scenario classes use realized outcomes, and stock-windows are correlated. The daily model target is open-to-close, but positions held across days also earn overnight returns. Costs are excluded."]
    (OUT_DIR / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Validation-selected previous-day cutoff:", round(prior_cutoff * 100, 3), "%")
    print("Full-period comparison:")
    print(full_frame[["strategy", "ending_budget", "total_return_percent", "max_drawdown_percent"]].to_string(index=False))
    print("\nBalanced scenario comparison:")
    print(scenario_summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nSaved comparison to", OUT_DIR)


if __name__ == "__main__":
    main()
