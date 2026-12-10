# Stock Price Prediction with Deep Learning

This project compares a shared 1D CNN, LSTM, and Transformer for predicting next-day open-to-close returns from 30-day windows of stock price and volume features. It also evaluates Random Forest, SMA 10/50, previous-day, and buy-and-hold baselines.

## Data

The dataset is based on Kaggle's [S&P 500 Stocks (daily updated)](https://www.kaggle.com/datasets/andrewmvd/sp-500-stocks), supplemented with public historical records. Place `sp500_stocks_updated_2026-12-06.csv` in the `data/` directory before running the scripts. Local data and experiment outputs are excluded from Git.

## Run

From the repository directory, with Python and the required packages installed:

```bash
python train_cnn.py
python train_lstm.py
python train_transformer.py
```

Additional scripts run baseline comparisons, ablations, and trading simulations. They use the local data and/or generated files in `outputs/`.

## Main result

On the chronological test set, neural models achieved about 1.24% MAE, compared with 1.80% for the previous-day baseline. In balanced 20-day market-scenario windows, CNN and Transformer strategies averaged 0.50% and 0.46%, respectively. Results vary by evaluation setting; see the project report for details.
