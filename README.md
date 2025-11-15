# Stock Market Prediction ML Model

A machine learning system for predicting US stock market trends and prices using historical data.

## Features

- **Free Historical Data**: Uses yfinance to fetch historical stock data from Yahoo Finance
- **Advanced Feature Engineering**: Creates 50+ technical indicators and features
- **Multiple ML Algorithms**: Supports Random Forest, XGBoost, and Gradient Boosting
- **Dual Prediction Models**:
  - **Trend Classification**: Predicts if stock will go up or down
  - **Price Regression**: Predicts the exact price/return percentage
- **Flexible Time Horizons**: Predict next day, week, month, quarter, or year
- **Probability Estimates**: Get confidence scores for predictions
- **Multi-Stock Comparison**: Compare predictions across multiple stocks

## Installation

1. Clone the repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

### Training a Model

```python
from stock_predictor.predictor import StockMarketPredictor

# Initialize predictor
predictor = StockMarketPredictor(model_dir="models")

# Train models for Google stock
predictor.train_models(
    ticker="GOOG",
    period="5y",  # Use 5 years of historical data
    prediction_horizon=5,  # Predict 5 days (1 week) ahead
    algorithm="xgboost"
)
```

### Making Predictions

```python
# Make prediction for a stock
prediction = predictor.predict_stock(
    ticker="GOOG",
    prediction_horizon=5,  # 5 days ahead
    use_saved_model=True  # Use previously trained model
)

# Print formatted prediction
predictor.print_prediction(prediction)
```

Output example:
```
============================================================
STOCK PREDICTION: GOOG
============================================================
Current Price: $142.50
Current Date: 2024-01-15
Prediction Horizon: 5 days

------------------------------------------------------------
PREDICTIONS:
------------------------------------------------------------
Direction: 1 (Up)
Trend Category: Slight Up (+2% to +5%)
Predicted Return: 3.25%
Predicted Price: $147.13
Confidence: 68.50%

------------------------------------------------------------
DIRECTION PROBABILITIES:
------------------------------------------------------------
Down (0): 31.50%
Up (1): 68.50%
============================================================
```

### Comparing Multiple Stocks

```python
# Compare predictions for multiple stocks
tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "TSLA"]
comparison = predictor.compare_stocks(tickers, prediction_horizon=5)
print(comparison)
```

## Project Structure

```
yun/
├── stock_predictor/
│   ├── __init__.py
│   ├── data_fetcher.py          # Fetch historical stock data
│   ├── feature_engineering.py   # Create technical indicators
│   ├── model.py                 # ML model training and prediction
│   └── predictor.py             # High-level prediction interface
├── models/                      # Saved trained models
├── example_train.py            # Example: Training models
├── example_predict.py          # Example: Making predictions
├── example_custom.py           # Example: Custom usage
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Examples

### Example 1: Train and Predict (example_train.py)

```bash
python example_train.py
```

Trains models for GOOG stock and shows feature importance.

### Example 2: Make Predictions (example_predict.py)

```bash
python example_predict.py
```

Makes predictions for a single stock and compares multiple stocks.

### Example 3: Custom Usage (example_custom.py)

```bash
python example_custom.py
```

Shows predictions for different time horizons and batch training.

## Prediction Horizons

You can predict different time periods:

- **Next Day**: `prediction_horizon=1`
- **Next Week**: `prediction_horizon=5` (5 trading days)
- **Next Month**: `prediction_horizon=21` (21 trading days)
- **Next Quarter**: `prediction_horizon=63` (63 trading days)
- **Next Year**: `prediction_horizon=252` (252 trading days)

## Algorithms

The system supports three ML algorithms:

1. **XGBoost** (default, recommended)
   - Fast and accurate
   - Good for both classification and regression
   - Handles complex patterns well

2. **Random Forest**
   - Robust and interpretable
   - Good for feature importance analysis
   - Less prone to overfitting

3. **Gradient Boosting**
   - High accuracy for classification
   - Good for trend prediction

## Technical Indicators

The system creates 50+ features including:

- **Moving Averages**: SMA (5, 10, 20, 50, 200 days), EMA (12, 26 days)
- **MACD**: MACD line, signal line, histogram
- **RSI**: Relative Strength Index
- **Bollinger Bands**: Upper, lower, middle bands, width
- **Stochastic Oscillator**: %K and %D
- **ATR**: Average True Range (volatility)
- **Volume Indicators**: Volume ratios, moving averages
- **Price Features**: Returns, volatility, price changes
- **Lag Features**: Historical values at different time points

## Trend Categories

The system categorizes predictions into:

- **Strong Up**: +10% or more
- **Up**: +5% to +10%
- **Slight Up**: +2% to +5%
- **Neutral**: -2% to +2%
- **Slight Down**: -2% to -5%
- **Down**: -5% to -10%
- **Strong Down**: -10% or less

## Model Persistence

Trained models are automatically saved to the `models/` directory with filenames like:
- `{TICKER}_trend_{HORIZON}d.pkl` - Trend classification model
- `{TICKER}_price_{HORIZON}d.pkl` - Price regression model

You can reuse these models without retraining by setting `use_saved_model=True`.

## Limitations and Disclaimers

⚠️ **IMPORTANT**: This is an educational project. Stock market prediction is extremely difficult and uncertain.

- Past performance does not guarantee future results
- Models may not account for sudden market events, news, or economic changes
- Always do your own research before making investment decisions
- This tool should NOT be used as the sole basis for trading decisions
- Consider consulting with a financial advisor

## Advanced Usage

### Custom Feature Engineering

```python
from stock_predictor.data_fetcher import StockDataFetcher
from stock_predictor.feature_engineering import FeatureEngineer

fetcher = StockDataFetcher()
engineer = FeatureEngineer()

# Fetch data
df = fetcher.fetch_stock_data("AAPL", period="5y")

# Add custom features
df = engineer.add_technical_indicators(df)
df = engineer.add_price_features(df)
df = engineer.add_lag_features(df, lags=[1, 2, 3, 5, 10])

# Create targets
df = engineer.create_target_variables(df, horizon=5)
```

### Custom Model Training

```python
from stock_predictor.model import StockPredictor

# Create and train a custom model
model = StockPredictor(model_type='classification')

X_train, X_test, y_train, y_test = model.prepare_data(
    df, feature_cols, target_col, test_size=0.2
)

# Train with custom parameters
model.train_xgboost(
    X_train, y_train,
    n_estimators=200,
    max_depth=8,
    learning_rate=0.05
)

# Evaluate
metrics = model.evaluate(X_test, y_test)

# Get feature importance
importance = model.get_feature_importance(top_n=20)
```

## Data Sources

- **Yahoo Finance** (via yfinance): Free historical stock data
  - OHLCV data (Open, High, Low, Close, Volume)
  - Adjusted close prices
  - Stock splits and dividends
  - Available for all US stocks

## Contributing

Feel free to contribute improvements:
- Better feature engineering
- Additional ML algorithms
- Improved evaluation metrics
- Better visualization
- Documentation improvements

## License

MIT License - feel free to use for educational purposes.

## Acknowledgments

- **yfinance**: For providing free access to Yahoo Finance data
- **ta (Technical Analysis Library)**: For technical indicator implementations
- **scikit-learn**: For ML algorithms and utilities
- **XGBoost**: For gradient boosting implementation
