"""
Example script showing custom usage and different prediction horizons.
"""

from stock_predictor.predictor import StockMarketPredictor


def predict_different_horizons(ticker: str):
    """
    Make predictions for different time horizons.
    """
    predictor = StockMarketPredictor(model_dir="models")

    horizons = {
        1: "Next Day",
        5: "Next Week",
        21: "Next Month",
        63: "Next Quarter"
    }

    print(f"\nPredictions for {ticker} at different time horizons:")
    print("="*80)

    for days, description in horizons.items():
        print(f"\n{description} ({days} trading days):")
        print("-"*80)

        try:
            prediction = predictor.predict_stock(
                ticker=ticker,
                prediction_horizon=days,
                use_saved_model=False  # Train new model for each horizon
            )

            print(f"Current Price: ${prediction['current_price']:.2f}")
            print(f"Predicted Price: ${prediction['predicted_price']:.2f}")
            print(f"Expected Return: {prediction['predicted_return_pct']:.2f}%")
            print(f"Trend: {prediction['trend_category']}")
            print(f"Confidence: {prediction['confidence']:.2f}%")

        except Exception as e:
            print(f"Error: {str(e)}")


def train_multiple_stocks():
    """
    Train models for multiple stocks.
    """
    predictor = StockMarketPredictor(model_dir="models")

    # Popular tech stocks
    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA", "TSLA"]

    print("Training models for multiple stocks...")
    print("="*80)

    for ticker in tickers:
        print(f"\nTraining {ticker}...")
        try:
            predictor.train_models(
                ticker=ticker,
                period="3y",
                prediction_horizon=5,
                algorithm="xgboost"
            )
            print(f"✓ {ticker} models trained successfully")
        except Exception as e:
            print(f"✗ Error training {ticker}: {str(e)}")


def main():
    # Example 1: Different time horizons for one stock
    print("\n" + "="*80)
    print("EXAMPLE 1: Different Time Horizons")
    print("="*80)
    predict_different_horizons("AAPL")

    # Example 2: Train models for multiple stocks
    print("\n\n" + "="*80)
    print("EXAMPLE 2: Train Multiple Stocks")
    print("="*80)
    train_multiple_stocks()


if __name__ == "__main__":
    # Run example 1 only (comment/uncomment as needed)
    predict_different_horizons("GOOG")

    # Uncomment to run all examples
    # main()
