"""
Example script for making stock predictions.
"""

from stock_predictor.predictor import StockMarketPredictor


def main():
    # Initialize predictor
    predictor = StockMarketPredictor(model_dir="models")

    # Make prediction for a single stock
    print("Single Stock Prediction Example")
    print("="*60)

    ticker = "GOOG"
    prediction = predictor.predict_stock(
        ticker=ticker,
        prediction_horizon=5,  # 5 days (1 week)
        use_saved_model=True  # Use previously trained model
    )

    predictor.print_prediction(prediction)

    # Compare multiple stocks
    print("\n\nMultiple Stock Comparison Example")
    print("="*60)

    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "TSLA"]
    comparison = predictor.compare_stocks(tickers, prediction_horizon=5)

    print("\nStock Comparison (5-day prediction):")
    print(comparison.to_string(index=False))

    # Sort by predicted return
    print("\n\nTop Performers (by predicted return):")
    top_performers = comparison.sort_values('Predicted Return %', ascending=False)
    print(top_performers.to_string(index=False))


if __name__ == "__main__":
    main()
