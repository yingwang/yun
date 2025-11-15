"""
Example script for training stock prediction models.
"""

from stock_predictor.predictor import StockMarketPredictor


def main():
    # Initialize predictor
    predictor = StockMarketPredictor(model_dir="models")

    # Train models for a stock
    ticker = "GOOG"  # Google
    print(f"Training models for {ticker}...")

    # Train for 1 week (5 trading days) predictions
    predictor.train_models(
        ticker=ticker,
        period="5y",  # Use 5 years of historical data
        prediction_horizon=5,  # Predict 5 days (1 week) ahead
        algorithm="xgboost"  # Options: 'random_forest', 'xgboost', 'gradient_boosting'
    )

    print("\n" + "="*60)
    print("Feature Importance - Trend Model")
    print("="*60)
    importance = predictor.trend_model.get_feature_importance(top_n=15)
    print(importance.to_string(index=False))

    print("\n" + "="*60)
    print("Feature Importance - Price Model")
    print("="*60)
    importance = predictor.price_model.get_feature_importance(top_n=15)
    print(importance.to_string(index=False))


if __name__ == "__main__":
    main()
