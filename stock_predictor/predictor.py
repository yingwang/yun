"""
High-level prediction interface for stock market forecasting.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import os

from .data_fetcher import StockDataFetcher
from .feature_engineering import FeatureEngineer
from .model import StockPredictor


class StockMarketPredictor:
    """
    Complete stock market prediction system.
    Combines data fetching, feature engineering, and ML models.
    """

    def __init__(self, model_dir: str = "models"):
        """
        Initialize the stock market predictor.

        Args:
            model_dir: Directory to save/load models
        """
        self.data_fetcher = StockDataFetcher()
        self.feature_engineer = FeatureEngineer()
        self.model_dir = model_dir

        # Create model directory if it doesn't exist
        os.makedirs(model_dir, exist_ok=True)

        # Models for different prediction tasks
        self.trend_model = None  # Classification model for trend prediction
        self.price_model = None  # Regression model for price prediction

    def train_models(
        self,
        ticker: str,
        period: str = "5y",
        prediction_horizon: int = 5,
        algorithm: str = "xgboost"
    ):
        """
        Train both trend and price prediction models.

        Args:
            ticker: Stock ticker symbol
            period: Historical data period
            prediction_horizon: Days ahead to predict (1=next day, 5=next week, etc.)
            algorithm: ML algorithm to use ('random_forest', 'xgboost', 'gradient_boosting')
        """
        print(f"Fetching data for {ticker}...")
        df = self.data_fetcher.fetch_stock_data(ticker, period=period)

        print(f"Engineering features...")
        df = self.feature_engineer.prepare_features(
            df,
            prediction_horizon=prediction_horizon,
            include_lags=True
        )

        print(f"Total samples after feature engineering: {len(df)}")

        # Get feature columns
        feature_cols = self.feature_engineer.get_feature_columns(df)

        # Train trend classification model
        print("\n" + "="*60)
        print("Training TREND prediction model (classification)")
        print("="*60)

        self.trend_model = StockPredictor(model_type='classification')
        X_train, X_test, y_train, y_test = self.trend_model.prepare_data(
            df,
            feature_cols,
            f'Future_direction_{prediction_horizon}d',
            test_size=0.2
        )

        if algorithm == 'random_forest':
            self.trend_model.train_random_forest(X_train, y_train)
        elif algorithm == 'xgboost':
            self.trend_model.train_xgboost(X_train, y_train)
        elif algorithm == 'gradient_boosting':
            self.trend_model.train_gradient_boosting(X_train, y_train)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        trend_metrics = self.trend_model.evaluate(X_test, y_test)

        # Train price regression model
        print("\n" + "="*60)
        print("Training PRICE prediction model (regression)")
        print("="*60)

        self.price_model = StockPredictor(model_type='regression')
        X_train, X_test, y_train, y_test = self.price_model.prepare_data(
            df,
            feature_cols,
            f'Future_return_{prediction_horizon}d',
            test_size=0.2
        )

        if algorithm == 'random_forest':
            self.price_model.train_random_forest(X_train, y_train)
        elif algorithm == 'xgboost':
            self.price_model.train_xgboost(X_train, y_train)
        elif algorithm == 'gradient_boosting':
            self.price_model.train_gradient_boosting(X_train, y_train)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        price_metrics = self.price_model.evaluate(X_test, y_test)

        # Save models
        trend_model_path = os.path.join(self.model_dir, f"{ticker}_trend_{prediction_horizon}d.pkl")
        price_model_path = os.path.join(self.model_dir, f"{ticker}_price_{prediction_horizon}d.pkl")

        self.trend_model.save_model(trend_model_path)
        self.price_model.save_model(price_model_path)

        print("\n" + "="*60)
        print("TRAINING COMPLETE")
        print("="*60)

        return {
            'trend_metrics': trend_metrics,
            'price_metrics': price_metrics
        }

    def predict_stock(
        self,
        ticker: str,
        prediction_horizon: int = 5,
        use_saved_model: bool = True
    ) -> Dict:
        """
        Make predictions for a stock.

        Args:
            ticker: Stock ticker symbol
            prediction_horizon: Days ahead to predict
            use_saved_model: Whether to load saved models or train new ones

        Returns:
            Dictionary with predictions and probabilities
        """
        # Load models if requested
        if use_saved_model:
            trend_model_path = os.path.join(self.model_dir, f"{ticker}_trend_{prediction_horizon}d.pkl")
            price_model_path = os.path.join(self.model_dir, f"{ticker}_price_{prediction_horizon}d.pkl")

            if os.path.exists(trend_model_path) and os.path.exists(price_model_path):
                print(f"Loading saved models for {ticker}...")
                self.trend_model = StockPredictor(model_type='classification')
                self.price_model = StockPredictor(model_type='regression')

                self.trend_model.load_model(trend_model_path)
                self.price_model.load_model(price_model_path)
            else:
                print(f"No saved models found for {ticker}. Training new models...")
                self.train_models(ticker, prediction_horizon=prediction_horizon)
        else:
            print(f"Training new models for {ticker}...")
            self.train_models(ticker, prediction_horizon=prediction_horizon)

        # Fetch latest data
        print(f"\nFetching latest data for {ticker}...")
        df = self.data_fetcher.fetch_stock_data(ticker, period="1y")

        # Prepare features (without targets)
        df_features = self.feature_engineer.add_technical_indicators(df)
        df_features = self.feature_engineer.add_price_features(df_features)
        df_features = self.feature_engineer.add_lag_features(df_features)
        df_features = df_features.dropna()

        # Get the latest data point
        latest_data = df_features.iloc[-1:]
        feature_cols = self.trend_model.feature_columns

        X_latest = latest_data[feature_cols].values

        # Make predictions
        trend_pred = self.trend_model.predict(X_latest)[0]
        trend_proba = self.trend_model.predict_proba(X_latest)[0]

        price_return_pred = self.price_model.predict(X_latest)[0]

        # Get current price
        current_price = df['Close'].iloc[-1]
        predicted_price = current_price * (1 + price_return_pred)

        # Get class labels and probabilities
        if hasattr(self.trend_model, 'label_encoder'):
            classes = self.trend_model.label_encoder.classes_
        else:
            classes = [0, 1]  # Binary classification

        trend_probabilities = dict(zip(classes, trend_proba))

        # Categorize the predicted return
        if price_return_pred >= 0.10:
            trend_category = "Strong Up (+10%+)"
        elif price_return_pred >= 0.05:
            trend_category = "Up (+5% to +10%)"
        elif price_return_pred >= 0.02:
            trend_category = "Slight Up (+2% to +5%)"
        elif price_return_pred >= -0.02:
            trend_category = "Neutral (-2% to +2%)"
        elif price_return_pred >= -0.05:
            trend_category = "Slight Down (-2% to -5%)"
        elif price_return_pred >= -0.10:
            trend_category = "Down (-5% to -10%)"
        else:
            trend_category = "Strong Down (-10%+)"

        # Create prediction summary
        prediction = {
            'ticker': ticker,
            'current_price': current_price,
            'current_date': df['Date'].iloc[-1],
            'prediction_horizon_days': prediction_horizon,
            'predicted_direction': trend_pred,
            'direction_probabilities': trend_probabilities,
            'predicted_return_pct': price_return_pred * 100,
            'predicted_price': predicted_price,
            'trend_category': trend_category,
            'confidence': max(trend_proba) * 100
        }

        return prediction

    def print_prediction(self, prediction: Dict):
        """
        Print prediction in a readable format.

        Args:
            prediction: Prediction dictionary
        """
        print("\n" + "="*60)
        print(f"STOCK PREDICTION: {prediction['ticker']}")
        print("="*60)
        print(f"Current Price: ${prediction['current_price']:.2f}")
        print(f"Current Date: {prediction['current_date']}")
        print(f"Prediction Horizon: {prediction['prediction_horizon_days']} days")
        print("\n" + "-"*60)
        print("PREDICTIONS:")
        print("-"*60)
        print(f"Direction: {prediction['predicted_direction']}")
        print(f"Trend Category: {prediction['trend_category']}")
        print(f"Predicted Return: {prediction['predicted_return_pct']:.2f}%")
        print(f"Predicted Price: ${prediction['predicted_price']:.2f}")
        print(f"Confidence: {prediction['confidence']:.2f}%")
        print("\n" + "-"*60)
        print("DIRECTION PROBABILITIES:")
        print("-"*60)
        for direction, prob in prediction['direction_probabilities'].items():
            print(f"{direction}: {prob*100:.2f}%")
        print("="*60 + "\n")

    def compare_stocks(
        self,
        tickers: List[str],
        prediction_horizon: int = 5
    ) -> pd.DataFrame:
        """
        Compare predictions for multiple stocks.

        Args:
            tickers: List of stock ticker symbols
            prediction_horizon: Days ahead to predict

        Returns:
            DataFrame with predictions for all stocks
        """
        predictions = []

        for ticker in tickers:
            try:
                pred = self.predict_stock(ticker, prediction_horizon)
                predictions.append({
                    'Ticker': pred['ticker'],
                    'Current Price': pred['current_price'],
                    'Predicted Price': pred['predicted_price'],
                    'Predicted Return %': pred['predicted_return_pct'],
                    'Trend': pred['trend_category'],
                    'Confidence %': pred['confidence']
                })
            except Exception as e:
                print(f"Error predicting {ticker}: {str(e)}")

        return pd.DataFrame(predictions)
