"""
Feature engineering module for creating technical indicators and features.
"""

import pandas as pd
import numpy as np
from ta import add_all_ta_features
from ta.trend import MACD, EMAIndicator, SMAIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange


class FeatureEngineer:
    """Creates technical indicators and features for stock prediction."""

    def __init__(self):
        """Initialize the feature engineer."""
        pass

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical indicators to the dataframe.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with added technical indicators
        """
        df = df.copy()

        # Ensure we have the required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        # Moving Averages
        df['SMA_5'] = SMAIndicator(close=df['Close'], window=5).sma_indicator()
        df['SMA_10'] = SMAIndicator(close=df['Close'], window=10).sma_indicator()
        df['SMA_20'] = SMAIndicator(close=df['Close'], window=20).sma_indicator()
        df['SMA_50'] = SMAIndicator(close=df['Close'], window=50).sma_indicator()
        df['SMA_200'] = SMAIndicator(close=df['Close'], window=200).sma_indicator()

        df['EMA_12'] = EMAIndicator(close=df['Close'], window=12).ema_indicator()
        df['EMA_26'] = EMAIndicator(close=df['Close'], window=26).ema_indicator()

        # MACD
        macd = MACD(close=df['Close'])
        df['MACD'] = macd.macd()
        df['MACD_signal'] = macd.macd_signal()
        df['MACD_diff'] = macd.macd_diff()

        # RSI
        df['RSI'] = RSIIndicator(close=df['Close'], window=14).rsi()

        # Bollinger Bands
        bollinger = BollingerBands(close=df['Close'], window=20, window_dev=2)
        df['BB_high'] = bollinger.bollinger_hband()
        df['BB_low'] = bollinger.bollinger_lband()
        df['BB_mid'] = bollinger.bollinger_mavg()
        df['BB_width'] = bollinger.bollinger_wband()

        # Stochastic Oscillator
        stoch = StochasticOscillator(high=df['High'], low=df['Low'], close=df['Close'])
        df['Stoch_K'] = stoch.stoch()
        df['Stoch_D'] = stoch.stoch_signal()

        # Average True Range (Volatility)
        df['ATR'] = AverageTrueRange(high=df['High'], low=df['Low'], close=df['Close']).average_true_range()

        # Volume features
        df['Volume_SMA_20'] = df['Volume'].rolling(window=20).mean()
        df['Volume_ratio'] = df['Volume'] / (df['Volume_SMA_20'] + 1e-10)

        return df

    def add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add price-based features.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with added price features
        """
        df = df.copy()

        # Price changes
        df['Price_change'] = df['Close'].pct_change()
        df['Price_change_5d'] = df['Close'].pct_change(periods=5)
        df['Price_change_10d'] = df['Close'].pct_change(periods=10)
        df['Price_change_20d'] = df['Close'].pct_change(periods=20)

        # High-Low range
        df['HL_pct'] = (df['High'] - df['Low']) / df['Close']

        # Open-Close range
        df['OC_pct'] = (df['Close'] - df['Open']) / df['Open']

        # Returns
        df['Daily_return'] = df['Close'].pct_change()
        df['Log_return'] = np.log(df['Close'] / df['Close'].shift(1))

        # Volatility (rolling standard deviation of returns)
        df['Volatility_5'] = df['Daily_return'].rolling(window=5).std()
        df['Volatility_10'] = df['Daily_return'].rolling(window=10).std()
        df['Volatility_20'] = df['Daily_return'].rolling(window=20).std()

        return df

    def add_lag_features(self, df: pd.DataFrame, lags: list = [1, 2, 3, 5, 10]) -> pd.DataFrame:
        """
        Add lagged features.

        Args:
            df: DataFrame with features
            lags: List of lag periods

        Returns:
            DataFrame with lagged features
        """
        df = df.copy()

        for lag in lags:
            df[f'Close_lag_{lag}'] = df['Close'].shift(lag)
            df[f'Volume_lag_{lag}'] = df['Volume'].shift(lag)
            df[f'Return_lag_{lag}'] = df['Daily_return'].shift(lag)

        return df

    def create_target_variables(self, df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
        """
        Create target variables for prediction.

        Args:
            df: DataFrame with features
            horizon: Prediction horizon (1 for next day, 5 for next week, etc.)

        Returns:
            DataFrame with target variables
        """
        df = df.copy()

        # Future price
        df[f'Future_price_{horizon}d'] = df['Close'].shift(-horizon)

        # Future return
        df[f'Future_return_{horizon}d'] = (df[f'Future_price_{horizon}d'] - df['Close']) / df['Close']

        # Binary direction (up/down)
        df[f'Future_direction_{horizon}d'] = (df[f'Future_return_{horizon}d'] > 0).astype(int)

        # Categorical trend (bins)
        df[f'Future_trend_{horizon}d'] = pd.cut(
            df[f'Future_return_{horizon}d'],
            bins=[-np.inf, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, np.inf],
            labels=['strong_down', 'down', 'slight_down', 'neutral', 'slight_up', 'up', 'strong_up']
        )

        return df

    def prepare_features(
        self,
        df: pd.DataFrame,
        prediction_horizon: int = 1,
        include_lags: bool = True
    ) -> pd.DataFrame:
        """
        Prepare all features for modeling.

        Args:
            df: Raw DataFrame with OHLCV data
            prediction_horizon: Days ahead to predict
            include_lags: Whether to include lag features

        Returns:
            DataFrame with all features and targets
        """
        # Add technical indicators
        df = self.add_technical_indicators(df)

        # Add price features
        df = self.add_price_features(df)

        # Add lag features
        if include_lags:
            df = self.add_lag_features(df)

        # Create target variables
        df = self.create_target_variables(df, horizon=prediction_horizon)

        # Drop NaN values
        df = df.dropna()

        return df

    def get_feature_columns(self, df: pd.DataFrame) -> list:
        """
        Get list of feature column names (excluding targets and metadata).

        Args:
            df: DataFrame with features

        Returns:
            List of feature column names
        """
        exclude_cols = [
            'Date', 'Dividends', 'Stock Splits',
            'Adj Close'  # We'll use Close instead
        ]

        # Exclude target columns
        target_patterns = ['Future_', 'target']

        feature_cols = []
        for col in df.columns:
            if col in exclude_cols:
                continue
            if any(pattern in col for pattern in target_patterns):
                continue
            feature_cols.append(col)

        return feature_cols
