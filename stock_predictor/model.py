"""
ML model training and prediction module.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
import xgboost as xgb
import joblib
from typing import Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')


class StockPredictor:
    """Machine learning model for stock price and trend prediction."""

    def __init__(self, model_type: str = 'classification'):
        """
        Initialize the stock predictor.

        Args:
            model_type: 'classification' for trend prediction or 'regression' for price prediction
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.target_column = None

    def prepare_data(
        self,
        df: pd.DataFrame,
        feature_cols: list,
        target_col: str,
        test_size: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for training.

        Args:
            df: DataFrame with features and target
            feature_cols: List of feature column names
            target_col: Target column name
            test_size: Proportion of data to use for testing

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        # Store column names
        self.feature_columns = feature_cols
        self.target_column = target_col

        # Extract features and target
        X = df[feature_cols].values
        y = df[target_col].values

        # Handle categorical targets for classification
        if self.model_type == 'classification' and y.dtype == 'object':
            from sklearn.preprocessing import LabelEncoder
            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(y)

        # Time series split (preserve temporal order)
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Scale features
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)

        return X_train, X_test, y_train, y_test

    def train_random_forest(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        **kwargs
    ):
        """
        Train a Random Forest model.

        Args:
            X_train: Training features
            y_train: Training target
            **kwargs: Additional parameters for RandomForest
        """
        if self.model_type == 'classification':
            default_params = {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'random_state': 42,
                'n_jobs': -1
            }
            default_params.update(kwargs)
            self.model = RandomForestClassifier(**default_params)
        else:
            default_params = {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'random_state': 42,
                'n_jobs': -1
            }
            default_params.update(kwargs)
            self.model = RandomForestRegressor(**default_params)

        self.model.fit(X_train, y_train)
        print(f"Random Forest {self.model_type} model trained successfully")

    def train_xgboost(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        **kwargs
    ):
        """
        Train an XGBoost model.

        Args:
            X_train: Training features
            y_train: Training target
            **kwargs: Additional parameters for XGBoost
        """
        if self.model_type == 'classification':
            default_params = {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42,
                'n_jobs': -1
            }
            default_params.update(kwargs)
            self.model = xgb.XGBClassifier(**default_params)
        else:
            default_params = {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42,
                'n_jobs': -1
            }
            default_params.update(kwargs)
            self.model = xgb.XGBRegressor(**default_params)

        self.model.fit(X_train, y_train)
        print(f"XGBoost {self.model_type} model trained successfully")

    def train_gradient_boosting(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        **kwargs
    ):
        """
        Train a Gradient Boosting model.

        Args:
            X_train: Training features
            y_train: Training target
            **kwargs: Additional parameters for GradientBoosting
        """
        if self.model_type == 'classification':
            default_params = {
                'n_estimators': 100,
                'max_depth': 5,
                'learning_rate': 0.1,
                'random_state': 42
            }
            default_params.update(kwargs)
            self.model = GradientBoostingClassifier(**default_params)
            self.model.fit(X_train, y_train)
            print(f"Gradient Boosting classifier model trained successfully")
        else:
            print("Using XGBoost for regression instead of sklearn GradientBoosting")
            self.train_xgboost(X_train, y_train, **kwargs)

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict:
        """
        Evaluate the trained model.

        Args:
            X_test: Test features
            y_test: Test target

        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        y_pred = self.model.predict(X_test)

        if self.model_type == 'classification':
            accuracy = accuracy_score(y_test, y_pred)
            print(f"\nAccuracy: {accuracy:.4f}")
            print("\nClassification Report:")

            # Get class labels
            if hasattr(self, 'label_encoder'):
                labels = self.label_encoder.classes_
            else:
                labels = None

            print(classification_report(y_test, y_pred, target_names=labels if labels is not None else None))

            return {
                'accuracy': accuracy,
                'predictions': y_pred,
                'true_values': y_test
            }
        else:
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)

            print(f"\nMean Squared Error: {mse:.6f}")
            print(f"Root Mean Squared Error: {rmse:.6f}")
            print(f"R² Score: {r2:.4f}")

            return {
                'mse': mse,
                'rmse': rmse,
                'r2': r2,
                'predictions': y_pred,
                'true_values': y_test
            }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.

        Args:
            X: Feature array

        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        # Scale features
        X_scaled = self.scaler.transform(X)

        predictions = self.model.predict(X_scaled)

        # Decode labels for classification
        if self.model_type == 'classification' and hasattr(self, 'label_encoder'):
            predictions = self.label_encoder.inverse_transform(predictions)

        return predictions

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities (classification only).

        Args:
            X: Feature array

        Returns:
            Probability predictions
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        if self.model_type != 'classification':
            raise ValueError("predict_proba only available for classification models")

        # Scale features
        X_scaled = self.scaler.transform(X)

        return self.model.predict_proba(X_scaled)

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance scores.

        Args:
            top_n: Number of top features to return

        Returns:
            DataFrame with feature names and importance scores
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        if not hasattr(self.model, 'feature_importances_'):
            raise ValueError("Model does not support feature importance")

        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)

        return importance_df

    def save_model(self, filepath: str):
        """
        Save the trained model to disk.

        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'model_type': self.model_type
        }

        if hasattr(self, 'label_encoder'):
            model_data['label_encoder'] = self.label_encoder

        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath: str):
        """
        Load a trained model from disk.

        Args:
            filepath: Path to the saved model
        """
        model_data = joblib.load(filepath)

        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.target_column = model_data['target_column']
        self.model_type = model_data['model_type']

        if 'label_encoder' in model_data:
            self.label_encoder = model_data['label_encoder']

        print(f"Model loaded from {filepath}")
