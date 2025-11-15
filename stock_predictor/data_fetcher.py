"""
Data fetcher module for downloading historical stock market data.
Uses yfinance to fetch free historical data from Yahoo Finance.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional


class StockDataFetcher:
    """Fetches historical stock data from Yahoo Finance."""

    def __init__(self):
        """Initialize the data fetcher."""
        pass

    def fetch_stock_data(
        self,
        ticker: str,
        period: str = "5y",
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Fetch historical stock data for a given ticker.

        Args:
            ticker: Stock ticker symbol (e.g., 'GOOG', 'AAPL')
            period: Data period to download (e.g., '1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
            interval: Data interval (e.g., '1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo')

        Returns:
            DataFrame with columns: Open, High, Low, Close, Volume, Adj Close
        """
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(period=period, interval=interval)

            if df.empty:
                raise ValueError(f"No data found for ticker {ticker}")

            # Reset index to make Date a column
            df.reset_index(inplace=True)

            return df

        except Exception as e:
            raise Exception(f"Error fetching data for {ticker}: {str(e)}")

    def fetch_multiple_stocks(
        self,
        tickers: list,
        period: str = "5y",
        interval: str = "1d"
    ) -> dict:
        """
        Fetch historical data for multiple stocks.

        Args:
            tickers: List of stock ticker symbols
            period: Data period to download
            interval: Data interval

        Returns:
            Dictionary mapping ticker symbols to their DataFrames
        """
        data = {}
        for ticker in tickers:
            try:
                data[ticker] = self.fetch_stock_data(ticker, period, interval)
                print(f"Successfully fetched data for {ticker}")
            except Exception as e:
                print(f"Failed to fetch data for {ticker}: {str(e)}")

        return data

    def get_stock_info(self, ticker: str) -> dict:
        """
        Get general information about a stock.

        Args:
            ticker: Stock ticker symbol

        Returns:
            Dictionary with stock information
        """
        try:
            stock = yf.Ticker(ticker)
            return stock.info
        except Exception as e:
            raise Exception(f"Error fetching info for {ticker}: {str(e)}")
