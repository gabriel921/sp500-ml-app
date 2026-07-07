"""
data_loader.py
Downloads historical price data for an ETF (default: SPY) using yfinance,
and saves it as a raw CSV file.
"""

import yfinance as yf
import pandas as pd
from pathlib import Path

# Folder where raw data will be saved
RAW_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def download_data(ticker: str = "SPY", period: str = "10y") -> pd.DataFrame:
    """
    Download historical daily price data for a given ticker.

    Args:
        ticker: stock/ETF symbol (e.g. "SPY")
        period: how far back to fetch data (e.g. "10y" = 10 years)

    Returns:
        DataFrame with columns: Open, High, Low, Close, Volume (indexed by Date)
    """
    print(f"Downloading {ticker} data for the last {period}...")
    data = yf.download(ticker, period=period, auto_adjust=True)

    if data.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'. Check the symbol.")

    print(f"Downloaded {len(data)} rows.")
    return data


def save_raw_data(data: pd.DataFrame, ticker: str = "SPY") -> Path:
    """Save the downloaded data to data/raw/ as a CSV file."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    file_path = RAW_DATA_DIR / f"{ticker}_raw.csv"
    data.to_csv(file_path)
    print(f"Saved to {file_path}")
    return file_path


if __name__ == "__main__":
    df = download_data(ticker="SPY", period="10y")
    save_raw_data(df, ticker="SPY")