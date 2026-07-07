"""
features.py
Takes raw SPY price data and engineers features for the ML model.
"""

import pandas as pd
import numpy as np
from pathlib import Path

RAW_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def load_raw_data(ticker: str = "SPY") -> pd.DataFrame:
    """Load the raw CSV, handling the yfinance multi-header quirk."""
    file_path = RAW_DATA_DIR / f"{ticker}_raw.csv"
    df = pd.read_csv(
        file_path,
        skiprows=3,
        names=["Date", "Close", "High", "Low", "Open", "Volume"]
    )
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date")
    df = df.sort_index()  # oldest → newest
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all feature columns to the dataframe."""

    # --- Moving averages ---
    df["ma_5"]  = df["Close"].rolling(window=5).mean()
    df["ma_20"] = df["Close"].rolling(window=20).mean()
    df["ma_50"] = df["Close"].rolling(window=50).mean()

    # --- Daily and weekly returns ---
    # pct_change() = (today - yesterday) / yesterday
    df["return_1d"] = df["Close"].pct_change(1)
    df["return_5d"] = df["Close"].pct_change(5)

    # --- Volatility (std deviation of daily returns over 20 days) ---
    df["volatility_20"] = df["return_1d"].rolling(window=20).std()

    # --- Price vs moving average (above or below trend?) ---
    df["price_vs_ma20"] = df["Close"] / df["ma_20"]

    # --- Volume change vs 20-day average ---
    df["volume_ma20"]   = df["Volume"].rolling(window=20).mean()
    df["volume_change"] = df["Volume"] / df["volume_ma20"]

    # --- RSI (Relative Strength Index, 14-day) ---
    delta = df["Close"].diff(1)          # daily price change (not %)
    gain  = delta.clip(lower=0)          # keep only positive days (gains)
    loss  = -delta.clip(upper=0)         # keep only negative days (losses, made positive)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs        = avg_gain / avg_loss      # relative strength ratio
    df["rsi_14"] = 100 - (100 / (1 + rs))

    df["rsi_divergence"] = df["rsi_14"] - df["rsi_14"].rolling(5).mean()
    df["day_of_week"] = df.index.dayofweek
    df["prev_day_up"] = (df["Close"].pct_change(1) > 0).astype(int)

    return df


def drop_nulls_and_save(df: pd.DataFrame, ticker: str = "SPY") -> pd.DataFrame:
    """
    Drop rows with NaN values — unavoidable at the start of the series
    since ma_50 needs 50 days of history before it can produce a value.
    Then save to data/processed/.
    """
    df = df.dropna()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    file_path = PROCESSED_DATA_DIR / f"{ticker}_features.csv"
    df.to_csv(file_path)
    print(f"Saved {len(df)} rows to {file_path}")
    return df

def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the target column: will tomorrow's close be higher than today's?
    1 = price goes up tomorrow
    0 = price goes down tomorrow

    .shift(-1) moves tomorrow's return into today's row so the model can
    learn "given today's features, what happens next day?"
    """
    # Tomorrow's return, shifted back to align with today's features
    df["target"] = (df["Close"].pct_change(1).shift(-1) > 0).astype(int)

    # The last row has no "tomorrow" — drop it
    df = df.dropna(subset=["target"])

    return df

if __name__ == "__main__":
    df = load_raw_data("SPY")
    df = engineer_features(df)
    df = add_target(df)
    df = drop_nulls_and_save(df, "SPY")
    print(df[["Close", "return_1d", "rsi_14", "target"]].tail(10))
    print("\nTarget distribution:")
    print(df["target"].value_counts())