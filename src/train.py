"""
train.py
Loads the processed feature data, splits it by time, trains two models
(Logistic Regression and Random Forest), and saves the best one.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib

PROCESSED_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

FEATURE_COLS = [
    "ma_5", "ma_20", "ma_50",
    "return_1d", "return_5d",
    "volatility_20", "price_vs_ma20",
    "volume_change", "rsi_14",
    "rsi_divergence", "day_of_week", "prev_day_up"
]


def load_features(ticker: str = "SPY") -> pd.DataFrame:
    file_path = PROCESSED_DATA_DIR / f"{ticker}_features.csv"
    df = pd.read_csv(file_path, index_col="Date", parse_dates=True)
    return df


def time_split(df: pd.DataFrame, test_ratio: float = 0.2):
    """
    Split data by time — NOT randomly.
    The last 20% of dates = test set (the model never sees these during training).
    The first 80% = training set.
    Shuffling would let the model 'see the future', producing fake good results.
    """
    split_idx = int(len(df) * (1 - test_ratio))
    train = df.iloc[:split_idx]
    test  = df.iloc[split_idx:]
    print(f"Training on {len(train)} rows ({train.index[0].date()} to {train.index[-1].date()})")
    print(f"Testing  on {len(test)} rows ({test.index[0].date()} to {test.index[-1].date()})")
    return train, test


def train_and_evaluate(train: pd.DataFrame, test: pd.DataFrame):
    X_train = train[FEATURE_COLS]
    y_train = train["target"]
    X_test  = test[FEATURE_COLS]
    y_test  = test["target"]

    # Scale features — Logistic Regression needs this, Random Forest doesn't
    # but it doesn't hurt to apply it to both for consistency
    scaler  = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # --- Model 1: Logistic Regression (simple, interpretable) ---
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    lr_acc = accuracy_score(y_test, lr.predict(X_test_scaled))

    # --- Model 2: Random Forest (more powerful, handles non-linear patterns) ---
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_scaled, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test_scaled))

    # --- Baseline: always predict "up" ---
    baseline_acc = y_test.mean()

    print(f"\nBaseline (always predict UP): {baseline_acc:.3f}")
    print(f"Logistic Regression accuracy: {lr_acc:.3f}")
    print(f"Random Forest accuracy:       {rf_acc:.3f}")

    return lr, rf, scaler, lr_acc, rf_acc


def save_model(model, scaler, name: str = "model"):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model,  MODELS_DIR / f"{name}.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    print(f"\nSaved {name}.pkl and scaler.pkl to models/")


if __name__ == "__main__":
    df = load_features("SPY")
    train, test = time_split(df)
    lr, rf, scaler, lr_acc, rf_acc = train_and_evaluate(train, test)

    # Save whichever model performed better
    if rf_acc >= lr_acc:
        save_model(rf, scaler, name="random_forest")
        print("Best model: Random Forest")
    else:
        save_model(lr, scaler, name="logistic_regression")
        print("Best model: Logistic Regression")