"""
evaluate.py
Produces a full, honest evaluation of the trained model:
- Accuracy vs baseline
- Confusion matrix
- Precision, Recall, F1
- Feature importance (Random Forest)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
import joblib

PROCESSED_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR         = Path(__file__).resolve().parent.parent / "models"

FEATURE_COLS = [
    "ma_5", "ma_20", "ma_50",
    "return_1d", "return_5d",
    "volatility_20", "price_vs_ma20",
    "volume_change", "rsi_14",
    "rsi_divergence", "day_of_week", "prev_day_up"
]

def load_test_data(ticker: str = "SPY", test_ratio: float = 0.2):
    """Reload and re-split exactly as train.py did."""
    df = pd.read_csv(
        PROCESSED_DATA_DIR / f"{ticker}_features.csv",
        index_col="Date", parse_dates=True
    )
    split_idx = int(len(df) * (1 - test_ratio))
    test = df.iloc[split_idx:]
    return test


def evaluate(ticker: str = "SPY"):
    # Load model and scaler
    # Try random forest first, fall back to logistic regression
    model_path = MODELS_DIR / "random_forest.pkl"
    if not model_path.exists():
        model_path = MODELS_DIR / "logistic_regression.pkl"
    model  = joblib.load(model_path)
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")

    # Load test data
    test      = load_test_data(ticker)
    X_test    = scaler.transform(test[FEATURE_COLS])
    y_test    = test["target"]
    y_pred    = model.predict(X_test)

    # --- Baseline ---
    baseline  = y_test.mean()

    # --- Accuracy ---
    acc = accuracy_score(y_test, y_pred)

    print("=" * 50)
    print("MODEL EVALUATION REPORT")
    print("=" * 50)
    print(f"Test period : {test.index[0].date()} to {test.index[-1].date()}")
    print(f"Test rows   : {len(test)}")
    print(f"\nBaseline (always predict UP) : {baseline:.3f}  ({baseline*100:.1f}%)")
    print(f"Model accuracy               : {acc:.3f}  ({acc*100:.1f}%)")
    print(f"Difference vs baseline       : {(acc - baseline)*100:+.1f}%")

    # --- Classification report (precision, recall, F1) ---
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["DOWN (0)", "UP (1)"]))

    # --- Confusion matrix ---
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                   display_labels=["DOWN", "UP"])
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix — SPY Direction Predictor")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "confusion_matrix.png", dpi=150)
    plt.show()
    print("\nConfusion matrix saved to models/confusion_matrix.png")

    # --- Feature importance (only works for Random Forest) ---
    if hasattr(model, "feature_importances_"):
        importances = pd.Series(
            model.feature_importances_, index=FEATURE_COLS
        ).sort_values(ascending=True)

        importances.plot(kind="barh", figsize=(8, 5),
                         title="Feature Importance (Random Forest)")
        plt.tight_layout()
        plt.savefig(MODELS_DIR / "feature_importance.png", dpi=150)
        plt.show()
        print("Feature importance chart saved to models/feature_importance.png")
        print("\nTop features:")
        print(importances.sort_values(ascending=False).head(5))


if __name__ == "__main__":
    evaluate("SPY")