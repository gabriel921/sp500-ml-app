"""
retrain.py
One command to refresh everything: download latest data, rebuild features,
retrain the model. Run this whenever you want to update the model with
new market data.

Usage: python src/retrain.py
"""

from data_loader import download_data, save_raw_data
from features import load_raw_data, engineer_features, add_target, drop_nulls_and_save
from train import time_split, train_and_evaluate, save_model

def retrain(ticker: str = "SPY"):
    print("=" * 50)
    print(f"RETRAINING PIPELINE — {ticker}")
    print("=" * 50)

    # Step 1 — Fetch latest data
    print("\n[1/3] Downloading latest data...")
    df_raw = download_data(ticker, period="10y")
    save_raw_data(df_raw, ticker)

    # Step 2 — Rebuild features
    print("\n[2/3] Engineering features...")
    df = load_raw_data(ticker)
    df = engineer_features(df)
    df = add_target(df)
    df = drop_nulls_and_save(df, ticker)

    # Step 3 — Retrain model
    print("\n[3/3] Training model...")
    train, test = time_split(df)
    lr, rf, scaler, lr_acc, rf_acc = train_and_evaluate(train, test)

    if rf_acc >= lr_acc:
        save_model(rf, scaler, name="random_forest")
        print("Best model: Random Forest")
    else:
        save_model(lr, scaler, name="logistic_regression")
        print("Best model: Logistic Regression")

    print("\n✅ Retraining complete. Restart the Streamlit app to use the new model.")

if __name__ == "__main__":
    retrain("SPY")