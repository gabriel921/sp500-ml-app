"""
streamlit_app.py
Interactive web app for the SPY ML predictor.
Run with: streamlit run app/streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
import joblib
import sys

# Make sure src/ is importable
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from features import load_raw_data, engineer_features, add_target

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

FEATURE_COLS = [
    "ma_5", "ma_20", "ma_50",
    "return_1d", "return_5d",
    "volatility_20", "price_vs_ma20",
    "volume_change", "rsi_14",
    "rsi_divergence", "day_of_week", "prev_day_up"
]

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SPY ML Predictor",
    page_icon="📈",
    layout="wide"
)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = MODELS_DIR / "random_forest.pkl"
    if not model_path.exists():
        model_path = MODELS_DIR / "logistic_regression.pkl"
    model  = joblib.load(model_path)
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
    return model, scaler

# ── Load and prepare data ─────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = load_raw_data("SPY")
    df = engineer_features(df)
    return df

# ── App ───────────────────────────────────────────────────────────────────────
st.title("📈 S&P 500 ETF Direction Predictor")
st.caption("A beginner ML portfolio project — honest evaluation included.")

# Sidebar
st.sidebar.header("Settings")
lookback_years = st.sidebar.slider("Years of history to display", 1, 10, 3)

# Load everything
model, scaler = load_model()
df = load_data()

# Filter for display
cutoff = df.index.max() - pd.DateOffset(years=lookback_years)
df_display = df[df.index >= cutoff]

# ── Price chart ───────────────────────────────────────────────────────────────
st.subheader("SPY Closing Price")
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df_display.index, y=df_display["Close"],
    mode="lines", name="Close", line=dict(color="#1f77b4", width=2)
))
fig.add_trace(go.Scatter(
    x=df_display.index, y=df_display["ma_20"],
    mode="lines", name="20-day MA",
    line=dict(color="orange", width=1.5, dash="dash")
))
fig.add_trace(go.Scatter(
    x=df_display.index, y=df_display["ma_50"],
    mode="lines", name="50-day MA",
    line=dict(color="red", width=1.5, dash="dot")
))
fig.update_layout(
    xaxis_title="Date", yaxis_title="Price (USD)",
    legend=dict(orientation="h", y=1.02),
    height=400, margin=dict(l=0, r=0, t=30, b=0)
)
st.plotly_chart(fig, use_container_width=True)

# ── Today's prediction ────────────────────────────────────────────────────────
st.subheader("Tomorrow's Prediction")

latest      = df.dropna(subset=FEATURE_COLS).iloc[[-1]]
latest_date = latest.index[0].strftime("%A %d %B %Y")
X_latest    = scaler.transform(latest[FEATURE_COLS])
pred        = model.predict(X_latest)[0]
proba       = model.predict_proba(X_latest)[0]
confidence  = proba[pred] * 100

col1, col2, col3 = st.columns(3)
with col1:
    direction = "⬆️ UP" if pred == 1 else "⬇️ DOWN"
    color     = "green" if pred == 1 else "red"
    st.metric("Predicted direction", direction)
with col2:
    st.metric("Model confidence", f"{confidence:.1f}%")
with col3:
    st.metric("Based on data up to", latest_date)

# ── Today's feature values ────────────────────────────────────────────────────
st.subheader("Today's Market Signals")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("RSI (14-day)", f"{latest['rsi_14'].values[0]:.1f}",
              help="Below 30 = oversold, above 70 = overbought")
with col2:
    st.metric("Volatility (20-day)", f"{latest['volatility_20'].values[0]*100:.2f}%",
              help="Rolling std deviation of daily returns")
with col3:
    ret = latest["return_1d"].values[0] * 100
    st.metric("Today's return", f"{ret:+.2f}%")
with col4:
    st.metric("Price vs MA20", f"{latest['price_vs_ma20'].values[0]:.3f}",
              help="Above 1.0 = price is above its 20-day average")

# ── Honest disclaimer ─────────────────────────────────────────────────────────
st.divider()
st.subheader("⚠️ Honest Model Assessment")
st.info("""
**This model does not beat the market.**

- **Baseline accuracy** (always predict UP): ~56.6%
- **This model's accuracy**: ~56.6% on the test set (2024–2026)
- **Difference**: 0.0%

The model matches but does not exceed a naive "always predict up" strategy.
This is the expected result for a simple technical-indicator model on SPY —
one of the most efficient, most studied markets in the world.

The purpose of this project is to demonstrate a complete ML pipeline:
data acquisition → feature engineering → model training → honest evaluation → deployment.
The pipeline is the skill, not the prediction.

**This is not financial advice. Do not use this to make investment decisions.**
""")

# ── Feature importance ────────────────────────────────────────────────────────
with st.expander("📊 Feature Importance (click to expand)"):
    if hasattr(model, "feature_importances_"):
        import plotly.express as px
        imp_df = pd.DataFrame({
            "Feature": FEATURE_COLS,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=True)
        fig2 = px.bar(imp_df, x="Importance", y="Feature",
                      orientation="h", title="Random Forest Feature Importance")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.write("Feature importance not available for this model type.")