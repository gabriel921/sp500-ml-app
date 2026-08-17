# S&P 500 ETF Direction Predictor

A beginner-to-intermediate machine learning portfolio project.
Predicts the next-day direction (UP/DOWN) of the SPY ETF using
historical price data and technical indicators.

Built to demonstrate an end-to-end ML pipeline:
data acquisition → feature engineering → model training → honest evaluation → Streamlit deployment.

**Try it live:** https://sp500-ml-app-necvadorqe4qybfjzlatgc.streamlit.app/

![App Screenshot](assets/app_screenshot.png)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-app-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)

---

## Results

| | Accuracy |
|---|---|
| Baseline (always predict UP) | 56.6% |
| Logistic Regression | 51.9% |
| **Random Forest** | **56.6%** |

**The model matches but does not exceed the baseline.**
This is the expected and honest result for a simple technical-indicator model
on SPY — one of the most efficient markets in the world.
The goal of this project is not to beat the market, but to demonstrate
a complete, rigorous ML pipeline with honest evaluation.

---

## Project Structure

```
sp500-ml-app/
├── data/
│   ├── raw/              # downloaded data (not tracked by git)
│   └── processed/        # feature-engineered data (not tracked by git)
├── notebooks/
│   └── 01_exploration.ipynb
├── src/
│   ├── data_loader.py    # fetch historical data via yfinance
│   ├── features.py       # feature engineering + target definition
│   ├── train.py          # model training + time-based split
│   ├── evaluate.py       # full evaluation report + charts
│   └── retrain.py        # one-command pipeline refresh
├── models/               # saved model files (not tracked by git)
├── app/
│   └── streamlit_app.py  # web app
├── requirements.txt
├── requirements_windows.txt
└── README.md
```

---

## Setup

**1. Clone the repository**
```bash
git clone https://github.com/gabriel921/sp500-ml-app.git
cd sp500-ml-app
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```
**Windows users (local development):** use `requirements_windows.txt` instead for the full pinned environment including Windows-specific libraries.
```powershell
pip install -r requirements_windows.txt
```

**4. Run the full pipeline**
```bash
python src/data_loader.py    # download SPY data
python src/features.py       # engineer features
python src/train.py          # train the model
```

**5. Launch the app**
```bash
streamlit run app/streamlit_app.py
```

**Or retrain everything in one command:**
```bash
python src/retrain.py
```

---

## Features Used

| Feature | Description |
|---|---|
| `ma_5`, `ma_20`, `ma_50` | Moving averages (5 / 20 / 50 days) |
| `return_1d`, `return_5d` | Daily and weekly price returns |
| `volatility_20` | 20-day rolling volatility |
| `price_vs_ma20` | Price relative to 20-day average |
| `volume_change` | Volume vs 20-day average |
| `rsi_14` | Relative Strength Index (14-day) |
| `rsi_divergence` | RSI minus its 5-day average |
| `day_of_week` | Day of trading week (0=Mon, 4=Fri) |
| `prev_day_up` | Whether yesterday's close was higher |

---

## Tech Stack

- **Python** — pandas, numpy, scikit-learn
- **Data** — yfinance (free historical market data)
- **App** — Streamlit
- **Models** — Logistic Regression, Random Forest

---

## How to Run (Quick Reference)

Every time you want to work on or demo this project:

**1. Navigate to the project folder**
```powershell
cd C:\Users\pathtofolder\sp500-ml-app
```

**2. Activate the virtual environment**
```powershell
venv\Scripts\activate
```

**3. (Optional) Retrain with latest data**
```powershell
python src\retrain.py
```

**4. Launch the app**
```powershell
streamlit run app\streamlit_app.py
```

**5. When done, stop the app and deactivate**
```powershell
# Press Ctrl+C to stop Streamlit, then:
deactivate
```
---

## Limitations

- Trained on SPY data only. Performance on other tickers not tested.
- Model does not beat the naive baseline. Short-term market direction
  on a highly efficient ETF is genuinely hard to predict with simple features.
- Not financial advice. Do not use this to make investment decisions.
- Data is not live. Run `python src/retrain.py` to refresh with latest data.

---

## Author

Gabriel — PhD in Computational Chemistry, portfolio project.
[GitHub](https://github.com/gabriel921)