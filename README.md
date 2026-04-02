# LIMA & LSTM Forecast for Tehran Stock Exchange (TSE)

## Overview

This project presents a quantitative comparative study of time-series forecasting models applied to the Tehran Stock Exchange (TSE). Specifically, it evaluates the performance of **ARIMA (Classical Linear Model)** and **LSTM/MLP (Non-linear Deep Learning Models)** in predicting the daily closing prices of **Khalij Fars (PGPIC)** and **Moj ETF**.

The study focuses on an out-of-sample evaluation over a 60-trading-day horizon (approximately 3 months), analyzing predictive accuracy, directional movement, and the impact of market volatility on model performance.

---

## ساختار پروژه (Project Structure)

```text
lima-lstm-forecast/
├── Khalij.Fars.csv               # Historical price data for Khalij Fars (PGPIC)
├── Moj.ETF.csv                   # Historical price data for Moj ETF
├── Methodology.docx              # Detailed research methodology and findings
├── Moj_ETF_Forecast_Report.docx  # Quantitative research report for Moj ETF
├── files1/                       # Exploratory Data Analysis (EDA) visualizations
│   ├── 01_price_moving_averages.png
│   ├── 02_volume_analysis.png
│   └── ...
├── files2/                       # Model performance and forecast visualizations
│   ├── B_arima_forecast.png
│   ├── C_mlp_forecast.png
│   └── ...
├── .gitignore                    # Git ignore file
├── LICENSE                       # MIT License
└── README.md                     # Project documentation (this file)
```

---

## Key Features

*   **Comparative Analysis**: Head-to-head comparison between ARIMA(1,1,1) and Sliding-Window MLP/LSTM architectures.
*   **Comprehensive EDA**: Includes moving averages, volume analysis, returns distribution (leptokurtosis check), and rolling volatility.
*   **Stationarity Testing**: Implementation of Augmented Dickey-Fuller (ADF) tests to justify differencing orders.
*   **Performance Metrics**: Evaluation using MAE, RMSE, MAPE, R², and Directional Accuracy.
*   **Real-world Data**: Based on actual Tehran Stock Exchange data from 2023 to 2026.

---

## Methodology Highlights (خلاصه روش‌شناسی)

### 1. Data Preprocessing
*   **Normalization**: LSTM/MLP inputs are scaled using `MinMaxScaler` to [0, 1].
*   **Sliding Window**: A 60-day look-back window is used for neural network training.
*   **Train/Test Split**: Chronological split with the last 60 days reserved for out-of-sample testing.

### 2. Model Performance (Summary for Moj ETF)

| Metric | ARIMA (1,1,1) | MLP/LSTM | Improvement |
| :--- | :--- | :--- | :--- |
| **MAE (IRR)** | 8,430 | 5,681 | **-32.6%** |
| **RMSE (IRR)** | 9,813 | 6,019 | **-38.7%** |
| **MAPE (%)** | 21.09% | 14.86% | **-29.5%** |
| **Direction Acc.** | ~59% | **~65%** | **+6.0%** |

> **Conclusion**: The non-linear MLP/LSTM approach significantly outperforms the linear ARIMA model in volatile and trending market conditions, capturing downward momentum and turning points with much less lag.

---

## Quick Start (راهنمای سریع)

### Prerequisites
*   Python 3.10+
*   Libraries: `pandas`, `numpy`, `scikit-learn`, `statsmodels`, `tensorflow`/`keras`, `matplotlib`, `seaborn`.

### Data Usage
The project includes two primary datasets in CSV format:
1.  `Khalij.Fars.csv`: Data for the Persian Gulf Petrochemical Industries Co.
2.  `Moj.ETF.csv`: Data for the Moj Equity ETF.

Refer to the `Methodology.docx` for the exact implementation details of the sliding window and model hyperparameters.

---

## فارسی (Persian Summary)

این پروژه به مقایسه دو روش کلاسیک (ARIMA) و یادگیری عمیق (LSTM/MLP) برای پیش‌بینی قیمت سهام در بورس اوراق بهادار تهران می‌پردازد. تمرکز اصلی بر روی نمادهای **خلیج فارس** و **صندوق موج** است. نتایج نشان می‌دهد که مدل‌های غیرخطی مانند LSTM در شرایط نوسانی بازار، دقت بسیار بالاتری (حدود ۳۰ درصد بهبود در خطا) نسبت به مدل‌های خطی دارند.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## References

1.  Box-Jenkins Methodology for ARIMA Models.
2.  Time Series Prediction with LSTM Recurrent Neural Networks.
3.  Diebold–Mariano test for predictive accuracy comparison.
