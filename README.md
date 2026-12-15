# Energy Load Forecasting

Deep-learning energy load forecasting for the PJM interconnection, combining multi-city weather signals with hourly energy consumption. A deep learning methods course project.

## Approach

The notebook (`model2_updated5.ipynb`) implements a **SpatioTemporalNet**-style forecasting pipeline:

1. **Data** — Hourly load for PJM regions (AEP, ComEd, Dayton, DEOK, DOM, DUQ, EKPC, FE, NI, PJME, PJMW) joined with multi-city weather (temperature, humidity, wind speed, weather description).
2. **Leakage-free feature engineering** — Temperature conversion, weather-category encoding, and lag/time features constructed strictly from past information.
3. **Model** — A bidirectional **LSTM encoder with attention**, with transformer-encoder and spatial multi-district decoder components explored in the same notebook. Predicts total system load (and district-level loads) over a multi-hour horizon.
4. **Baseline** — A plain LSTM trained on the same target for comparison.

## Results (test set)

| Model | RMSE | MAE | MAPE |
|---|---|---|---|
| **Ours (LSTM + attention, weather-aware)** | **792.95 MW** | **529.92 MW** | **4.66%** |
| Baseline LSTM | 903.77 MW | — | — |

**≈12.3% RMSE improvement** over the LSTM baseline. On a 1-week sample the model also reduces mean error by ~11.7% (522 vs 591 MW) and captures short-term fluctuations, including under extreme weather.

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook model2_updated5.ipynb
```

The notebook expects raw data in `energy_data/` (PJM hourly regional load CSVs) and `weather_data/` (multi-city hourly weather CSVs), which are excluded here for size. Sources:

- **Energy**: PJM hourly load — [Kaggle: Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) (PJME, PJMW, regional `*_hourly.csv`)
- **Weather**: Multi-city hourly weather — [Kaggle: Historical Hourly Weather Data](https://www.kaggle.com/datasets/selfishgene/historical-hourly-weather-data)

Download both into `energy_data/` and `weather_data/` respectively, then run the cells top-to-bottom: merge → features → dataset windows → train → evaluate.

## Tech Stack

Python, PyTorch, pandas, scikit-learn, matplotlib/seaborn.
