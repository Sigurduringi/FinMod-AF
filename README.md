# Volatility-managed equity: backtest and app

2270 Financial Modeling group assignment, Nova SBE. Moodle group AF.

**Live app:** [finmod-af.streamlit.app](https://finmod-af.streamlit.app/)

## Files
| File | What it is |
|---|---|
| `backtest.py` | The calculation engine: data download, volatility signal, weights, transaction costs, benchmarks and performance measures. |
| `vol_managed_backtest.ipynb` | Reproduces every number, table and figure in the prospectus. Its core-functions cell is identical to `backtest.py`. |
| `app.py` | Streamlit app. Imports `backtest.py`, so at the notebook's settings it shows exactly the same numbers. |
| `requirements.txt` | Python dependencies for the app and the notebook. |

All data come from APIs at run time (Yahoo Finance via `yfinance`, and FRED). There are no data files.

## Run the notebook
Open `vol_managed_backtest.ipynb` in Google Colab and choose **Runtime → Run all**.

## Run the app locally
```
pip install -r requirements.txt
streamlit run app.py
```
Then open http://localhost:8501.

In the app you can change the volatility target, the lookback window, transaction costs, the evaluation window, the maximum equity weight and how the exposure-matched benchmark is built. **Reset to notebook settings** returns to the exact settings used in the prospectus.

## Keeping the notebook and the app consistent
`backtest.py` and the notebook's core-functions cell must stay identical. If you change one, copy it into the other.
