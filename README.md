# CocoPrice
Coconut Market Price Monitoring and Predictive Analytics System — BSIS Capstone 1 prototype.

## Start locally
1. Install Python 3.10–3.12.
2. Extract this ZIP and open a terminal in the CocoPrice folder.
3. Run `python -m pip install -r requirements.txt`.
4. Run `python -m streamlit run app.py`.

## Deploy on Streamlit Community Cloud
Create a GitHub repository, upload all files and the .streamlit folder from inside CocoPrice, then create an app in Streamlit Community Cloud using that repository and app.py as main file. No secrets or API keys are required.

## Dataset
The bundled file is synthetic: 240 observations from 2016–2025, 120 months per commodity (mature coconut and copra), localized to Rosario, Agusan del Sur for demonstration. Do not claim these are official market observations. Replace with verified and authorized agricultural observations for final research. The upload control accepts CSV files with the same fields; it validates prices, dates and unique monthly commodity/location records. Price is farmgate PHP/kg and production is kilograms per month. The data_status field must describe provenance. Real data should retain true geographic coverage and observation units.

## Forecasting
Compares seasonal naive with ridge regression using linear trend and seasonal sine/cosine features. Fixed-origin validation uses the last 12 months of each series; MAE, RMSE and MAPE are reported. Selects the lower MAE model and refits on full history. At least 36 consecutive months are required; missing months are flagged, not silently filled. Validation is for model selection and is not independent generalization evidence. Forecasts are point estimates only.

## Pages
Market overview, price forecasting, production analysis, and data/report export. All filters and reports are scoped to selected location and commodity except commodity comparison (all commodities in selected location) and forecasting (full selected commodity history regardless of year filter).
