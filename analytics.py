"""Validated monthly price records and fixed-origin forecast evaluation."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

PRICE = "farmgate_price_php_per_kg"
PRODUCTION = "monthly_production_kg"
REQUIRED = ["date", "municipality", "province", "region", "commodity", PRICE, PRODUCTION, "data_status"]

def load_data(source):
    df = pd.read_csv(source, encoding="utf-8-sig")
    absent = set(REQUIRED) - set(df.columns)
    if absent:
        raise ValueError("Missing columns: " + ", ".join(sorted(absent)))
    if df.empty:
        raise ValueError("The dataset is empty.")
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    for col in ["municipality", "province", "region", "commodity", "data_status"]:
        df[col] = df[col].astype("string").str.strip()
        if df[col].isna().any() or df[col].eq("").any():
            raise ValueError("Blank values in " + col)
    for col in [PRICE, PRODUCTION]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df["date"].isna().any() or not np.isfinite(df[[PRICE, PRODUCTION]].to_numpy()).all():
        raise ValueError("Invalid dates, prices or production values.")
    if (df[PRICE] <= 0).any() or (df[PRODUCTION] < 0).any():
        raise ValueError("Prices must be positive; production must not be negative.")
    keys = ["date", "municipality", "province", "region", "commodity"]
    if df.duplicated(keys).any():
        raise ValueError("Duplicate monthly records for the same commodity and locality.")
    df["year"] = df.date.dt.year
    df["month"] = df.date.dt.month
    df["location"] = df.municipality + ", " + df.province + " (" + df.region + ")"
    return df.sort_values("date").reset_index(drop=True)

def _features(index, origin):
    t = (index.year - origin.year) * 12 + index.month - origin.month
    t = np.asarray(t, dtype=float)
    angle = 2*np.pi*(np.asarray(index.month)-1)/12
    return np.column_stack([t/12, np.sin(angle), np.cos(angle)])

def _predict(train, future, model):
    if model == "Seasonal naive":
        months = train.iloc[-12:]
        lookup = dict(zip(months.index.month, months.to_numpy()))
        return np.array([lookup[m] for m in future.month], dtype=float)
    ridge = Ridge(alpha=1.0)
    ridge.fit(_features(train.index, train.index[0]), train.to_numpy())
    return np.maximum(.01, ridge.predict(_features(future, train.index[0])))

def forecast(df, horizon=6):
    series = df.set_index("date")[PRICE].sort_index().asfreq("MS")
    if series.isna().any():
        raise ValueError("Missing months detected. Supply a continuous monthly series before forecasting.")
    if len(series) < 36:
        raise ValueError("At least 36 consecutive monthly observations are needed.")
    if not 1 <= horizon <= 12:
        raise ValueError("Choose 1–12 forecast months.")
    training, validation = series.iloc[:-12], series.iloc[-12:]
    scores, comparisons = [], pd.DataFrame({"Actual": validation})
    for model in ["Seasonal naive", "Seasonal trend regression"]:
        result = _predict(training, validation.index, model)
        comparisons[model] = result
        errors = result-validation.to_numpy()
        scores.append({"Model": model, "MAE (PHP/kg)": float(np.mean(abs(errors))),
                       "RMSE (PHP/kg)": float(np.sqrt(np.mean(errors**2))),
                       "MAPE (%)": float(np.mean(abs(errors)/validation.to_numpy())*100)})
    metrics = pd.DataFrame(scores).sort_values("MAE (PHP/kg)").reset_index(drop=True)
    selected = metrics.loc[0, "Model"]
    future = pd.date_range(series.index[-1]+pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    values = _predict(series, future, selected)
    predicted = pd.DataFrame({"date": future, "forecast_price_php_per_kg": np.round(values,2), "model": selected})
    return predicted, metrics, comparisons, selected

def monthly_summary(df):
    return df.groupby("month")[PRICE].agg(["mean", "min", "max", "count"]).reindex(range(1,13))
