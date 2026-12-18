from pathlib import Path
import calendar
import pandas as pd
import numpy as np
import streamlit as st
from analytics import load_data, forecast, monthly_summary, PRICE, PRODUCTION

st.set_page_config(page_title="CocoPrice | Market Intelligence", page_icon="🥥", layout="wide")
st.markdown("""
<style>
.block-container {padding-top:2rem; padding-bottom:3rem}
[data-testid="stSidebar"] {border-right:1px solid #dce8df}
[data-testid="stMetric"] {background:#fff;border:1px solid #dce8df;border-radius:12px;padding:15px;box-shadow:0 3px 12px #1b45270a}
[data-testid="stMetricLabel"] {color:#52705a}
.hero {background:linear-gradient(115deg,#103a2a,#236c48);padding:26px 30px;color:#fff;border-radius:16px;margin-bottom:20px}
.hero h1 {font-size:2.2rem;margin:0;color:white}
.hero p {margin:.6rem 0 0;color:#e3f1e7;font-size:1rem}
</style>
""", unsafe_allow_html=True)
st.sidebar.title("🥥 CocoPrice")
st.sidebar.caption("Agricultural market intelligence")
page = st.sidebar.radio("Navigation", ["Market overview", "Price forecasting", "Production analysis", "Data & reports"])
uploaded = st.sidebar.file_uploader("Replace dataset (CSV)", type="csv")
try:
    data = load_data(uploaded if uploaded is not None else Path(__file__).parent/"CocoPrice_Synthetic_Dataset.csv")
except Exception as exc:
    st.error(f"Dataset could not be loaded: {exc}")
    st.stop()
location = st.sidebar.selectbox("Location", sorted(data.location.unique()))
local = data[data.location == location]
commodity = st.sidebar.selectbox("Commodity", sorted(local.commodity.unique()))
series = local[local.commodity == commodity].sort_values("date").copy()
years = sorted(series.year.unique())
year_options = st.sidebar.multiselect("Years (overview and reports)", years, default=years)
view = series[series.year.isin(year_options)].copy()
if view.empty:
    st.warning("Select at least one year.")
    st.stop()
synthetic = series.data_status.str.contains("synthetic|simulat|demo|not official", case=False, regex=True).any()
st.markdown('<div class="hero"><h1>CocoPrice</h1><p>Coconut Market Price Monitoring &amp; Predictive Analytics System</p></div>', unsafe_allow_html=True)
st.caption(f"{location}  •  {commodity}")
if synthetic:
    st.warning("Prototype dataset — simulated prices and production, not official agricultural records. Outputs are demonstrations, not selling recommendations.")
else:
    st.info("Uploaded dataset. Source labels are supplied by the uploader and are not independently verified.")
last = view.iloc[-1]
prev = view[view.date == last.date-pd.offsets.MonthBegin(1)]
change = (last[PRICE]/prev.iloc[0][PRICE]-1)*100 if not prev.empty else None
def price_chart(frame):
    return frame.set_index("date")[[PRICE]].rename(columns={PRICE:"Farmgate price (PHP/kg)"})
def display_table(frame):
    st.dataframe(frame, use_container_width=True, hide_index=True)
if page == "Market overview":
    st.subheader("Market overview")
    a,b,c,d = st.columns(4)
    a.metric("Latest selected price", f"₱{last[PRICE]:,.2f}/kg", f"{change:+.1f}% vs prior month" if change is not None else None)
    b.metric("Average price", f"₱{view[PRICE].mean():,.2f}/kg")
    c.metric("Highest price", f"₱{view[PRICE].max():,.2f}/kg")
    d.metric("Monthly records", f"{len(view):,}")
    left,right = st.columns([2,1])
    with left:
        st.subheader("Historical market price")
        st.line_chart(price_chart(view), color="#25855a")
    with right:
        st.subheader("Annual average")
        annual = view.groupby("year")[PRICE].mean().rename("PHP/kg")
        st.bar_chart(annual, color="#89ad6e")
    st.subheader("Commodity comparison")
    comparison=local[local.year.isin(year_options)].pivot(index="date",columns="commodity",values=PRICE)
    st.line_chart(comparison)
    st.subheader("Market observations")
    if change is not None:
        direction="increased" if change>0 else "decreased" if change<0 else "remained unchanged"
        st.write(f"The latest price {direction} by {abs(change):.1f}% compared with the preceding month.")
    high=view.loc[view[PRICE].idxmax()]
    low=view.loc[view[PRICE].idxmin()]
    st.write(f"Highest selected price: ₱{high[PRICE]:.2f}/kg ({high.date:%B %Y}). Lowest: ₱{low[PRICE]:.2f}/kg ({low.date:%B %Y}).")
    st.caption("Price patterns can support further market investigation. Consult verified local prices and actual operating costs before using market information.")
elif page=="Price forecasting":
    st.subheader("Price forecasting")
    st.caption("Uses the full selected commodity history, independent of the year filter.")
    horizon=st.slider("Forecast horizon (months)",1,12,6)
    try:
        predicted, metrics, comparisons, model=forecast(series,horizon)
        a,b,c=st.columns(3)
        a.metric("Selected model",model)
        b.metric("Validation MAE",f"₱{metrics.iloc[0]['MAE (PHP/kg)']:.2f}/kg")
        c.metric("Next-month estimate",f"₱{predicted.iloc[0].forecast_price_php_per_kg:.2f}/kg")
        historic=series.set_index("date")[PRICE].rename("Observed history")
        forward=predicted.set_index("date").forecast_price_php_per_kg.rename("Forecast")
        bridge=pd.concat([historic.iloc[-1:].rename("Forecast"),forward])
        st.line_chart(pd.concat([historic.tail(36),bridge],axis=1),color=["#24774e","#d99027"])
        st.subheader("Forecast table")
        display_table(predicted.assign(date=predicted.date.dt.strftime("%Y-%m")))
        st.download_button("Download forecast CSV", predicted.assign(data_status="MODEL ESTIMATE").to_csv(index=False),"CocoPrice_forecast.csv","text/csv")
        st.subheader("Model evaluation")
        st.caption("Both models predict the final 12 months from a fixed training cutoff. Lowest MAE selects the model; these are model-selection scores, not an independent test of future accuracy.")
        display_table(metrics.round(3))
        st.line_chart(comparisons)
        st.info("Predictions are point estimates, not guarantees. A historically recurring seasonal pattern may change after weather events, supply disruptions or demand shifts. Verify new observations before updating forecasts.")
    except ValueError as exc:
        st.warning(str(exc))
elif page=="Production analysis":
    st.subheader("Production analysis")
    a,b,c=st.columns(3)
    a.metric("Total recorded production",f"{view[PRODUCTION].sum():,.0f} kg")
    b.metric("Average monthly volume",f"{view[PRODUCTION].mean():,.0f} kg")
    corr=view[[PRICE,PRODUCTION]].corr().iloc[0,1]
    c.metric("Price-volume correlation",f"{corr:.2f}" if pd.notna(corr) else "N/A")
    st.line_chart(view.set_index("date")[[PRODUCTION]].rename(columns={PRODUCTION:"Monthly production (kg)"}),color="#25855a")
    st.subheader("Price vs. production")
    st.scatter_chart(view,x=PRODUCTION,y=PRICE,color="#296f4b")
    st.subheader("Seasonal price profile")
    season=monthly_summary(view)
    season.index=[calendar.month_abbr[m] for m in season.index]
    st.bar_chart(season["mean"].rename("Mean price (PHP/kg)"))
    st.caption("Months with no available observations are blank. Correlation is descriptive and does not establish causation.")
else:
    st.subheader("Data & reports")
    st.caption(f"{len(view):,} records match the selected filters. Dataset status: {', '.join(series.data_status.unique())}")
    st.download_button("Download filtered dataset",view.drop(columns="location").to_csv(index=False),"CocoPrice_filtered.csv","text/csv")
    annual=view.groupby("year").agg(records=(PRICE,"count"),mean_price_php_per_kg=(PRICE,"mean"),min_price_php_per_kg=(PRICE,"min"),max_price_php_per_kg=(PRICE,"max"),production_kg=(PRODUCTION,"sum")).reset_index()
    annual=annual.round(2)
    annual["data_status"]="SYNTHETIC" if synthetic else "UPLOADED - UNVERIFIED"
    st.download_button("Download annual summary",annual.to_csv(index=False),"CocoPrice_annual_report.csv","text/csv")
    st.write("Annual summary")
    display_table(annual)
    st.write("Observation records")
    display_table(view.drop(columns="location").assign(date=view.date.dt.strftime("%Y-%m")))
    st.markdown("**Data provenance:** The bundled CSV is synthetic. For final research, replace it with authorized records from the Municipal Agriculture Office, PSA or PCA. Regional and municipal data must not be presented as interchangeable.")
st.divider()
st.caption("CocoPrice · BSIS Capstone 1 prototype · Rosario, Agusan del Sur")
