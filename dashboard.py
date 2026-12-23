
import os
import sys
import json
import streamlit as st
import altair as alt
import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from main import SupplyChainAI

st.set_page_config(
    page_title="Sales Forecasting & Inventory Optimization",
    page_icon="📦",
    layout="wide"
)

# --------------------------------------------------
# 2. LOAD PROJECT DATA
# --------------------------------------------------

@st.cache_resource
def load_ai():
    return SupplyChainAI()


@st.cache_data
def load_inventory():
    path = os.path.join(
        BASE_DIR,
        "dataset",
        "inventory_recommendations_demo.csv"
    )

    data = pd.read_csv(path)

    return data.rename(
        columns={"demo_current_stock": "current_stock"}
    )


@st.cache_data
def load_metrics():
    path = os.path.join(
        BASE_DIR,
        "models",
        "demand_forecasting_metrics.json"
    )

    with open(path, "r") as file:
        return json.load(file)


ai = load_ai()
inventory = load_inventory()
metrics = load_metrics()

# --------------------------------------------------
# 3. GENERATE AI RESULTS
# --------------------------------------------------

@st.cache_data
def generate_forecasts():
    return ai.forecaster.forecast_future(
        historical_data=ai.historical_data,
        days=14
    )


forecasts = generate_forecasts()

recommendations = ai.generate_inventory_recommendations(
    current_inventory=inventory,
    forecast_days=14
)

history = ai.historical_data.copy()

# --------------------------------------------------
# 4. HEADER
# --------------------------------------------------

st.title("📦 Sales Forecasting & Inventory Optimization System")

st.caption(
    "AI-powered demand forecasting and inventory management"
)

st.divider()

# --------------------------------------------------
# 5. KPI CARDS
# --------------------------------------------------

total_revenue = history["revenue"].sum()

products_tracked = history["product"].nunique()

critical_alerts = (
    recommendations["reorder_status"] == "REORDER REQUIRED"
).sum()

mape = metrics.get("MAPE")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Historical Revenue",
    f"{total_revenue:,.0f}"
)

col2.metric(
    "Products Tracked",
    products_tracked
)

col3.metric(
    "Reorder Alerts",
    int(critical_alerts)
)

col4.metric(
    "Forecast MAPE",
    f"{mape:.2f}%" if mape is not None else "N/A"
)

st.caption(
    "Revenue is the historical dataset total. "
    "MAPE is forecast error, not forecast accuracy."
)

st.divider()

# --------------------------------------------------
# 6. FILTERS
# --------------------------------------------------

st.subheader("Dashboard Filters")

filter_col1, filter_col2 = st.columns(2)

with filter_col1:
    selected_product = st.selectbox(
        "Select Product",
        sorted(history["product"].unique())
    )

with filter_col2:
    selected_store = st.selectbox(
        "Select Store",
        sorted(history["store"].unique())
    )

selected_history = history[
    (history["product"] == selected_product)
    & (history["store"] == selected_store)
].sort_values("date")

selected_forecast = forecasts[
    (forecasts["product"] == selected_product)
    & (forecasts["store"] == selected_store)
].sort_values("date")

selected_recommendation = recommendations[
    (recommendations["product"] == selected_product)
    & (recommendations["store"] == selected_store)
]

selected_stock_row = inventory[
    (inventory["product"] == selected_product)
    & (inventory["store"] == selected_store)
]

if selected_recommendation.empty or selected_stock_row.empty:
    st.error("No inventory recommendation found for this selection.")
    st.stop()

# --------------------------------------------------
# 7. HISTORICAL SALES AND FUTURE FORECAST
# --------------------------------------------------

st.subheader("📈 Historical Sales & Future Demand Forecast")

actual_data = selected_history.tail(30)[
    ["date", "units_sold"]
].rename(columns={"units_sold": "Actual Sales"})

future_data = selected_forecast[
    ["date", "predicted_demand"]
].rename(columns={"predicted_demand": "Forecast Demand"})

actual_data = actual_data.set_index("date")
future_data = future_data.set_index("date")

combined_chart = actual_data.join(
    future_data,
    how="outer"
)

# Show the date on hover, but hide the numeric sales/forecast value.
chart_data = (
    combined_chart
    .rename_axis("Date")
    .reset_index()
    .melt(id_vars="Date", var_name="Series", value_name="Demand")
    .dropna(subset=["Demand"])
)

sales_chart = (
    alt.Chart(chart_data)
    .mark_line()
    .encode(
        x=alt.X("Date:T", title="Date"),
        y=alt.Y("Demand:Q", title="Units"),
        color=alt.Color("Series:N", title=""),
        tooltip=[
            alt.Tooltip("Date:T", title="Date", format="%b %d, %Y")
        ]
    )
    .properties(height=380)
)

st.altair_chart(sales_chart, use_container_width=True)

st.caption(
    "Historical actual sales and future recursive predictions. "
    "These are separate time periods, not a same-period backtest."
)

# --------------------------------------------------
# 10. REVENUE BY CATEGORY
# --------------------------------------------------

st.divider()

st.subheader("💰 Revenue by Category")

category_revenue = history.groupby(
    "category"
)["revenue"].sum().sort_values(ascending=True)

st.bar_chart(category_revenue)

# --------------------------------------------------
# 11. MONTHLY SALES BY STORE
# --------------------------------------------------

st.subheader("📅 Monthly Sales by Store")

monthly_sales = history.copy()

monthly_sales["Month"] = monthly_sales["date"].dt.month_name()
monthly_sales["Month_Number"] = monthly_sales["date"].dt.month

monthly_store_options = sorted(monthly_sales["store"].dropna().unique())

selected_monthly_store = st.selectbox(
    "Select Store",
    options=monthly_store_options,
    key="monthly_sales_store"
)

monthly_summary = (
    monthly_sales[monthly_sales["store"] == selected_monthly_store]
    .groupby(["Month_Number", "Month"])["units_sold"]
    .sum()
    .reset_index()
    .sort_values("Month_Number")
)

monthly_chart_data = monthly_summary.set_index("Month")[
    ["units_sold"]
].rename(columns={"units_sold": "Units Sold"})

st.line_chart(monthly_chart_data)

st.caption(
    f"Monthly sales for {selected_monthly_store}. "
    "Each month combines the available historical years."
)

# --------------------------------------------------
# 10. SIMPLE INVENTORY REORDER RECOMMENDATION

st.divider()

st.subheader("📦 Inventory Reorder Recommendation")

# Show the recommendation for the product and store selected in the filters.
recommendation = selected_recommendation.iloc[0]
stock_info = selected_stock_row.iloc[0]

current_stock = float(stock_info["current_stock"])
reorder_point = float(recommendation["reorder_point"])
order_quantity = max(
    0, int(np.ceil(recommendation["recommended_order_quantity"]))
)
average_daily_demand = float(recommendation["average_daily_forecast"])
days_left = (
    current_stock / average_daily_demand
    if average_daily_demand > 0
    else np.nan
)
reorder_status = str(recommendation["reorder_status"])

st.markdown(
    f"Recommendation for **{selected_product}** at **{selected_store}**"
)

if reorder_status == "REORDER REQUIRED":
    st.warning(
        f"Reorder recommended: order **{order_quantity:,} units** of "
        f"{selected_product} for {selected_store}."
    )
else:
    st.success(
        f"No reorder is needed right now for {selected_product} "
        f"at {selected_store}."
    )

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric("Current Stock", f"{current_stock:,.0f} units")
metric2.metric("Reorder Point", f"{reorder_point:,.0f} units")
metric3.metric("Average Daily Demand", f"{average_daily_demand:,.1f} units")
metric4.metric(
    "Recommended Order",
    f"{order_quantity:,} units" if reorder_status == "REORDER REQUIRED" else "0 units"
)

if pd.notna(days_left):
    st.caption(f"At the forecast demand rate, current stock represents about {days_left:.1f} days of stock.")

st.divider()

st.subheader("📋 All Inventory Reorder Recommendations")

table = recommendations.copy()

table = table.rename(columns={
    "product": "Product",
    "store": "Store",
    "average_daily_forecast": "Avg Daily Demand",
    "reorder_point": "Reorder Point",
    "current_stock": "Current Stock",
    "recommended_order_quantity": "Recommended Order",
    "reorder_status": "Status"
})

display_columns = [
    "Product",
    "Store",
    "Current Stock",
    "Avg Daily Demand",
    "Reorder Point",
    "Recommended Order",
    "Status"
]

table = table[display_columns]

st.dataframe(
    table.style.map(
        lambda value: (
            "background-color: #ffcccc; color: #990000"
            if value == "REORDER REQUIRED"
            else "background-color: #d9f2df; color: #14532d"
        ),
        subset=["Status"]
    ).format({
        "Current Stock": "{:,.0f}",
        "Avg Daily Demand": "{:.1f}",
        "Reorder Point": "{:,.0f}",
        "Recommended Order": "{:,.0f}"
    }),
    use_container_width=True,
    hide_index=True
)

# 13. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Supply Chain AI | Demand Forecasting & Inventory Reorder Recommendations | "
    "Local demonstration using historical and simulated inventory data"
)
