
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="SmartSales",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA = BASE_DIR / "dashboard_data"

st.write("Application directory:", str(BASE_DIR))
st.write("Data directory:", str(DATA))
st.write("Data folder exists:", DATA.exists())

st.write("Available CSV files:")

csv_files = [
    str(f.relative_to(BASE_DIR))
    for f in BASE_DIR.rglob("*.csv")
]

st.write(csv_files)

if not (DATA / "historical_sales.csv").exists():
    st.error("Historical sales CSV file not found.")
    st.stop()

@st.cache_data
def load_data():
    historical = pd.read_csv(DATA / "historical_sales.csv")
    forecast = pd.read_csv(DATA / "future_sales.csv")
    comparison = pd.read_csv(DATA / "model_comparison.csv")
    inventory = pd.read_csv(DATA / "inventory.csv")
    products = pd.read_csv(DATA / "product_sales.csv")
    promotions = pd.read_csv(DATA / "promotions.csv")

    historical["date"] = pd.to_datetime(historical["date"])
    forecast["date"] = pd.to_datetime(forecast["date"])

    return historical, forecast, comparison, inventory, products, promotions

historical, forecast, comparison, inventory, products, promotions = load_data()

# Sidebar
st.sidebar.title("SmartSales")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Historical Sales",
        "Sales Forecast",
        "Model Performance",
        "Product Analysis",
        "Inventory Management",
        "About the Project"
    ]
)

st.sidebar.divider()
st.sidebar.caption("MBIS5003 | Sales Forecasting Project")

# Overview
if page == "Overview":

    st.title("SmartSales Analytics Dashboard")
    st.write("AI-Enhanced Sales Forecasting and Inventory Decision Support")

    improvement = (
        (comparison.iloc[0]["MAE"] -
         comparison.iloc[1]["MAE"]) /
        comparison.iloc[0]["MAE"] * 100
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Historical Sales",
        f"{historical['sales'].sum():,.0f}"
    )

    c2.metric(
        "Forecast Sales",
        f"{forecast['predicted_sales'].sum():,.0f}"
    )

    c3.metric(
        "MAE Improvement",
        f"{improvement:.2f}%"
    )

    c4.metric(
        "Understocked Categories",
        len(inventory[
            inventory["Stock Status"] == "Understocked"
        ])
    )

    st.caption("Inventory indicators use simulated stock levels.")

    st.subheader("Sales Forecast")

    fig = px.line(
        forecast,
        x="date",
        y="predicted_sales",
        markers=True
    )

    st.plotly_chart(fig, use_container_width=True)

# Historical Sales
elif page == "Historical Sales":

    st.title("Historical Sales Analysis")

    dates = st.date_input(
        "Select date range",
        value=[
            historical["date"].min().date(),
            historical["date"].max().date()
        ]
    )

    filtered = historical.copy()

    if len(dates) == 2:
        filtered = historical[
            (historical["date"] >= pd.Timestamp(dates[0])) &
            (historical["date"] <= pd.Timestamp(dates[1]))
        ]

    fig = px.line(
        filtered,
        x="date",
        y="sales",
        title="Historical Sales Trends"
    )

    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(filtered, use_container_width=True)

# Sales Forecast
elif page == "Sales Forecast":

    st.title("Future Sales Forecast")

    st.info(
        "Forecasts refer to the historical Kaggle competition period."
    )

    fig = px.line(
        forecast,
        x="date",
        y="predicted_sales",
        markers=True,
        title="Predicted Daily Sales"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(forecast, use_container_width=True)

    st.download_button(
        "Download Forecast Results",
        forecast.to_csv(index=False),
        "sales_forecast.csv",
        "text/csv"
    )

# Model Performance
elif page == "Model Performance":

    st.title("Forecasting Model Evaluation")

    st.dataframe(comparison, use_container_width=True)

    fig = px.bar(
        comparison,
        x="Model",
        y=["MAE", "RMSE"],
        barmode="group",
        title="Baseline vs Random Forest"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.bar(
        comparison,
        x="Model",
        y="RMSLE",
        title="RMSLE Comparison"
    )

    st.plotly_chart(fig2, use_container_width=True)

# Product Analysis
elif page == "Product Analysis":

    st.title("Product and Promotional Analysis")

    fig = px.bar(
        products,
        x="sales",
        y="family",
        orientation="h",
        title="Top Product Categories"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.bar(
        promotions,
        x="promotion_status",
        y="sales",
        color="promotion_status",
        title="Promotional Sales Analysis"
    )

    st.plotly_chart(fig2, use_container_width=True)

# Inventory
elif page == "Inventory Management":

    st.title("Inventory Decision Support")

    st.warning(
        "Inventory levels are simulated for academic demonstration."
    )

    statuses = st.multiselect(
        "Filter Stock Status",
        inventory["Stock Status"].unique(),
        default=list(inventory["Stock Status"].unique())
    )

    filtered = inventory[
        inventory["Stock Status"].isin(statuses)
    ]

    fig = px.bar(
        filtered,
        x="Product Category",
        y=["Current Stock", "Required Stock"],
        barmode="group",
        title="Stock Availability vs Required Stock"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(filtered, use_container_width=True)

    st.download_button(
        "Download Inventory Recommendations",
        filtered.to_csv(index=False),
        "inventory_recommendations.csv",
        "text/csv"
    )

# About
elif page == "About the Project":

    st.title("About SmartSales")

    st.write("""
    SmartSales is an AI-assisted sales forecasting
    and inventory decision support system.

    Technologies:
    Python, Google Colab, Random Forest,
    Plotly, Streamlit and GitHub.

    Dataset:
    Corporación Favorita - Store Sales
    Time Series Forecasting.

    Limitations:
    The dataset represents physical retail sales.
    Inventory levels are simulated.
    Forecasts require human review before
    business decisions are made.

    AI Disclosure:
    ChatGPT assisted with planning, development,
    debugging and documentation.
    """)

st.divider()
st.caption("SmartSales | MBIS5003 Academic Project")
