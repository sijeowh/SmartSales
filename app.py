
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="SmartSales",
    page_icon="📊",
    layout="wide"
)

# Corrected CSV file location
DATA = Path(__file__).resolve().parent

# Validate required CSV files
required_files = [
    "historical_sales.csv",
    "future_sales.csv",
    "model_comparison.csv",
    "inventory.csv",
    "product_sales.csv",
    "promotions.csv"
]

missing_files = [
    filename for filename in required_files
    if not (DATA / filename).is_file()
]

if missing_files:
    st.error("Required dashboard data files are missing.")
    for filename in missing_files:
        st.write(filename)
    st.stop()

# Load dashboard data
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

    historical = historical.sort_values("date")
    forecast = forecast.sort_values("date")

    return (
        historical,
        forecast,
        comparison,
        inventory,
        products,
        promotions
    )

(
    historical,
    forecast,
    comparison,
    inventory,
    products,
    promotions
) = load_data()

# Sidebar
st.sidebar.title("📊 SmartSales")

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

# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.title("SmartSales Analytics Dashboard")

    st.write(
        "AI-Enhanced Sales Forecasting "
        "and Inventory Decision Support"
    )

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

    st.caption(
        "Inventory indicators use simulated stock levels. "
        "Forecasts cover the historical Kaggle test period."
    )

    st.divider()

    st.subheader("Sales Forecast")

    fig = px.line(
        forecast,
        x="date",
        y="predicted_sales",
        markers=True,
        template="plotly_white",
        labels={
            "date": "Date",
            "predicted_sales": "Predicted Sales"
        }
    )

    fig.update_traces(
        line_color="#2563EB",
        line_width=3
    )

    st.plotly_chart(fig, width="stretch")

# ==========================================
# HISTORICAL SALES
# ==========================================

elif page == "Historical Sales":

    st.title("Historical Sales Analysis")

    dates = st.date_input(
        "Select date range",
        value=(
            historical["date"].min().date(),
            historical["date"].max().date()
        ),
        min_value=historical["date"].min().date(),
        max_value=historical["date"].max().date()
    )

    filtered = historical.copy()

    if isinstance(dates, (tuple, list)) and len(dates) == 2:

        filtered = historical[
            (historical["date"] >= pd.Timestamp(dates[0])) &
            (historical["date"] <= pd.Timestamp(dates[1]))
        ]

    fig = px.line(
        filtered,
        x="date",
        y="sales",
        title="Historical Sales Trends",
        template="plotly_white",
        labels={
            "date": "Date",
            "sales": "Total Sales"
        }
    )

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True
    )

# ==========================================
# SALES FORECAST
# ==========================================

elif page == "Sales Forecast":

    st.title("Future Sales Forecast")

    st.info(
        "Forecasts refer to the historical "
        "Kaggle competition period."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Forecast",
        f"{forecast['predicted_sales'].sum():,.0f}"
    )

    c2.metric(
        "Average Daily Forecast",
        f"{forecast['predicted_sales'].mean():,.0f}"
    )

    c3.metric(
        "Forecast Days",
        forecast["date"].nunique()
    )

    fig = px.line(
        forecast,
        x="date",
        y="predicted_sales",
        markers=True,
        title="Predicted Daily Sales",
        template="plotly_white"
    )

    fig.update_traces(
        line_color="#2563EB",
        line_width=3
    )

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        forecast,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download Forecast Results",
        forecast.to_csv(index=False),
        "sales_forecast.csv",
        "text/csv"
    )

# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("Forecasting Model Evaluation")

    st.write(
        "Comparison between the Seasonal Naive "
        "baseline and improved Random Forest model."
    )

    c1, c2, c3 = st.columns(3)

    for column, metric in zip(
        [c1, c2, c3],
        ["MAE", "RMSE", "RMSLE"]
    ):

        baseline_value = comparison.iloc[0][metric]
        improved_value = comparison.iloc[1][metric]

        improvement = (
            (baseline_value - improved_value) /
            baseline_value * 100
        )

        column.metric(
            f"{metric} Improvement",
            f"{improvement:.2f}%"
        )

    st.dataframe(
        comparison,
        width="stretch",
        hide_index=True
    )

    fig = px.bar(
        comparison,
        x="Model",
        y=["MAE", "RMSE"],
        barmode="group",
        title="Baseline vs Random Forest",
        template="plotly_white",
        color_discrete_sequence=[
            "#2563EB",
            "#F59E0B"
        ]
    )

    st.plotly_chart(fig, width="stretch")

    fig2 = px.bar(
        comparison,
        x="Model",
        y="RMSLE",
        title="RMSLE Comparison",
        template="plotly_white"
    )

    st.plotly_chart(fig2, width="stretch")

    st.caption(
        "Lower MAE, RMSE and RMSLE values "
        "indicate better forecasting performance."
    )

# ==========================================
# PRODUCT ANALYSIS
# ==========================================

elif page == "Product Analysis":

    st.title("Product and Promotional Analysis")

    fig = px.bar(
        products,
        x="sales",
        y="family",
        orientation="h",
        title="Top Product Categories",
        template="plotly_white",
        color="sales",
        color_continuous_scale="Blues"
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(fig, width="stretch")

    fig2 = px.bar(
        promotions,
        x="promotion_status",
        y="sales",
        color="promotion_status",
        title="Average Sales by Promotion Status",
        template="plotly_white"
    )

    st.plotly_chart(fig2, width="stretch")

    st.caption(
        "Promotional sales differences show associations "
        "and do not establish causation."
    )

# ==========================================
# INVENTORY MANAGEMENT
# ==========================================

elif page == "Inventory Management":

    st.title("Inventory Decision Support")

    st.warning(
        "Inventory levels are simulated "
        "for academic demonstration."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Understocked",
        len(inventory[
            inventory["Stock Status"] == "Understocked"
        ])
    )

    c2.metric(
        "Overstocked",
        len(inventory[
            inventory["Stock Status"] == "Overstocked"
        ])
    )

    c3.metric(
        "Healthy Stock",
        len(inventory[
            inventory["Stock Status"] == "Healthy Stock"
        ])
    )

    c4.metric(
        "Below Safety Stock",
        len(inventory[
            inventory["Stock Status"] == "Below Safety Stock"
        ])
    )

    available_statuses = (
        inventory["Stock Status"].dropna().unique().tolist()
    )

    statuses = st.multiselect(
        "Filter Stock Status",
        available_statuses,
        default=available_statuses
    )

    filtered = inventory[
        inventory["Stock Status"].isin(statuses)
    ]

    fig = px.bar(
        filtered,
        x="Product Category",
        y=["Current Stock", "Required Stock"],
        barmode="group",
        title="Stock Availability vs Required Stock",
        template="plotly_white",
        color_discrete_sequence=[
            "#2563EB",
            "#F59E0B"
        ]
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Inventory Status Distribution")

    status_summary = (
        filtered["Stock Status"]
        .value_counts()
        .rename_axis("Status")
        .reset_index(name="Categories")
    )

    fig2 = px.pie(
        status_summary,
        names="Status",
        values="Categories",
        hole=0.4,
        color="Status",
        color_discrete_map={
            "Understocked": "#DC2626",
            "Overstocked": "#F59E0B",
            "Healthy Stock": "#16A34A",
            "Below Safety Stock": "#2563EB"
        }
    )

    st.plotly_chart(fig2, width="stretch")

    st.subheader("Inventory Recommendations")

    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download Inventory Recommendations",
        filtered.to_csv(index=False),
        "inventory_recommendations.csv",
        "text/csv"
    )

    st.caption(
        "Stock recommendations require human review "
        "before purchasing decisions are made."
    )

# ==========================================
# ABOUT THE PROJECT
# ==========================================

elif page == "About the Project":

    st.title("About SmartSales")

    st.subheader("Project Overview")

    st.write("""
    SmartSales is an AI-assisted sales forecasting
    and inventory decision support system designed
    to support data-driven business decisions.
    """)

    st.subheader("Project Objectives")

    st.markdown("""
    - Improve sales forecasting accuracy.
    - Identify historical sales patterns.
    - Analyse promotional activities.
    - Support inventory planning.
    - Reduce potential stock shortages and overstocking.
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Google Colab
    - Pandas and NumPy
    - Scikit-learn
    - Random Forest
    - Plotly
    - Streamlit
    - GitHub
    """)

    st.subheader("Dataset")

    st.markdown("""
    Corporación Favorita – Store Sales Time Series
    Forecasting.

    [View Kaggle Dataset](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)
    """)

    st.subheader("Responsible AI and Limitations")

    st.markdown("""
    - The dataset represents physical retail sales.
    - Inventory levels are simulated.
    - Forecasting accuracy is based on a selected historical test period.
    - Forecasting errors may vary across product categories.
    - Inventory recommendations require human oversight.
    - The application displays precomputed forecasts rather than training models live.
    """)

    st.subheader("AI Disclosure")

    st.write("""
    ChatGPT assisted with project planning,
    code development, debugging and documentation.
    AI-generated outputs require human review
    and validation.
    """)

# Footer
st.divider()
st.caption(
    "SmartSales | MBIS5003 Academic Project | V2.0"
)
