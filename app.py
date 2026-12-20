
import streamlit as st
import pandas as pd
import plotly.express as px
import os

# Page configuration
st.set_page_config(
    page_title="Electricity Demand & Drift Analysis",
    page_icon="⚡",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)

# Load project data
@st.cache_data
def load_data():
    demand = pd.read_csv("dataset/processed_electricity.csv")
    demand["Timestamp"] = pd.to_datetime(demand["Timestamp"])

    comparison = pd.read_csv(
        "dataset/final_model_comparison.csv"
    )

    adwin = pd.read_csv("dataset/adwin_results.csv")
    page_hinkley = pd.read_csv(
        "dataset/page_hinkley_normalized_results.csv"
    )

    return demand, comparison, adwin, page_hinkley


demand, comparison, adwin, page_hinkley = load_data()

# Sidebar
st.sidebar.title("⚡ Project Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Dashboard",
        "Demand Analysis",
        "Drift Detection",
        "Model Comparison",
        "About Project"
    ]
)

# Header
st.title("⚡ Electricity Demand Forecasting")
st.caption(
    "Comparative Analysis of Concept Drift Detection "
    "and Model Adaptation Strategies"
)

st.divider()

# Dashboard
if page == "Dashboard":

    st.subheader("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Observations",
        f"{len(demand):,}"
    )

    col2.metric(
        "ADWIN Alerts",
        int(adwin["Drift_Detected"].sum())
    )

    col3.metric(
        "Page-Hinkley Alerts",
        int(page_hinkley["Drift_Detected"].sum())
    )

    col4.metric(
        "Forecasting Models",
        "4"
    )

    st.subheader("Dataset Information")

    c1, c2 = st.columns(2)

    c1.write("**Start Date**")
    c1.write(str(demand["Timestamp"].min()))

    c2.write("**End Date**")
    c2.write(str(demand["Timestamp"].max()))

    st.subheader("Project Description")

    st.write("""
    This project investigates electricity demand forecasting
    under changing data patterns.

    It compares concept drift detection methods and model
    adaptation strategies to understand their impact on
    forecasting performance.
    """)

    st.subheader("Project Workflow")

    st.markdown("""
    1. Dataset inspection and preprocessing
    2. Feature engineering
    3. Baseline forecasting
    4. Concept drift detection
    5. Model adaptation
    6. Comparative evaluation
    """)

# Demand Analysis
elif page == "Demand Analysis":

    st.subheader("Electricity Demand Analysis")

    st.write(
        "Explore the electricity demand pattern over time."
    )

    sample_size = st.slider(
        "Number of observations to display",
        min_value=500,
        max_value=len(demand),
        value=5000,
        step=500
    )

    sample = demand.iloc[:sample_size]

    fig = px.line(
        sample,
        x="Timestamp",
        y="Total_Demand",
        title="Electricity Demand Over Time"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Demand Statistics")
    st.dataframe(
        demand["Total_Demand"].describe().to_frame(),
        use_container_width=True
    )

# Drift Detection
elif page == "Drift Detection":

    st.subheader("Concept Drift Detection")

    col1, col2 = st.columns(2)

    col1.metric(
        "ADWIN Detections",
        int(adwin["Drift_Detected"].sum())
    )

    col2.metric(
        "Page-Hinkley Detections",
        int(page_hinkley["Drift_Detected"].sum())
    )

    detector_choice = st.selectbox(
        "Choose detector",
        ["ADWIN", "Page-Hinkley"]
    )

    selected = (
        adwin if detector_choice == "ADWIN"
        else page_hinkley
    )

    st.write(
        f"Showing results from {detector_choice}"
    )

    st.dataframe(
        selected.head(100),
        use_container_width=True
    )

    st.info(
        "These are candidate changes detected in the "
        "prediction-error stream, not independently "
        "verified ground-truth drift events."
    )

# Model Comparison
elif page == "Model Comparison":

    st.subheader("Forecasting Model Comparison")

    overall = comparison[
        comparison["Period"] == "Overall"
    ]

    st.dataframe(
        overall,
        use_container_width=True,
        hide_index=True
    )

    metric = st.selectbox(
        "Choose evaluation metric",
        ["MAE", "RMSE"]
    )

    fig = px.bar(
        overall,
        x="Model",
        y=metric,
        color="Model",
        title=f"Overall Model Comparison - {metric}",
        text=metric
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Final Comparison Graph")

    graph_path = "dataset/final_model_comparison.png"

    if os.path.exists(graph_path):
        st.image(
            graph_path,
            caption="Final MAE and RMSE Comparison",
            use_container_width=True
        )

# About Project
elif page == "About Project":

    st.subheader("About the Research")

    st.write("""
    **Research Title:**

    Comparative Analysis of Concept Drift Detection and
    Model Adaptation Strategies for Electricity Demand Forecasting.
    """)

    st.subheader("Research Objectives")

    st.markdown("""
    - Study changes in electricity demand patterns.
    - Apply ADWIN and Page-Hinkley drift detectors.
    - Compare forecasting and adaptation strategies.
    - Evaluate model performance using MAE and RMSE.
    """)

    st.subheader("Models Used")

    st.markdown("""
    1. Random Forest Regressor
    2. Incremental SGD Regressor
    3. Rolling-Window Random Forest
    4. ADWIN-Triggered SGD
    """)

    st.subheader("Evaluation Metrics")

    st.write("MAE: Mean Absolute Error")
    st.write("RMSE: Root Mean Squared Error")

st.sidebar.divider()
st.sidebar.caption("M.Tech Minor Project | 2026")
