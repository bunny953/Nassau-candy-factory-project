# ==========================================
# Nassau Candy AI Logistics System
# Main Streamlit Application
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="Nassau Candy AI Logistics System",
    page_icon="🍬",
    layout="wide",
    initial_sidebar_state="expanded"
)
def load_css(file_name):
    with open(file_name) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

import os

css_path = os.path.join(os.path.dirname(__file__), "style.css")
load_css(css_path)
# ==========================================
# Load Datasets
# ==========================================
@st.cache_data
def load_data():

    factory_df = pd.read_csv("factory_reallocation_dataset.csv")

    shipment_df = pd.read_csv("shipments.csv")

    candy_df = pd.read_csv("candy_distribution_datasets.csv")

    return factory_df, shipment_df, candy_df


factory_df, shipment_df, candy_df = load_data()


# ==========================================
# Load Candy ML Model
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load("models/candy_distribution_model.pkl")

    scaler = joblib.load("models/candy_scaler.pkl")

    return model, scaler


candy_model, candy_scaler = load_model()
st.sidebar.title("🍬 Nassau Candy")

page = st.sidebar.radio(
    "Choose Module",
    [
        "🏠 Home",
        "🏭 Factory Reallocation",
        "🚚 Shipping Optimization",
        "🍬 Candy Recommendation",
        "📊 Analytics",
        "ℹ About"
    ]
)

if page == "🏠 Home":

    st.title("🍬 Nassau Candy AI Logistics System")

    st.markdown(
        "Welcome to the integrated AI dashboard for Factory Reallocation, Shipping Optimization, and Candy Distribution."
    )
elif page == "🏭 Factory Reallocation":

    st.title("🏭 Factory Reallocation Dashboard")

    st.markdown("### Factory Performance Overview")

    # ==========================
    # KPI CARDS
    # ==========================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Factories",
        factory_df["Factory_ID"].nunique()
    )

    col2.metric(
        "Products",
        factory_df["Product"].nunique()
    )

    col3.metric(
        "Total Capacity",
        int(factory_df["Capacity"].sum())
    )

    col4.metric(
        "Total Production",
        int(factory_df["Current_Production"].sum())
    )

    st.markdown("---")

    # ==========================
    # FACTORY CAPACITY
    # ==========================

    st.subheader("🏭 Factory Capacity")

    fig = px.bar(
        factory_df,
        x="Factory_Name",
        y="Capacity",
        color="Region",
        title="Capacity of Each Factory"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ==========================
    # CURRENT PRODUCTION
    # ==========================

    st.subheader("📦 Current Production")

    fig2 = px.bar(
        factory_df,
        x="Factory_Name",
        y="Current_Production",
        color="Region",
        title="Current Production by Factory"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # ==========================
    # PRODUCTION COST
    # ==========================

    st.subheader("💰 Production Cost Analysis")

    fig3 = px.scatter(
        factory_df,
        x="Capacity",
        y="Cost_Per_Unit",
        color="Region",
        size="Demand",
        hover_name="Factory_Name",
        title="Capacity vs Cost Per Unit"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # ==========================
    # REGIONAL DISTRIBUTION
    # ==========================

    st.subheader("🌍 Regional Distribution")

    fig4 = px.pie(
        factory_df,
        names="Region",
        values="Capacity",
        title="Capacity by Region"
    )

    st.plotly_chart(fig4, use_container_width=True)

    # ==========================
    # DATASET
    # ==========================

    st.markdown("---")

    st.subheader("📋 Factory Dataset")

    st.dataframe(factory_df)

    # ==========================
    # BUSINESS INSIGHTS
    # ==========================

    st.markdown("---")

    st.subheader("📈 Business Insights")

    highest_capacity = factory_df.loc[
        factory_df["Capacity"].idxmax(),
        "Factory_Name"
    ]

    highest_production = factory_df.loc[
        factory_df["Current_Production"].idxmax(),
        "Factory_Name"
    ]

    avg_cost = factory_df["Cost_Per_Unit"].mean()

    st.success(f"🏭 Highest Capacity Factory: **{highest_capacity}**")

    st.success(f"📦 Highest Production Factory: **{highest_production}**")

    st.info(f"💰 Average Production Cost per Unit: **${avg_cost:.2f}**")
elif page == "🚚 Shipping Optimization":

    st.title("🚚 Shipping Optimization Dashboard")

    st.markdown("### Shipping Performance Overview")

    # ==========================
    # FILTER
    # ==========================

    warehouse = st.selectbox(
        "Select Warehouse",
        ["All"] + sorted(shipment_df["Warehouse_ID"].unique().tolist())
    )

    if warehouse != "All":
        shipment_df = shipment_df[
            shipment_df["Warehouse_ID"] == warehouse
        ]

    # ==========================
    # KPI CARDS
    # ==========================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Shipments",
        shipment_df["Shipment_ID"].nunique()
    )

    col2.metric(
        "Total Shipping Cost ($)",
        f"{shipment_df['Shipping_Cost'].sum():,.0f}"
    )

    col3.metric(
        "Boxes Shipped",
        int(shipment_df["Boxes_Shipped"].sum())
    )

    col4.metric(
        "Average Distance (km)",
        round(shipment_df["Distance_km"].mean(), 1)
    )

    st.markdown("---")

    # ==========================
    # GRAPH 1
    # ==========================

    st.subheader("Shipping Cost by Warehouse")

    fig1 = px.bar(
        shipment_df,
        x="Warehouse_ID",
        y="Shipping_Cost",
        color="Warehouse_ID",
        title="Shipping Cost by Warehouse"
    )

    st.plotly_chart(fig1, use_container_width=True)

    # ==========================
    # GRAPH 2
    # ==========================

    st.subheader("Distance vs Shipping Cost")

    fig2 = px.scatter(
        shipment_df,
        x="Distance_km",
        y="Shipping_Cost",
        color="Delivery_Status",
        size="Boxes_Shipped",
        hover_data=["Warehouse_ID", "Vehicle_ID"]
    )

    st.plotly_chart(fig2, use_container_width=True)

    # ==========================
    # GRAPH 3
    # ==========================

    st.subheader("Delivery Status")

    fig3 = px.pie(
        shipment_df,
        names="Delivery_Status",
        title="Delivery Status Distribution"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # ==========================
    # GRAPH 4
    # ==========================

    st.subheader("Traffic Level")

    fig4 = px.histogram(
        shipment_df,
        x="Traffic_Level",
        color="Traffic_Level"
    )

    st.plotly_chart(fig4, use_container_width=True)

    # ==========================
    # GRAPH 5
    # ==========================

    st.subheader("Vehicle Utilization")

    fig5 = px.box(
        shipment_df,
        y="Vehicle_Utilization_Percent",
        color="Delivery_Type"
    )

    st.plotly_chart(fig5, use_container_width=True)

    # ==========================
    # GRAPH 6
    # ==========================

    st.subheader("Top 10 Costliest Shipments")

    top10 = shipment_df.nlargest(
        10,
        "Shipping_Cost"
    )

    fig6 = px.bar(
        top10,
        x="Shipment_ID",
        y="Shipping_Cost",
        color="Warehouse_ID",
        title="Top 10 Costliest Shipments"
    )

    st.plotly_chart(fig6, use_container_width=True)

    # ==========================
    # DATASET
    # ==========================

    st.markdown("---")

    st.subheader("Shipment Dataset")

    st.dataframe(shipment_df)

    # ==========================
    # BUSINESS INSIGHTS
    # ==========================

    st.markdown("---")

    st.subheader("Business Insights")

    most_expensive = shipment_df.loc[
        shipment_df["Shipping_Cost"].idxmax(),
        "Shipment_ID"
    ]

    longest_route = shipment_df["Distance_km"].max()

    avg_cost = shipment_df["Shipping_Cost"].mean()

    st.success(f"🚚 Costliest Shipment: **{most_expensive}**")

    st.success(f"📏 Longest Distance: **{longest_route:.0f} km**")

    st.info(f"💰 Average Shipping Cost: **${avg_cost:.2f}**")
    
elif page == "🍬 Candy Recommendation":

    st.title("🍬 Candy Distribution Recommendation System")

    st.markdown("### Smart Candy Recommendation Dashboard")

    # ==========================
    # FILTER
    # ==========================

    region = st.selectbox(
        "Select Region",
        ["All"] + sorted(candy_df["Region"].unique().tolist())
    )

    if region != "All":
        candy_df = candy_df[candy_df["Region"] == region]

    # ==========================
    # KPI CARDS
    # ==========================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Stores",
        candy_df["Store_ID"].nunique()
    )

    col2.metric(
        "Candy Types",
        candy_df["Candy_Name"].nunique()
    )

    col3.metric(
        "Weekly Sales",
        int(candy_df["Weekly_Sales"].sum())
    )

    col4.metric(
        "Avg Recommendation Score",
        round(candy_df["Recommendation_Score"].mean(), 2)
    )

    st.markdown("---")

    # ==========================
    # GRAPH 1
    # ==========================

    st.subheader("🍬 Top Selling Candies")

    top_candies = candy_df.nlargest(10, "Weekly_Sales")

    fig1 = px.bar(
        top_candies,
        x="Candy_Name",
        y="Weekly_Sales",
        color="Candy_Category",
        title="Top 10 Selling Candies"
    )

    st.plotly_chart(fig1, use_container_width=True)

    # ==========================
    # GRAPH 2
    # ==========================

    st.subheader("📈 Recommendation Score Analysis")

    fig2 = px.scatter(
        candy_df,
        x="Weekly_Sales",
        y="Recommendation_Score",
        color="Demand_Level",
        size="Recommended_Boxes",
        hover_name="Candy_Name",
        title="Weekly Sales vs Recommendation Score"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # ==========================
    # GRAPH 3
    # ==========================

    st.subheader("📦 Inventory Status")

    fig3 = px.pie(
        candy_df,
        names="Inventory_Status",
        title="Inventory Status Distribution"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # ==========================
    # GRAPH 4
    # ==========================

    st.subheader("🌤 Seasonal Candy Distribution")

    fig4 = px.histogram(
        candy_df,
        x="Season",
        color="Candy_Category",
        title="Candy Categories by Season"
    )

    st.plotly_chart(fig4, use_container_width=True)

    # ==========================
    # GRAPH 5
    # ==========================

    st.subheader("💰 Cost vs Price")

    fig5 = px.scatter(
        candy_df,
        x="Cost_per_Box",
        y="Price_per_Box",
        color="Candy_Category",
        size="Weekly_Sales",
        hover_name="Candy_Name",
        title="Cost vs Selling Price"
    )

    st.plotly_chart(fig5, use_container_width=True)

    # ==========================
    # GRAPH 6
    # ==========================

    st.subheader("🏆 Top Recommended Candies")

    best = candy_df.nlargest(10, "Recommendation_Score")

    fig6 = px.bar(
        best,
        x="Candy_Name",
        y="Recommendation_Score",
        color="Candy_Category",
        title="Top Recommended Candies"
    )

    st.plotly_chart(fig6, use_container_width=True)

    # ==========================
    # DATASET
    # ==========================

    st.markdown("---")

    st.subheader("📋 Candy Distribution Dataset")

    st.dataframe(candy_df)

    # ==========================
    # BUSINESS INSIGHTS
    # ==========================

    st.markdown("---")

    st.subheader("📈 Business Insights")

    highest_sales = candy_df.loc[
        candy_df["Weekly_Sales"].idxmax(),
        "Candy_Name"
    ]

    best_recommendation = candy_df.loc[
        candy_df["Recommendation_Score"].idxmax(),
        "Candy_Name"
    ]

    avg_boxes = candy_df["Recommended_Boxes"].mean()

    st.success(
        f"🍬 Highest Selling Candy: **{highest_sales}**"
    )

    st.success(
        f"⭐ Best Recommended Candy: **{best_recommendation}**"
    )

    st.info(
        f"📦 Average Recommended Boxes: **{avg_boxes:.1f}**"
    )  
elif page == "📊 Analytics":

    st.title("📊 Executive Analytics Dashboard")

    st.markdown("### Overall Business Performance Overview")

    # =====================================
    # KPI CARDS
    # =====================================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Factories",
        factory_df["Factory_ID"].nunique()
    )

    col2.metric(
        "Shipments",
        shipment_df["Shipment_ID"].nunique()
    )

    col3.metric(
        "Stores",
        candy_df["Store_ID"].nunique()
    )

    col4.metric(
        "Candy Types",
        candy_df["Candy_Name"].nunique()
    )

    st.markdown("---")

    # =====================================
    # FACTORY CAPACITY
    # =====================================

    st.subheader("🏭 Factory Capacity")

    fig1 = px.bar(
        factory_df,
        x="Factory_Name",
        y="Capacity",
        color="Region",
        title="Factory Capacity by Factory"
    )

    st.plotly_chart(fig1, use_container_width=True)

    # =====================================
    # SHIPPING COST
    # =====================================

    st.subheader("🚚 Shipping Cost Analysis")

    fig2 = px.scatter(
        shipment_df,
        x="Distance_km",
        y="Shipping_Cost",
        color="Delivery_Status",
        size="Boxes_Shipped",
        hover_data=["Warehouse_ID", "Vehicle_ID"],
        title="Distance vs Shipping Cost"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # =====================================
    # WEEKLY CANDY SALES
    # =====================================

    st.subheader("🍬 Top Selling Candies")

    top_sales = candy_df.nlargest(
        10,
        "Weekly_Sales"
    )

    fig3 = px.bar(
        top_sales,
        x="Candy_Name",
        y="Weekly_Sales",
        color="Candy_Category",
        title="Top 10 Weekly Selling Candies"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # =====================================
    # FACTORY REGION DISTRIBUTION
    # =====================================

    st.subheader("🌎 Factory Capacity by Region")

    fig4 = px.pie(
        factory_df,
        names="Region",
        values="Capacity",
        title="Regional Capacity Distribution"
    )

    st.plotly_chart(fig4, use_container_width=True)

    # =====================================
    # DELIVERY STATUS
    # =====================================

    st.subheader("📦 Delivery Status")

    fig5 = px.pie(
        shipment_df,
        names="Delivery_Status",
        title="Shipment Delivery Status"
    )

    st.plotly_chart(fig5, use_container_width=True)

    # =====================================
    # RECOMMENDATION SCORE
    # =====================================

    st.subheader("⭐ Recommendation Score Distribution")

    fig6 = px.histogram(
        candy_df,
        x="Recommendation_Score",
        nbins=20,
        title="Recommendation Score Distribution"
    )

    st.plotly_chart(fig6, use_container_width=True)

    # =====================================
    # BUSINESS INSIGHTS
    # =====================================

    st.markdown("---")

    st.subheader("📈 Executive Business Insights")

    highest_factory = factory_df.loc[
        factory_df["Capacity"].idxmax(),
        "Factory_Name"
    ]

    highest_candy = candy_df.loc[
        candy_df["Weekly_Sales"].idxmax(),
        "Candy_Name"
    ]

    highest_shipment = shipment_df.loc[
        shipment_df["Shipping_Cost"].idxmax(),
        "Shipment_ID"
    ]

    st.success(
        f"🏭 Highest Capacity Factory: {highest_factory}"
    )

    st.success(
        f"🍬 Highest Selling Candy: {highest_candy}"
    )

    st.success(
        f"🚚 Costliest Shipment: {highest_shipment}"
    )

    st.info(
        f"Average Shipping Cost: ${shipment_df['Shipping_Cost'].mean():.2f}"
    )

    st.info(
        f"Average Recommendation Score: {candy_df['Recommendation_Score'].mean():.2f}"
    )

    # =====================================
    # DATASET SUMMARY
    # =====================================

    st.markdown("---")

    st.subheader("📋 Dataset Summary")

    summary = pd.DataFrame({

        "Dataset": [
            "Factory",
            "Shipment",
            "Candy"
        ],

        "Rows": [
            len(factory_df),
            len(shipment_df),
            len(candy_df)
        ],

        "Columns": [
            len(factory_df.columns),
            len(shipment_df.columns),
            len(candy_df.columns)
        ]

    })

    st.table(summary)  
elif page == "ℹ About":

    st.title("ℹ About")

    st.markdown("""
    ## Nassau Candy AI Logistics System

    This project integrates three AI-driven logistics modules:

    - 🏭 Factory Reallocation
    - 🚚 Shipping Optimization
    - 🍬 Candy Distribution Recommendation

    ### Technologies Used
    - Python
    - Pandas
    - Plotly
    - Streamlit
    - Scikit-learn

    Developed as an academic AI & ML project.
    """)