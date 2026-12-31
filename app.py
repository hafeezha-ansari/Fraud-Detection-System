
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔍",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================
# LOAD PROJECT FILES
# ==========================================

@st.cache_resource
def load_project():

    isolation_model = joblib.load(
        os.path.join(BASE_DIR, "isolation_forest_model.pkl")
    )

    dbscan_model = joblib.load(
        os.path.join(BASE_DIR, "dbscan_model.pkl")
    )

    scaler = joblib.load(
        os.path.join(BASE_DIR, "dbscan_scaler.pkl")
    )

    metadata = joblib.load(
        os.path.join(BASE_DIR, "model_metadata.pkl")
    )

    feature_columns = joblib.load(
        os.path.join(BASE_DIR, "feature_columns.pkl")
    )

    core_samples = joblib.load(
        os.path.join(BASE_DIR, "dbscan_core_samples.pkl")
    )

    core_labels = joblib.load(
        os.path.join(BASE_DIR, "dbscan_core_labels.pkl")
    )

    settings = joblib.load(
        os.path.join(BASE_DIR, "dbscan_settings.pkl")
    )

    results = pd.read_csv(
        os.path.join(BASE_DIR, "fraud_detection_results.csv")
    )

    return (
        isolation_model,
        dbscan_model,
        scaler,
        metadata,
        feature_columns,
        core_samples,
        core_labels,
        settings,
        results
    )


try:
    (
        isolation_model,
        dbscan_model,
        scaler,
        metadata,
        feature_columns,
        core_samples,
        core_labels,
        settings,
        results
    ) = load_project()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


# ==========================================
# SESSION STATE
# ==========================================

if "transaction_history" not in st.session_state:
    st.session_state.transaction_history = []


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🔍 Fraud Detection")
st.sidebar.caption("Machine Learning Project")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Detect Transaction",
        "Isolation Forest",
        "DBSCAN",
        "Combined Analysis",
        "Transaction History"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Educational prototype using "
    "Isolation Forest and DBSCAN."
)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.title("🏦 Fraud & Anomaly Detection")
    st.write(
        "Monitor transaction patterns and identify "
        "unusual banking activities using machine learning."
    )

    st.divider()

    # Calculate statistics

    total_transactions = len(results)

    if "Combined_Result" in results.columns:

        normal_count = (
            results["Combined_Result"] == "Normal"
        ).sum()

        review_count = (
            results["Combined_Result"] == "Review"
        ).sum()

        priority_count = (
            results["Combined_Result"] == "High Priority"
        ).sum()

    else:
        normal_count = 0
        review_count = 0
        priority_count = 0

    # Metric cards

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        f"{total_transactions:,}"
    )

    col2.metric(
        "Normal",
        f"{normal_count:,}"
    )

    col3.metric(
        "Review",
        f"{review_count:,}"
    )

    col4.metric(
        "High Priority",
        f"{priority_count:,}"
    )

    st.divider()


    # ==========================================
    # CHARTS
    # ==========================================

    left, right = st.columns(2)

    with left:
        st.subheader("Transaction Classification")

        classification = pd.DataFrame({
            "Category": [
                "Normal",
                "Review",
                "High Priority"
            ],
            "Transactions": [
                normal_count,
                review_count,
                priority_count
            ]
        })

        st.bar_chart(
            classification.set_index("Category")
        )

    with right:
        st.subheader("Transaction Amount Distribution")

        if "TransactionAmount" in results.columns:

            amount_data = pd.to_numeric(
                results["TransactionAmount"],
                errors="coerce"
            ).dropna()

            if not amount_data.empty:

                counts, bin_edges = np.histogram(
                    amount_data,
                    bins=10
                )

                histogram_data = pd.DataFrame({
                    "Amount Range": [
                        f"{bin_edges[i]:.0f} - {bin_edges[i+1]:.0f}"
                        for i in range(len(counts))
                    ],
                    "Number of Transactions": counts
                })

                st.bar_chart(
                    histogram_data.set_index("Amount Range")
                )

            else:
                st.warning("No valid transaction amounts available.")

        else:
            st.warning("TransactionAmount column not found.")



        else:
            st.warning(
                "TransactionAmount column not found."
            )

    st.divider()

    # Recent transactions

    st.subheader("Recent Transactions")

    display_columns = [
        col for col in [
            "TransactionAmount",
            "TransactionType",
            "Location",
            "Combined_Result"
        ]
        if col in results.columns
    ]

    if display_columns:

        st.dataframe(
            results[display_columns].head(10),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "An anomaly is a potentially unusual transaction, "
        "not confirmed fraud. Further review is required."
    )


# ==========================================
# OTHER PAGE PLACEHOLDERS
# ==========================================

elif page == "Detect Transaction":

    st.title("🔎 Detect Transaction")
    st.info("Transaction prediction form will be added next.")

elif page == "Isolation Forest":

    st.title("🌲 Isolation Forest Analysis")
    st.info("Isolation Forest analysis will be added next.")

elif page == "DBSCAN":

    st.title("🔵 DBSCAN Analysis")
    st.info("DBSCAN analysis will be added next.")

elif page == "Combined Analysis":

    st.title("📊 Combined Model Analysis")
    st.info("Combined model analysis will be added next.")

elif page == "Transaction History":

    st.title("📜 Transaction History")
    st.info("Transaction history will be added next.")
