
import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np

from datetime import datetime, date, time
from sklearn.metrics import pairwise_distances


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔍",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# =========================================================
# CUSTOM CSS
# =========================================================


st.markdown("""
<style>

/* Main page background */
.stApp {
    background-color: #f7f9fc;
}

/* Metric boxes */
[data-testid="stMetric"] {
    background-color: #ffffff;
    border: 1px solid #dce3ed;
    padding: 20px;
    border-radius: 12px;
}

/* Metric labels */
[data-testid="stMetricLabel"] p {
    color: #475569 !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}

/* Metric numbers */
[data-testid="stMetricValue"] {
    color: #172b4d !important;
    font-size: 30px !important;
    font-weight: 700 !important;
}

/* Metric delta text */
[data-testid="stMetricDelta"] {
    color: #334155 !important;
}

/* Headings */
h1, h2, h3 {
    color: #172b4d !important;
}

/* General text */
.stMarkdown p {
    color: #334155;
}

</style>
""", unsafe_allow_html=True)



# =========================================================
# LOAD PROJECT FILES
# =========================================================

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

    # Load transaction results if available
    results_path = os.path.join(
        BASE_DIR, "fraud_detection_results.csv"
    )

    if os.path.exists(results_path):
        results = pd.read_csv(results_path)
    else:
        results = pd.DataFrame()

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


# =========================================================
# CHECK AND LOAD FILES
# =========================================================

try:

    (
        isolation_model,
        dbscan_model,
        scaler,
        metadata,
        feature_columns,
        core_samples,
        core_labels,
        dbscan_settings,
        results
    ) = load_project()

except Exception as e:

    st.error("Unable to load the project files.")

    st.write("Error details:", str(e))

    st.info(
        "Please check that all required model files "
        "are uploaded to the GitHub repository."
    )

    st.stop()


# =========================================================
# FEATURE INFORMATION
# =========================================================

numerical_features = metadata["numerical_features"]

categorical_features = metadata["categorical_features"]

category_values = metadata["category_values"]

feature_columns = list(feature_columns)

# Check feature consistency
if feature_columns != metadata["feature_columns"]:

    st.error(
        "Feature order mismatch between the saved "
        "feature columns and model metadata."
    )

    st.stop()

if len(feature_columns) != 63:

    st.warning(
        f"Expected 63 features, but found {len(feature_columns)}."
    )


# =========================================================
# DBSCAN SETTINGS
# =========================================================

if isinstance(dbscan_settings, dict):

    DBSCAN_EPS = float(
        dbscan_settings.get("eps", 3.0)
    )

    DBSCAN_MIN_SAMPLES = int(
        dbscan_settings.get("min_samples", 5)
    )

else:

    DBSCAN_EPS = 3.0
    DBSCAN_MIN_SAMPLES = 5


# =========================================================
# SESSION STATE
# =========================================================

if "prediction_history" not in st.session_state:

    st.session_state.prediction_history = []


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def make_feature_row(input_data):
    """
    Convert transaction details into the exact
    63-feature format used during model training.
    """

    new_data = pd.DataFrame(
        0,
        index=[0],
        columns=feature_columns
    )

    # Numerical features
    for column in numerical_features:

        if column not in input_data:

            raise ValueError(
                f"Missing numerical feature: {column}"
            )

        new_data.loc[0, column] = input_data[column]

    # Categorical features
    for column in categorical_features:

        if column not in input_data:

            raise ValueError(
                f"Missing categorical feature: {column}"
            )

        selected_value = input_data[column]

        allowed_values = category_values[column]

        if selected_value not in allowed_values:

            raise ValueError(
                f"Unknown value '{selected_value}' "
                f"for {column}."
            )

        encoded_column = f"{column}_{selected_value}"

        if encoded_column not in new_data.columns:

            raise ValueError(
                f"Encoded feature not found: {encoded_column}"
            )

        new_data.loc[0, encoded_column] = 1

    # Ensure correct order and numeric data types
    new_data = new_data[feature_columns].astype(float)

    return new_data


def predict_dbscan_anomaly(new_data):
    """
    DBSCAN does not have a native predict() method.

    This function compares the new transaction with
    the saved DBSCAN core samples.

    It uses the nearest core sample and the saved
    epsilon value to estimate the DBSCAN result.
    """

    scaled_data = new_data.copy()

    scaled_data[numerical_features] = scaler.transform(
        scaled_data[numerical_features]
    )

    scaled_array = scaled_data.to_numpy()

    if len(core_samples) == 0:

        return -1, None

    distances = pairwise_distances(
        scaled_array,
        np.asarray(core_samples)
    )

    nearest_index = int(np.argmin(distances[0]))

    nearest_distance = float(
        distances[0][nearest_index]
    )

    if nearest_distance <= DBSCAN_EPS:

        predicted_label = int(
            core_labels[nearest_index]
        )

    else:

        predicted_label = -1

    return predicted_label, nearest_distance


def get_combined_result(isolation_result, dbscan_result):

    if isolation_result == "Anomaly" and dbscan_result == "Anomaly":

        return "High Priority"

    elif (
        isolation_result == "Anomaly"
        or dbscan_result == "Anomaly"
    ):

        return "Review"

    else:

        return "Normal"


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🔍 Fraud Detection")

st.sidebar.caption(
    "Machine Learning Based Anomaly Detection"
)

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
    "Educational prototype using Isolation Forest "
    "and DBSCAN algorithms."
)


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.title("Fraud Detection Dashboard")

    st.write(
        "Monitor transaction patterns and identify "
        "unusual activities using machine learning."
    )

    if results.empty:

        st.warning(
            "The transaction results CSV was not found "
            "or contains no data."
        )

        st.stop()

    # Get classification counts safely
    if "Combined_Result" in results.columns:

        result_counts = (
            results["Combined_Result"]
            .value_counts()
        )

        normal_count = int(
            result_counts.get("Normal", 0)
        )

        review_count = int(
            result_counts.get("Review", 0)
        )

        priority_count = int(
            result_counts.get("High Priority", 0)
        )

    else:

        normal_count = 0
        review_count = 0
        priority_count = 0

    total_transactions = len(results)

    anomaly_count = review_count + priority_count

    # Metrics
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

    # Charts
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

                st.warning(
                    "No valid transaction amounts available."
                )

        else:

            st.warning(
                "TransactionAmount column not found."
            )

    st.divider()

    # Recent transactions
    st.subheader("Recent Transactions")

    safe_columns = [
        "TransactionAmount",
        "TransactionType",
        "Location",
        "Combined_Result"
    ]

    available_columns = [
        column
        for column in safe_columns
        if column in results.columns
    ]

    if available_columns:

        st.dataframe(
            results[available_columns].tail(10),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No suitable transaction columns are available."
        )


# =========================================================
# DETECT TRANSACTION
# =========================================================

elif page == "Detect Transaction":

    st.title("Detect a Transaction")

    st.write(
        "Enter transaction information below to check "
        "whether it appears unusual."
    )

    st.info(
        "This is a demonstration tool. An anomaly is not "
        "proof of fraud."
    )

    with st.form("transaction_form"):

        st.subheader("Transaction Details")

        col1, col2 = st.columns(2)

        with col1:

            transaction_amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=1000.0,
                step=100.0
            )

            transaction_type = st.selectbox(
                "Transaction Type",
                category_values["TransactionType"]
            )

            customer_age = st.number_input(
                "Customer Age",
                min_value=1,
                max_value=120,
                value=25
            )

            account_balance = st.number_input(
                "Account Balance",
                min_value=0.0,
                value=10000.0,
                step=500.0
            )

            transaction_duration = st.number_input(
                "Transaction Duration",
                min_value=0.0,
                value=30.0
            )

            login_attempts = st.number_input(
                "Login Attempts",
                min_value=0,
                value=1
            )

        with col2:

            location = st.selectbox(
                "Transaction Location",
                category_values["Location"]
            )

            channel = st.selectbox(
                "Transaction Channel",
                category_values["Channel"]
            )

            occupation = st.selectbox(
                "Customer Occupation",
                category_values["CustomerOccupation"]
            )

            account_transaction_count = st.number_input(
                "Account Transaction Count",
                min_value=1,
                value=5
            )

            merchant_transaction_count = st.number_input(
                "Merchant Transaction Count",
                min_value=1,
                value=5
            )

        st.subheader("Transaction Date and Time")

        transaction_date = st.date_input(
            "Transaction Date",
            value=date(2023, 6, 15)
        )

        transaction_time = st.time_input(
            "Transaction Time",
            value=time(16, 30)
        )

        submitted = st.form_submit_button(
            "Analyze Transaction",
            use_container_width=True
        )

    if submitted:

        try:

            transaction_datetime = datetime.combine(
                transaction_date,
                transaction_time
            )

            input_data = {

                "TransactionAmount": transaction_amount,

                "CustomerAge": customer_age,

                "TransactionDuration": transaction_duration,

                "LoginAttempts": login_attempts,

                "AccountBalance": account_balance,

                "TransactionHour": transaction_datetime.hour,

                "TransactionDay": transaction_datetime.day,

                "TransactionMonth": transaction_datetime.month,

                "TransactionDayOfWeek": transaction_datetime.weekday(),

                "AccountTransactionCount": account_transaction_count,

                "MerchantTransactionCount": merchant_transaction_count,

                "TransactionType": transaction_type,

                "Location": location,

                "Channel": channel,

                "CustomerOccupation": occupation

            }

            new_data = make_feature_row(input_data)

            # -----------------------------------------
            # ISOLATION FOREST PREDICTION
            # -----------------------------------------

            isolation_prediction = isolation_model.predict(
                new_data
            )[0]

            if isolation_prediction == -1:

                isolation_result = "Anomaly"

            else:

                isolation_result = "Normal"

            # -----------------------------------------
            # DBSCAN PREDICTION
            # -----------------------------------------

            dbscan_prediction, nearest_distance = (
                predict_dbscan_anomaly(new_data)
            )

            if dbscan_prediction == -1:

                dbscan_result = "Anomaly"

            else:

                dbscan_result = "Normal"

            # -----------------------------------------
            # COMBINED RESULT
            # -----------------------------------------

            combined_result = get_combined_result(
                isolation_result,
                dbscan_result
            )

            # Display results
            st.divider()

            st.subheader("Analysis Results")

            result_col1, result_col2, result_col3 = (
                st.columns(3)
            )

            result_col1.metric(
                "Isolation Forest",
                isolation_result
            )

            result_col2.metric(
                "DBSCAN",
                dbscan_result
            )

            result_col3.metric(
                "Combined Result",
                combined_result
            )

            if combined_result == "High Priority":

                st.error(
                    "Both models identified this transaction "
                    "as an anomaly. It should receive priority review."
                )

            elif combined_result == "Review":

                st.warning(
                    "One model identified this transaction "
                    "as an anomaly. Further review is recommended."
                )

            else:

                st.success(
                    "Both models classified this transaction "
                    "as normal."
                )

            st.caption(
                "These are model-based anomaly indicators, "
                "not confirmed fraud findings."
            )

            if nearest_distance is not None:

                st.write(
                    f"Distance to nearest DBSCAN core sample: "
                    f"{nearest_distance:.4f}"
                )

            # Save prediction in session history
            history_record = {

                "TransactionAmount": transaction_amount,

                "TransactionType": transaction_type,

                "Location": location,

                "IsolationForest_Result": isolation_result,

                "DBSCAN_Result": dbscan_result,

                "Combined_Result": combined_result,

                "AnalysisTime": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

            }

            st.session_state.prediction_history.append(
                history_record
            )

        except Exception as e:

            st.error(
                "Unable to analyze this transaction."
            )

            st.write("Error details:", str(e))


# =========================================================
# ISOLATION FOREST PAGE
# =========================================================

elif page == "Isolation Forest":

    st.title("Isolation Forest Analysis")

    st.write(
        "Isolation Forest identifies unusual transactions "
        "by isolating observations that differ from "
        "the general data pattern."
    )

    if "IsolationForest_Result" in results.columns:

        counts = (
            results["IsolationForest_Result"]
            .value_counts()
        )

        normal = int(counts.get("Normal", 0))

        anomaly = int(counts.get("Anomaly", 0))

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Transactions",
            f"{len(results):,}"
        )

        col2.metric(
            "Normal",
            f"{normal:,}"
        )

        col3.metric(
            "Anomalies",
            f"{anomaly:,}"
        )

        chart_data = pd.DataFrame({

            "Result": ["Normal", "Anomaly"],

            "Transactions": [normal, anomaly]

        })

        st.subheader("Isolation Forest Classification")

        st.bar_chart(
            chart_data.set_index("Result")
        )

        st.subheader("Transaction Results")

        display_columns = [
            column
            for column in [
                "TransactionAmount",
                "TransactionType",
                "Location",
                "IsolationForest_Result"
            ]
            if column in results.columns
        ]

        st.dataframe(
            results[display_columns],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "IsolationForest_Result column not found "
            "in the results CSV."
        )


# =========================================================
# DBSCAN PAGE
# =========================================================

elif page == "DBSCAN":

    st.title("DBSCAN Analysis")

    st.write(
        "DBSCAN groups nearby observations and identifies "
        "points that do not belong to a dense cluster."
    )

    st.info(
        f"DBSCAN parameters: eps = {DBSCAN_EPS}, "
        f"min_samples = {DBSCAN_MIN_SAMPLES}"
    )

    if "DBSCAN_Result" in results.columns:

        counts = (
            results["DBSCAN_Result"]
            .value_counts()
        )

        normal = int(counts.get("Normal", 0))

        anomaly = int(counts.get("Anomaly", 0))

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Transactions",
            f"{len(results):,}"
        )

        col2.metric(
            "Normal",
            f"{normal:,}"
        )

        col3.metric(
            "Noise / Anomalies",
            f"{anomaly:,}"
        )

        chart_data = pd.DataFrame({

            "Result": ["Normal", "Anomaly"],

            "Transactions": [normal, anomaly]

        })

        st.subheader("DBSCAN Classification")

        st.bar_chart(
            chart_data.set_index("Result")
        )

        st.subheader("Transaction Results")

        display_columns = [
            column
            for column in [
                "TransactionAmount",
                "TransactionType",
                "Location",
                "DBSCAN_Result"
            ]
            if column in results.columns
        ]

        st.dataframe(
            results[display_columns],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "DBSCAN_Result column not found "
            "in the results CSV."
        )


# =========================================================
# COMBINED ANALYSIS PAGE
# =========================================================

elif page == "Combined Analysis":

    st.title("Combined Model Analysis")

    st.write(
        "This section compares the outputs of "
        "Isolation Forest and DBSCAN."
    )

    if "Combined_Result" in results.columns:

        counts = (
            results["Combined_Result"]
            .value_counts()
        )

        normal = int(counts.get("Normal", 0))

        review = int(counts.get("Review", 0))

        priority = int(
            counts.get("High Priority", 0)
        )

        total = len(results)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Normal",
            f"{normal:,}"
        )

        col2.metric(
            "Review",
            f"{review:,}"
        )

        col3.metric(
            "High Priority",
            f"{priority:,}"
        )

        st.subheader("Combined Classification")

        chart_data = pd.DataFrame({

            "Category": [
                "Normal",
                "Review",
                "High Priority"
            ],

            "Transactions": [
                normal,
                review,
                priority
            ]

        })

        st.bar_chart(
            chart_data.set_index("Category")
        )

        if total > 0:

            agreement = None

            if (
                "IsolationForest_Result" in results.columns
                and "DBSCAN_Result" in results.columns
            ):

                agreement = (
                    results["IsolationForest_Result"]
                    == results["DBSCAN_Result"]
                ).mean() * 100

            if agreement is not None:

                st.metric(
                    "Model Agreement",
                    f"{agreement:.2f}%"
                )

        st.caption(
            "High Priority means both models flagged a transaction. "
            "Review means one model flagged it. Neither category "
            "represents confirmed fraud."
        )

    else:

        st.warning(
            "Combined_Result column not found "
            "in the results CSV."
        )


# =========================================================
# TRANSACTION HISTORY PAGE
# =========================================================

elif page == "Transaction History":

    st.title("Transaction History")

    st.write(
        "This page displays transactions analyzed "
        "during your current website session."
    )

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        st.metric(
            "Transactions Analyzed This Session",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Transaction History",
            data=csv_data,
            file_name="transaction_history.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No transactions have been analyzed in this session yet."
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Fraud Detection System | Unsupervised Machine Learning Project"
)

st.caption(
    "Educational prototype only. Model predictions identify "
    "potential anomalies and should not be treated as confirmed fraud."
)
