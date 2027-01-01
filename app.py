
import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np

from datetime import datetime, date, time
from sklearn.metrics import pairwise_distances


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔍",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# =========================================================
# 2. CSS - ONLY DARKEN METRIC NUMBERS AND LABELS
# =========================================================

st.markdown("""
<style>

/* Make metric numbers clearly visible */
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #FFFFFF !important;
    font-weight: 800 !important;
    opacity: 1 !important;
}

/* Make metric labels clearly visible */
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #E0E0E0 !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}

/* Make metric descriptions visible */
[data-testid="stMetricDelta"] {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD PROJECT FILES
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

    results_path = os.path.join(
        BASE_DIR,
        "fraud_detection_results.csv"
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
        "are uploaded to your GitHub repository."
    )

    st.stop()


# =========================================================
# 4. FEATURE INFORMATION
# =========================================================

numerical_features = metadata["numerical_features"]

categorical_features = metadata["categorical_features"]

category_values = metadata["category_values"]

feature_columns = list(feature_columns)

if feature_columns != metadata["feature_columns"]:

    st.error("Feature order mismatch detected.")

    st.stop()

if len(feature_columns) != 63:

    st.warning(
        f"Expected 63 features but found {len(feature_columns)}."
    )


# =========================================================
# 5. DBSCAN PARAMETERS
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
# 6. SESSION STATE
# =========================================================

if "prediction_history" not in st.session_state:

    st.session_state.prediction_history = []


# =========================================================
# 7. HELPER FUNCTIONS
# =========================================================

def make_feature_row(input_data):

    new_data = pd.DataFrame(
        0,
        index=[0],
        columns=feature_columns
    )

    # Numerical features
    for column in numerical_features:

        if column not in input_data:

            raise ValueError(
                f"Missing feature: {column}"
            )

        new_data.loc[0, column] = input_data[column]

    # Categorical features
    for column in categorical_features:

        selected_value = input_data[column]

        allowed_values = category_values[column]

        if selected_value not in allowed_values:

            raise ValueError(
                f"Unknown value {selected_value} for {column}"
            )

        encoded_column = f"{column}_{selected_value}"

        if encoded_column not in new_data.columns:

            raise ValueError(
                f"Missing encoded column: {encoded_column}"
            )

        new_data.loc[0, encoded_column] = 1

    return new_data[feature_columns].astype(float)


def predict_dbscan_anomaly(new_data):

    scaled_data = new_data.copy()

    scaled_data[numerical_features] = scaler.transform(
        scaled_data[numerical_features]
    )

    if len(core_samples) == 0:

        return -1, None

    distances = pairwise_distances(
        scaled_data.to_numpy(),
        np.asarray(core_samples)
    )

    nearest_index = int(
        np.argmin(distances[0])
    )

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

    if (
        isolation_result == "Anomaly"
        and dbscan_result == "Anomaly"
    ):

        return "High Priority"

    elif (
        isolation_result == "Anomaly"
        or dbscan_result == "Anomaly"
    ):

        return "Review"

    else:

        return "Normal"


def get_result_count(column, value):

    if column not in results.columns:
        return 0

    return int(
        (results[column] == value).sum()
    )


# =========================================================
# 8. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🔍 Fraud Detection System")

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
        "Model Information & Evaluation",
        "Transaction History"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Educational prototype using Isolation Forest "
    "and DBSCAN algorithms."
)


# =========================================================
# 9. DASHBOARD
# =========================================================

if page == "Dashboard":

    st.title("Fraud Detection Dashboard")

    st.write(
        "Monitor transaction patterns and identify "
        "unusual activities using machine learning."
    )

    if results.empty:

        st.warning("Transaction results are unavailable.")

        st.stop()

    normal_count = get_result_count(
        "Combined_Result", "Normal"
    )

    review_count = get_result_count(
        "Combined_Result", "Review"
    )

    priority_count = get_result_count(
        "Combined_Result", "High Priority"
    )

    total_transactions = len(results)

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

    st.subheader("Recent Transactions")

    safe_columns = [
        "TransactionAmount",
        "TransactionType",
        "Location",
        "Combined_Result"
    ]

    available_columns = [
        col for col in safe_columns
        if col in results.columns
    ]

    if available_columns:

        st.dataframe(
            results[available_columns].tail(10),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("Transaction details are unavailable.")


# =========================================================
# 10. DETECT TRANSACTION
# =========================================================

elif page == "Detect Transaction":

    st.title("Detect a Transaction")

    st.write(
        "Enter transaction details to analyse whether "
        "the transaction contains unusual patterns."
    )

    st.info(
        "An anomaly is not automatically confirmed fraud."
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

            # Isolation Forest
            isolation_prediction = isolation_model.predict(
                new_data
            )[0]

            isolation_result = (
                "Anomaly"
                if isolation_prediction == -1
                else "Normal"
            )

            # DBSCAN
            dbscan_prediction, nearest_distance = (
                predict_dbscan_anomaly(new_data)
            )

            dbscan_result = (
                "Anomaly"
                if dbscan_prediction == -1
                else "Normal"
            )

            # Combined result
            combined_result = get_combined_result(
                isolation_result,
                dbscan_result
            )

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
                    "as an anomaly. Priority review is recommended."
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

            if nearest_distance is not None:

                st.write(
                    "Distance to nearest DBSCAN core sample:",
                    f"{nearest_distance:.4f}"
                )

            st.caption(
                "Model predictions are anomaly indicators, "
                "not confirmed fraud findings."
            )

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

            st.error("Unable to analyse the transaction.")

            st.write("Error details:", str(e))


# =========================================================
# 11. ISOLATION FOREST
# =========================================================

elif page == "Isolation Forest":

    st.title("Isolation Forest Analysis")

    st.write(
        "Isolation Forest identifies unusual transactions "
        "by isolating observations that differ from "
        "the general data pattern."
    )

    if "IsolationForest_Result" not in results.columns:

        st.warning("Isolation Forest results are unavailable.")

    else:

        normal = get_result_count(
            "IsolationForest_Result", "Normal"
        )

        anomaly = get_result_count(
            "IsolationForest_Result", "Anomaly"
        )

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

        st.subheader("Isolation Forest Classification")

        chart_data = pd.DataFrame({

            "Result": ["Normal", "Anomaly"],

            "Transactions": [normal, anomaly]

        })

        st.bar_chart(
            chart_data.set_index("Result")
        )

        st.subheader("Transaction Results")

        display_columns = [
            col for col in [
                "TransactionAmount",
                "TransactionType",
                "Location",
                "IsolationForest_Result"
            ]
            if col in results.columns
        ]

        st.dataframe(
            results[display_columns],
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# 12. DBSCAN
# =========================================================

elif page == "DBSCAN":

    st.title("DBSCAN Analysis")

    st.write(
        "DBSCAN identifies dense groups of transactions "
        "and observations that do not belong to those groups."
    )

    st.info(
        f"Parameters: eps = {DBSCAN_EPS}, "
        f"min_samples = {DBSCAN_MIN_SAMPLES}"
    )

    if "DBSCAN_Result" not in results.columns:

        st.warning("DBSCAN results are unavailable.")

    else:

        normal = get_result_count(
            "DBSCAN_Result", "Normal"
        )

        anomaly = get_result_count(
            "DBSCAN_Result", "Anomaly"
        )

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

        st.subheader("DBSCAN Classification")

        chart_data = pd.DataFrame({

            "Result": ["Normal", "Anomaly"],

            "Transactions": [normal, anomaly]

        })

        st.bar_chart(
            chart_data.set_index("Result")
        )

        st.subheader("Transaction Results")

        display_columns = [
            col for col in [
                "TransactionAmount",
                "TransactionType",
                "Location",
                "DBSCAN_Result"
            ]
            if col in results.columns
        ]

        st.dataframe(
            results[display_columns],
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# 13. COMBINED ANALYSIS
# =========================================================

elif page == "Combined Analysis":

    st.title("Combined Model Analysis")

    st.write(
        "Compare the results of Isolation Forest and DBSCAN."
    )

    if "Combined_Result" not in results.columns:

        st.warning("Combined results are unavailable.")

    else:

        normal = get_result_count(
            "Combined_Result", "Normal"
        )

        review = get_result_count(
            "Combined_Result", "Review"
        )

        priority = get_result_count(
            "Combined_Result", "High Priority"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Normal", f"{normal:,}")

        col2.metric("Review", f"{review:,}")

        col3.metric("High Priority", f"{priority:,}")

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

        st.divider()

        if (
            "IsolationForest_Result" in results.columns
            and "DBSCAN_Result" in results.columns
            and len(results) > 0
        ):

            agreement = (
                results["IsolationForest_Result"]
                == results["DBSCAN_Result"]
            ).mean() * 100

            st.metric(
                "Model Agreement",
                f"{agreement:.2f}%"
            )

        st.caption(
            "Model agreement is not the same as actual accuracy."
        )


# =========================================================
# 14. MODEL INFORMATION & EVALUATION
# =========================================================

elif page == "Model Information & Evaluation":

    st.title("Model Information & Evaluation")

    st.write(
        "Explore the algorithms, model parameters, "
        "prediction logic and evaluation results."
    )

    st.divider()

    # PROJECT OVERVIEW

    st.header("1. Project Overview")

    st.write(
        """
        This project uses Unsupervised Machine Learning
        to identify unusual patterns in financial transactions.

        Two algorithms are used:

        - Isolation Forest
        - DBSCAN

        Both algorithms independently analyse transactions.
        Their predictions are then combined into review
        priority categories.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Dataset Transactions",
        f"{len(results):,}"
    )

    col2.metric(
        "Algorithms",
        "2"
    )

    col3.metric(
        "Input Features",
        f"{len(feature_columns)}"
    )

    st.divider()

    # ISOLATION FOREST INFORMATION

    st.header("2. Isolation Forest")

    st.write(
        """
        Isolation Forest is an unsupervised anomaly detection
        algorithm.

        It identifies unusual observations by isolating
        data points that differ from the general data pattern.
        """
    )

    isolation_parameters = pd.DataFrame({

        "Parameter": [
            "Algorithm",
            "Number of Estimators",
            "Contamination",
            "Random State",
            "Prediction -1",
            "Prediction 1"
        ],

        "Value": [
            "Isolation Forest",
            "100",
            "0.05 (5%)",
            "42",
            "Anomaly",
            "Normal"
        ]

    })

    st.subheader("Model Parameters")

    st.dataframe(
        isolation_parameters,
        use_container_width=True,
        hide_index=True
    )

    if "IsolationForest_Result" in results.columns:

        normal = get_result_count(
            "IsolationForest_Result", "Normal"
        )

        anomaly = get_result_count(
            "IsolationForest_Result", "Anomaly"
        )

        st.subheader("Isolation Forest Results")

        col1, col2 = st.columns(2)

        col1.metric("Normal Transactions", f"{normal:,}")

        col2.metric("Anomalies Detected", f"{anomaly:,}")

        st.bar_chart(
            pd.DataFrame(
                {"Transactions": [normal, anomaly]},
                index=["Normal", "Anomaly"]
            )
        )

    st.divider()

    # DBSCAN INFORMATION

    st.header("3. DBSCAN")

    st.write(
        """
        DBSCAN stands for Density-Based Spatial Clustering
        of Applications with Noise.

        It groups nearby observations into clusters.
        Transactions that do not belong to sufficiently
        dense clusters are classified as noise.
        """
    )

    dbscan_parameters = pd.DataFrame({

        "Parameter": [
            "Algorithm",
            "Epsilon (eps)",
            "Minimum Samples",
            "Distance Metric",
            "Prediction -1"
        ],

        "Value": [
            "DBSCAN",
            str(DBSCAN_EPS),
            str(DBSCAN_MIN_SAMPLES),
            "Euclidean",
            "Noise / Anomaly"
        ]

    })

    st.subheader("Model Parameters")

    st.dataframe(
        dbscan_parameters,
        use_container_width=True,
        hide_index=True
    )

    if "DBSCAN_Result" in results.columns:

        normal = get_result_count(
            "DBSCAN_Result", "Normal"
        )

        anomaly = get_result_count(
            "DBSCAN_Result", "Anomaly"
        )

        st.subheader("DBSCAN Results")

        col1, col2 = st.columns(2)

        col1.metric("Normal Transactions", f"{normal:,}")

        col2.metric("Noise / Anomalies", f"{anomaly:,}")

        st.bar_chart(
            pd.DataFrame(
                {"Transactions": [normal, anomaly]},
                index=["Normal", "Anomaly"]
            )
        )

    st.divider()

    # COMBINED PREDICTION LOGIC

    st.header("4. Combined Model Prediction")

    st.write(
        """
        Both algorithms analyse the same transaction.
        Their outputs are combined into three categories.
        """
    )

    prediction_logic = pd.DataFrame({

        "Isolation Forest": [
            "Anomaly",
            "Anomaly",
            "Normal"
        ],

        "DBSCAN": [
            "Anomaly",
            "Normal",
            "Normal"
        ],

        "Combined Prediction": [
            "High Priority",
            "Review",
            "Normal"
        ]

    })

    st.dataframe(
        prediction_logic,
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        """
        **High Priority:** Both models identify an anomaly.

        **Review:** Only one model identifies an anomaly.

        **Normal:** Both models classify the transaction as normal.
        """
    )

    st.divider()

    # OVERALL RESULTS

    st.header("5. Overall Model Results")

    if "Combined_Result" in results.columns:

        normal = get_result_count(
            "Combined_Result", "Normal"
        )

        review = get_result_count(
            "Combined_Result", "Review"
        )

        priority = get_result_count(
            "Combined_Result", "High Priority"
        )

        total = len(results)

        col1, col2, col3 = st.columns(3)

        col1.metric("Normal", f"{normal:,}")

        col2.metric("Review", f"{review:,}")

        col3.metric("High Priority", f"{priority:,}")

        combined_table = pd.DataFrame({

            "Prediction Category": [
                "Normal",
                "Review",
                "High Priority"
            ],

            "Transactions": [
                normal,
                review,
                priority
            ],

            "Percentage": [
                f"{normal / total * 100:.2f}%" if total else "0%",
                f"{review / total * 100:.2f}%" if total else "0%",
                f"{priority / total * 100:.2f}%" if total else "0%"
            ]

        })

        st.dataframe(
            combined_table,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    # MODEL AGREEMENT

    st.header("6. Model Agreement")

    st.write(
        """
        Model agreement measures how often both algorithms
        return the same normal/anomaly classification.

        Agreement does not mean that the predictions are
        correct compared with actual fraud outcomes.
        """
    )

    if (
        "IsolationForest_Result" in results.columns
        and "DBSCAN_Result" in results.columns
        and len(results) > 0
    ):

        agreement_count = (
            results["IsolationForest_Result"]
            == results["DBSCAN_Result"]
        ).sum()

        agreement_percentage = (
            agreement_count / len(results)
        ) * 100

        col1, col2 = st.columns(2)

        col1.metric(
            "Model Agreement",
            f"{agreement_percentage:.2f}%"
        )

        col2.metric(
            "Matching Predictions",
            f"{agreement_count:,}"
        )

        st.subheader("Model Comparison Matrix")

        comparison_table = pd.crosstab(
            results["IsolationForest_Result"],
            results["DBSCAN_Result"],
            rownames=["Isolation Forest"],
            colnames=["DBSCAN"]
        )

        st.dataframe(
            comparison_table,
            use_container_width=True
        )

    st.divider()

    # EVALUATION METRICS

    st.header("7. Accuracy and Evaluation Metrics")

    st.warning(
        """
        Actual accuracy cannot currently be calculated because
        the dataset does not contain verified fraud labels
        for comparison.
        """
    )

    evaluation_table = pd.DataFrame({

        "Evaluation Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC"
        ],

        "Current Status": [
            "Not available",
            "Not available",
            "Not available",
            "Not available",
            "Not available"
        ],

        "Reason": [
            "No verified actual labels",
            "No verified actual labels",
            "No verified actual labels",
            "No verified actual labels",
            "No verified actual labels"
        ]

    })

    st.dataframe(
        evaluation_table,
        use_container_width=True,
        hide_index=True
    )

    st.write(
        """
        These metrics require genuine labels showing which
        transactions are fraudulent and which are legitimate.

        Predicted results must be compared with those actual
        labels to calculate the metrics.
        """
    )

    st.divider()

    # RANDOM FOREST

    st.header("8. Recommended Additional Model")

    st.subheader("Random Forest Classifier")

    st.write(
        """
        Random Forest Classifier is a supervised machine
        learning algorithm.

        It learns from previously labelled examples and can
        classify new transactions as fraudulent or legitimate.

        Unlike the two current algorithms, it requires a
        labelled dataset for training.
        """
    )

    st.subheader("Why Random Forest?")

    st.markdown(
        """
        - Suitable for supervised classification.
        - Can learn from labelled transaction examples.
        - Can identify patterns associated with fraud.
        - Can be evaluated using standard classification metrics.
        - Can be compared with other supervised models.
        """
    )

    metric_explanation = pd.DataFrame({

        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC"
        ],

        "Meaning": [
            "Overall proportion of correct predictions.",
            "How many predicted fraud cases were actually fraud.",
            "How many actual fraud cases were detected.",
            "Balance between precision and recall.",
            "How well the model separates the two classes."
        ]

    })

    st.subheader("Random Forest Evaluation Metrics")

    st.dataframe(
        metric_explanation,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        """
        Random Forest is a recommendation for a future
        supervised experiment. It is not trained or connected
        to this website.

        Its accuracy must be calculated using a labelled
        test dataset. No accuracy percentage is claimed here.
        """
    )

    st.divider()

    # CONCLUSION

    st.header("9. Project Conclusion")

    st.write(
        """
        This project combines Isolation Forest and DBSCAN
        to identify potentially unusual financial transactions.

        Isolation Forest identifies observations that are
        easier to isolate, while DBSCAN identifies observations
        that do not belong to dense clusters.

        Combining both outputs provides three review categories:
        Normal, Review and High Priority.

        These results help identify transactions for further
        investigation. They do not independently confirm fraud.
        """
    )

    st.success(
        "Model Information and Evaluation completed."
    )


# =========================================================
# 15. TRANSACTION HISTORY
# =========================================================

elif page == "Transaction History":

    st.title("Transaction History")

    st.write(
        "View transactions analysed during your current session."
    )

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        st.metric(
            "Transactions Analysed",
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
            "No transactions have been analysed in this session yet."
        )


# =========================================================
# 16. FOOTER
# =========================================================

st.divider()

st.caption(
    "Fraud Detection System | Unsupervised Machine Learning Project"
)

st.caption(
    "Educational prototype. Model predictions identify "
    "potential anomalies and do not confirm fraud."
)
