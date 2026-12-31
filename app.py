
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔍",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_models():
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

    return isolation_model, dbscan_model, scaler, metadata

st.title("🔍 Fraud & Anomaly Detection System")

st.markdown("""
### Welcome to our Machine Learning Project

This educational prototype uses two unsupervised
machine learning algorithms:

- Isolation Forest
- DBSCAN

It identifies unusual patterns in bank transactions
for further review.
""")

try:
    isolation_model, dbscan_model, scaler, metadata = load_models()
    st.success("Both machine learning models loaded successfully!")

    st.metric("Total Model Features", len(metadata["feature_columns"]))

except Exception as e:
    st.error(f"Model loading error: {e}")

st.info(
    "Note: An anomaly is not automatically confirmed fraud. "
    "Human review is required."
)
