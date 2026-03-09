import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Fraud Detection System", page_icon="💳")

st.title("💳 Credit Card Fraud Detection System")

st.write("Upload a transaction dataset to detect fraudulent transactions.")

model = joblib.load("fraud_detection_model.pkl")
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset")

    st.write(data.head())

    
    if "Class" in data.columns:
        X = data.drop("Class", axis=1)
    else:
        X = data

    predictions = model.predict(X)

    data["Prediction"] = predictions

    st.subheader("Prediction Results")

    st.write(data.head())

    fraud_count = data["Prediction"].sum()

    st.subheader("Fraud Detection Summary")

    st.write(f"Total Transactions: {len(data)}")
    st.write(f"Fraudulent Transactions Detected: {fraud_count}")

    st.success("Prediction completed successfully!")