import streamlit as st
import pandas as pd
import pickle

# Load Model
with open("customer_knn_model.pkl", "rb") as file:
    saved_data = pickle.load(file)

model = saved_data["model"]
scaler = saved_data["scaler"]

st.title("🛍️ Customer Spending Category Prediction")

annual_income = st.number_input(
    "Annual Income (₹ Lakhs)",
    min_value=1.0,
    value=5.0
)

spending_score = st.number_input(
    "Spending Score",
    min_value=1,
    max_value=100,
    value=50
)

if st.button("Predict Category"):

    input_df = pd.DataFrame({
        "Annual_Income": [annual_income],
        "Spending_Score": [spending_score]
    })

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)

    st.success(
        f"Predicted Category: {prediction[0]}"
    )
