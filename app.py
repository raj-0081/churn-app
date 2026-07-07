import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
import os

st.set_page_config(page_title="Customer Churn Prediction", page_icon="🏦")

# Load model
model = tf.keras.models.load_model("churn_model.keras")

# Load scaler
with open("scaler.pkl", "rb") as f:
    sc = pickle.load(f)

st.title("🏦 Customer Churn Prediction")
st.write("Enter customer information to predict whether the customer is likely to leave the bank.")

# Input fields
geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
credit_score = st.number_input("Credit Score", 300, 900, 600)
gender = st.selectbox("Gender", ["Female", "Male"])
age = st.number_input("Age", 18, 100, 35)
tenure = st.number_input("Tenure", 0, 10, 5)
balance = st.number_input("Balance", 0.0, 300000.0, 60000.0)
num_products = st.number_input("Number of Products", 1, 4, 2)
has_credit_card = st.selectbox("Has Credit Card", ["No", "Yes"])
is_active_member = st.selectbox("Is Active Member", ["No", "Yes"])
estimated_salary = st.number_input("Estimated Salary", 0.0, 300000.0, 50000.0)

if st.button("Predict"):

    # One-Hot Encoding for Geography
    france = 1 if geography == "France" else 0
    germany = 1 if geography == "Germany" else 0
    spain = 1 if geography == "Spain" else 0

    # Label Encoding for Gender
    gender = 1 if gender == "Male" else 0

    has_credit_card = 1 if has_credit_card == "Yes" else 0
    is_active_member = 1 if is_active_member == "Yes" else 0

    data = np.array([[
        france,
        germany,
        spain,
        credit_score,
        gender,
        age,
        tenure,
        balance,
        num_products,
        has_credit_card,
        is_active_member,
        estimated_salary
    ]])

    # Scale input
    data = sc.transform(data)

    # Predict
    prediction = model.predict(data)

    probability = prediction[0][0]

    st.write(f"**Churn Probability:** {probability:.2%}")

    if probability > 0.5:
        st.error("⚠️ The customer is likely to leave the bank.")
    else:
        st.success("✅ The customer is likely to stay with the bank.")