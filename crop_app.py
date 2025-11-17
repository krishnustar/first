import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Load model
if os.path.exists("crop_model.pkl"):
    model = joblib.load("crop_model.pkl")
else:
    st.error("❌ Model not found! Run train_model.py first.")
    st.stop()

st.title("🌾 Farmer Advisory System")
st.write("Get crop and fertilizer recommendations based on soil and weather inputs.")

# Form inputs
with st.form("input_form"):
    N = st.number_input("Nitrogen (N)", 0, 200, 50)
    P = st.number_input("Phosphorus (P)", 0, 200, 50)
    K = st.number_input("Potassium (K)", 0, 200, 50)
    temperature = st.number_input("Temperature (°C)", 0.0, 50.0, 25.0)
    humidity = st.number_input("Humidity (%)", 0.0, 100.0, 60.0)
    ph = st.number_input("pH", 0.0, 14.0, 6.5)
    rainfall = st.number_input("Rainfall (mm)", 0.0, 300.0, 100.0)
    submitted = st.form_submit_button("Predict Crop")

if submitted:
    features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    prediction = model.predict(features)[0]
    proba = model.predict_proba(features)[0]

    st.success(f"✅ Recommended Crop: **{prediction}**")
    st.write("### Prediction Probabilities")
    result_df = pd.DataFrame(
        {"Crop": model.classes_, "Probability (%)": (proba * 100).round(2)}
    ).sort_values("Probability (%)", ascending=False)
    st.dataframe(result_df)

    # Fertilizer advice
    st.write("### Fertilizer Advisory")
    if N < 40:
        st.info("Add Nitrogen-based fertilizer (e.g., Urea).")
    if P < 40:
        st.info("Add Phosphorus fertilizer (e.g., DAP).")
    if K < 40:
        st.info("Add Potassium fertilizer (e.g., MOP).")
    if N >= 40 and P >= 40 and K >= 40:
        st.success("Soil nutrients are sufficient.")
        
# Bulk Prediction from CSV
st.write("## 📂 Bulk Prediction from CSV")
uploaded_file = st.file_uploader("Upload CSV file with soil/weather data", type="csv")
if uploaded_file is not None:
    input_df = pd.read_csv(uploaded_file)
    preds = model.predict(input_df)
    input_df["Predicted Crop"] = preds
    st.dataframe(input_df)
    csv = input_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Predictions", csv, "crop_predictions.csv", "text/csv")
