import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os
# Train model if not exists
def train_model():
    # Sample dataset (replace with real crop dataset if available)
    data = {
        "N": np.random.randint(0, 100, 200),
        "P": np.random.randint(0, 100, 200),
        "K": np.random.randint(0, 100, 200),
        "temperature": np.random.uniform(15, 35, 200),
        "humidity": np.random.uniform(30, 90, 200),
        "ph": np.random.uniform(4, 9, 200),
        "rainfall": np.random.uniform(20, 200, 200),
        "label": np.random.choice(
            ["Rice", "Wheat", "Maize", "Cotton", "Sugarcane", "Soybean"], 200
        ),
    }
    df = pd.DataFrame(data)

    X = df.drop("label", axis=1)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    joblib.dump(model, "crop_model.pkl")
    return model, acc


# Load model or train
if os.path.exists("crop_model.pkl"):
    model = joblib.load("crop_model.pkl")
    acc = None
else:
    model, acc = train_model()
# Streamlit UI
st.title("🌾 Farmer Advisory System")
st.write("Get crop and fertilizer recommendations based on soil and weather inputs.")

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

# CSV upload
st.write("## 📂 Bulk Prediction from CSV")
uploaded_file = st.file_uploader("Upload CSV file with soil/weather data", type="csv")
if uploaded_file is not None:
    input_df = pd.read_csv(uploaded_file)
    preds = model.predict(input_df)
    input_df["Predicted Crop"] = preds
    st.dataframe(input_df)
    csv = input_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Predictions", csv, "crop_predictions.csv", "text/csv")

if acc:
    st.caption(f"Model trained with accuracy: {acc*100:.2f}%")
