import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.title(" Leaf Disease Detection")
st.write("Upload a leaf image to detect its disease using the trained AI model.")

# Load model
model_path = "model/leaf_model.h5"# check path if different
try:
    model = tf.keras.models.load_model(model_path)
    st.success(" Model Loaded Successfully!")
except Exception as e:
    st.error(f" Model not found or failed to load: {e}")
    st.stop()

# Define labels (replace with your dataset classes)
labels = ["Healthy", "Bacterial Spot", "Rust", "Mildew", "Blight"]

# Upload image
uploaded_file = st.file_uploader(" Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Leaf", use_container_width=True)

    # Preprocess
    img = img.resize((128, 128))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction)

    st.success(f"Prediction: **{labels[predicted_class]}**")
    st.info(f"Confidence: **{confidence*100:.2f}%**")
