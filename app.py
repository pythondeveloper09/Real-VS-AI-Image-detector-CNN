import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from PIL import Image
import streamlit as st

MODEL_PATH = "models/cifake_cnn.keras"
IMG_SIZE = (32,32)

st.set_page_config(page_title="Real vs AI Image Detector", page_icon="🖼️", layout="centered")
st.title("Real vs AI-Generated Image Detector (CNN)")
st.write("Upload an image to check whether it is **REAL** or **FAKE** (AI-generated).")

@st.cache_resource
def load_cnn_model(path: str):
    return tf.keras.models.load_model(path)

try:
    model = load_cnn_model(MODEL_PATH)
except Exception as e:
    st.error(f"Model not found at `{MODEL_PATH}`. Train and save the model in the notebook first.")
    st.caption(str(e))
    st.stop()

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    resized = image.resize(IMG_SIZE)
    img_array = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)

    # Note: image_dataset_from_directory had class_names ['FAKE', 'REAL'] with label_mode='binary',
    # so sigmoid output corresponds to probability of class 1 ('REAL').
    real_prob = float(model.predict(img_array, verbose=0)[0][0])
    fake_prob = float(1.0 - real_prob)

    label = "REAL" if real_prob >= 0.5 else "FAKE"
    confidence = real_prob if label == "REAL" else fake_prob

    st.subheader(f"Prediction: {label} ({confidence * 100:.2f}%)")
    st.progress(real_prob, text=f"REAL probability: {real_prob * 100:.2f}%")
    st.progress(fake_prob, text=f"FAKE probability: {fake_prob * 100:.2f}%")