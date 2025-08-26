import streamlit as st
import joblib, librosa, numpy as np
from features import extract_features

# Load models
model = joblib.load("saved_models/voice_emotion_svm.joblib")
label_encoder = joblib.load("saved_models/label_encoder.joblib")

st.title("🎙️ Real-Time Voice Emotion Detection")

uploaded_file = st.file_uploader("Upload your voice (.wav)", type=["wav"])

if uploaded_file is not None:
    with open("temp.wav", "wb") as f:
        f.write(uploaded_file.read())

    features = extract_features("temp.wav")
    if features is not None:
        features = features.reshape(1, -1)
        prediction = model.predict(features)[0]
        emotion = label_encoder.inverse_transform([prediction])[0]
        st.success(f"Predicted Emotion: **{emotion}** 🎉")
