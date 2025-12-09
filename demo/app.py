import os
import numpy as np
import streamlit as st

st.title("CNN-LSTM Dropout Prediction")

model_path = os.path.join("models", "cnn_lstm.keras")
model = None
meta = None
if os.path.exists(model_path):
    try:
        from src.predict import load_model as load_any
        model = load_any(model_path)
        st.success(f"Loaded model: {model_path}")
    except Exception as e:
        st.error(f"Failed to load model: {e}")
elif os.path.exists(os.path.join("models", "cnn_lstm.joblib")):
    try:
        from src.predict import load_model as load_any
        model = load_any(os.path.join("models", "cnn_lstm.joblib"))
        st.success("Loaded model: models/cnn_lstm.joblib")
    except Exception as e:
        st.error(f"Failed to load model: {e}")
else:
    st.warning("Model not found. Run `python src/train.py` to train.")

meta_path = os.path.join("models", "metadata.json")
if os.path.exists(meta_path):
    import json
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    timesteps = int(meta.get("timesteps", 4))
    features = int(meta.get("features_per_step", 3))
else:
    timesteps = 4
    features = 3

if model is not None:
    st.subheader("Predict on random sample")
    if st.button("Predict"):
        sample = np.random.normal(size=(1, timesteps, features)).astype(np.float32)
        from src.predict import predict as predict_any
        pred, prob = predict_any(model, sample)
        st.write({"pred": int(pred[0]), "prob": float(prob[0])})
