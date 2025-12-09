import numpy as np

def load_model(path: str):
    try:
        import tensorflow as tf
        return tf.keras.models.load_model(path)
    except Exception:
        import joblib
        return joblib.load(path if path.endswith(".joblib") else path + ".joblib")

def predict(model, sample: np.ndarray) -> tuple:
    try:
        prob = model.predict(sample, verbose=0).reshape(-1)
    except Exception:
        prob = model.predict_proba(sample.reshape(sample.shape[0], -1))[:, 1]
    pred = (prob >= 0.5).astype(np.int32)
    return pred, prob
