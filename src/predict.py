import numpy as np

def load_model(path: str):
    import os
    # If the exact path exists, prefer an appropriate loader based on extension
    if os.path.exists(path):
        ext = os.path.splitext(path)[1].lower()
        # Explicit joblib file
        if ext == ".joblib":
            import joblib
            return joblib.load(path)
        # Explicit Keras/HDF5 file
        if ext in (".keras", ".h5", ".hdf5"):
            try:
                import tensorflow as tf
                return tf.keras.models.load_model(path)
            except Exception as e:
                raise RuntimeError(f"Found model file '{path}' but failed to load with TensorFlow: {e}") from e
        # Unknown extension: try TensorFlow then joblib
        try:
            import tensorflow as tf
            return tf.keras.models.load_model(path)
        except Exception:
            import joblib
            try:
                return joblib.load(path)
            except Exception as e:
                raise RuntimeError(f"Failed to load model from '{path}' with TensorFlow and joblib: {e}") from e
    # If the path doesn't exist, try common alternates (joblib)
    joblib_path = path if path.endswith('.joblib') else path + '.joblib'
    if os.path.exists(joblib_path):
        import joblib
        return joblib.load(joblib_path)
    # No file found
    raise FileNotFoundError(f"No model file found at '{path}' or '{joblib_path}'")

def predict(model, sample: np.ndarray) -> tuple:
    if model is None:
        raise ValueError("Model is None. Ensure model is loaded before calling predict().")
    try:
        prob = model.predict(sample, verbose=0).reshape(-1)
    except Exception:
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(sample.reshape(sample.shape[0], -1))[:, 1]
        else:
            raise
    pred = (prob >= 0.5).astype(np.int32)
    return pred, prob
