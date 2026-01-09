import os
import numpy as np
import streamlit as st
import pandas as pd
import json
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc
import pickle
try:
    import joblib
except Exception:
    joblib = None

st.set_page_config(page_title="CNN-LSTM Dropout Prediction", layout="wide")
st.title("CNN-LSTM Dropout Prediction")

model_path = os.path.join("models", "cnn_lstm.keras")
model = None
meta = None
if os.path.exists(model_path):
    try:
        from src.predict import load_model as load_any
        model = load_any(model_path)
        st.success(f"Loaded model: {model_path} (type: {type(model)})")
    except Exception as e:
        st.error(f"Failed to load model: {e}")
elif os.path.exists(os.path.join("models", "cnn_lstm.joblib")):
    try:
        from src.predict import load_model as load_any
        model = load_any(os.path.join("models", "cnn_lstm.joblib"))
        st.success(f"Loaded model: models/cnn_lstm.joblib (type: {type(model)})")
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

def safe_load_array(path: str):
    try:
        return np.load(path, allow_pickle=False)
    except Exception:
        try:
            return np.load(path, allow_pickle=True)
        except Exception:
            if joblib is not None:
                try:
                    return joblib.load(path)
                except Exception:
                    pass
            try:
                with open(path, "rb") as f:
                    return pickle.load(f)
            except Exception:
                return None

def load_processed():
    xt_path = os.path.join("data", "processed", "X_test_processed.npy")
    yt_path = os.path.join("data", "processed", "y_test_processed.npy")
    if os.path.exists(xt_path) and os.path.exists(yt_path):
        Xt = safe_load_array(xt_path)
        yt = safe_load_array(yt_path)
        if Xt is None or yt is None:
            return None, None
        if Xt.dtype == object:
            try:
                Xt = np.stack(Xt).astype(np.float32)
            except Exception:
                Xt = np.array([np.array(x, dtype=np.float32) for x in Xt], dtype=np.float32)
        else:
            Xt = Xt.astype(np.float32)
        if yt.dtype == object:
            try:
                yt = np.array(yt, dtype=np.int32)
            except Exception:
                yt = np.array([int(x) for x in yt], dtype=np.int32)
        else:
            yt = yt.astype(np.int32)
        return Xt, yt
    return None, None

def load_history():
    hist_path = os.path.join("results", "training_history.csv")
    if os.path.exists(hist_path):
        return pd.read_csv(hist_path)
    return None

def load_comparison():
    comp_path = os.path.join("results", "model_comparison.json")
    if os.path.exists(comp_path):
        with open(comp_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def load_metrics():
    candidates = [
        os.path.join("results", "final_metrics.json"),
        os.path.join("results", "metrics.json"),
    ]
    for p in candidates:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    return None

Xt, yt = load_processed()
hist_df = load_history()
comp = load_comparison()
metrics = load_metrics()

show_composite = Xt is not None and yt is not None and hist_df is not None
if show_composite:
    st.subheader("Model Results")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import roc_curve, auc, confusion_matrix
    from src.predict import predict as predict_any
    if model is None:
        st.error("Model not loaded; cannot compute predictions for Model Results. Run `python src/train.py` or place a model in the `models/` directory.")
        # Use placeholders so the rest of the UI can render without crashing
        prob = np.zeros(len(yt))
        pred = np.zeros(len(yt), dtype=np.int32)
    else:
        pred, prob = predict_any(model, Xt)
        prob = prob.reshape(-1)
        pred = pred.reshape(-1)
    cm = confusion_matrix(yt, pred)
    fpr, tpr, _ = roc_curve(yt, prob)
    roc_auc = auc(fpr, tpr)
    fig = plt.figure(figsize=(12, 9))
    ax1 = fig.add_subplot(2, 2, 1)
    if "loss" in hist_df.columns:
        ax1.plot(hist_df["loss"], label="Training Loss")
    if "val_loss" in hist_df.columns:
        ax1.plot(hist_df["val_loss"], label="Validation Loss")
    ax1.set_title("Model Loss Over Epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax2 = fig.add_subplot(2, 2, 2)
    if "accuracy" in hist_df.columns:
        ax2.plot(hist_df["accuracy"], label="Training Accuracy")
    if "val_accuracy" in hist_df.columns:
        ax2.plot(hist_df["val_accuracy"], label="Validation Accuracy")
    ax2.set_title("Model Accuracy Over Epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax3 = fig.add_subplot(2, 2, 3)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax3,
                xticklabels=["Non-Dropout", "Dropout"], yticklabels=["Non-Dropout", "Dropout"])
    ax3.set_title("Confusion Matrix")
    ax3.set_xlabel("Predicted Label")
    ax3.set_ylabel("True Label")
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.3f})")
    ax4.plot([0, 1], [0, 1], "r--", label="Random Classifier")
    ax4.set_title("ROC Curve Analysis")
    ax4.set_xlabel("False Positive Rate")
    ax4.set_ylabel("True Positive Rate")
    ax4.legend()
    fig.suptitle("CNN-LSTM Model Results - Student Dropout Prediction")
    st.pyplot(fig)

if not show_composite:
    st.subheader("Evaluation")
    col1, col2 = st.columns(2)
    if Xt is not None and yt is not None:
        from src.predict import predict as predict_any
        if model is None:
            st.error("Model not loaded; cannot compute evaluation predictions. Run training or place a model in `models/`.")
            prob = np.zeros(len(yt))
            pred = np.zeros(len(yt), dtype=np.int32)
        else:
            pred, prob = predict_any(model, Xt)
            prob = prob.reshape(-1)
            pred = pred.reshape(-1)
        with col1:
            st.markdown("Confusion Matrix")
            cm = confusion_matrix(yt, pred)
            import seaborn as sns
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(4, 3))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                        xticklabels=["Non-Dropout", "Dropout"], yticklabels=["Non-Dropout", "Dropout"]) 
            st.pyplot(fig)
        with col2:
            st.markdown("ROC Curve")
            fpr, tpr, _ = roc_curve(yt, prob)
            roc_auc = auc(fpr, tpr)
            import matplotlib.pyplot as plt
            fig2, ax2 = plt.subplots(figsize=(4, 3))
            ax2.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
            ax2.plot([0, 1], [0, 1], "r--")
            ax2.legend()
            st.pyplot(fig2)
        col3, col4 = st.columns(2)
        with col3:
            st.markdown("Precision-Recall")
            pr, rc, _ = precision_recall_curve(yt, prob)
            import matplotlib.pyplot as plt
            fig3, ax3 = plt.subplots(figsize=(4, 3))
            ax3.plot(rc, pr)
            st.pyplot(fig3)
    else:
        if metrics is not None and "confusion_matrix" in metrics:
            with col1:
                st.markdown("Confusion Matrix (from metrics.json)")
                import seaborn as sns
                import matplotlib.pyplot as plt
                cm = np.array(metrics["confusion_matrix"], dtype=np.int32)
                fig, ax = plt.subplots(figsize=(4, 3))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                            xticklabels=["Non-Dropout", "Dropout"], yticklabels=["Non-Dropout", "Dropout"]) 
                st.pyplot(fig)
        with col2:
            img_path = os.path.join("results", "model_results_complete.png")
            if os.path.exists(img_path):
                st.markdown("ROC & PR (from saved visualization)")
                st.image(img_path, caption="Model Results")
            else:
                st.info("ROC/PR unavailable. Run training to generate processed data or saved visualization.")

st.subheader("Insights")
colA, colB = st.columns(2)
with colA:
    st.markdown("Feature Analysis")
    raw_path = os.path.join("data", "raw", "student_data_raw.csv")
    if os.path.exists(raw_path):
        df = pd.read_csv(raw_path)
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        target_candidates = ["dropout", "label", "target", "y"]
        target_col = next((c for c in target_candidates if c in df.columns), None)
        exclude_cols = {"student_id", "id"}
        if target_col:
            exclude_cols.add(target_col)
        feat_cols = [c for c in num_cols if c not in exclude_cols]
        if target_col:
            corr = df[feat_cols + [target_col]].corr()[target_col].drop(target_col).abs().sort_values(ascending=False)
            top = corr.head(12).reset_index()
            top.columns = ["feature", f"abs_corr_with_{target_col}"]
            st.dataframe(top, height=360)
        else:
            desc = df[feat_cols].agg(["mean", "std", np.var]).T.reset_index()
            desc.columns = ["feature", "mean", "std", "variance"]
            desc = desc.sort_values("variance", ascending=False).head(12)
            st.dataframe(desc, height=360)
    else:
        st.info("Raw dataset not found")
with colB:
    st.markdown("Performance Comparison")
    if comp is not None:
        base = comp.get("baseline_dnn", {})
        cnn = comp.get("cnn_lstm", {})
        imp = comp.get("improvements", {})
        df_comp = pd.DataFrame({
            "metric": list(cnn.keys()),
            "baseline_dnn": [base.get(k, None) for k in cnn.keys()],
            "cnn_lstm": [cnn.get(k, None) for k in cnn.keys()],
            "improvement": [imp.get(k, None) for k in cnn.keys()],
        })
        st.dataframe(df_comp, height=360)
    else:
        st.info("Comparison file not found. Run training to generate.")

st.subheader("Quick Predict")
if model is not None:
    if st.button("Random Sample Predict"):
        sample = np.random.normal(size=(1, timesteps, features)).astype(np.float32)
        from src.predict import predict as predict_any
        pred, prob = predict_any(model, sample)
        st.write({"pred": int(pred[0]), "prob": float(prob[0])})
