import os
import json
import random
import numpy as np
import yaml
import pandas as pd
from datetime import datetime
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    precision_recall_curve,
)
try:
    import tensorflow as tf
    from tensorflow import keras
except Exception:
    tf = None
    keras = None

try:
    from src.data_loader import get_dataset, generate_student_dataset
    from src.preprocessing import engineer_features, scale_features, apply_smote
    from src.model import build_cnn_lstm
    from src.evaluate import compute_metrics
except ModuleNotFoundError:
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from src.data_loader import get_dataset, generate_student_dataset
    from src.preprocessing import engineer_features, scale_features, apply_smote
    from src.model import build_cnn_lstm
    from src.evaluate import compute_metrics

def main():
    with open(os.path.join("config", "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join("config", "paths.yaml"), "r", encoding="utf-8") as f:
        paths = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        os.environ["TF_DETERMINISTIC_OPS"] = "1"
    except Exception:
        pass

    X2d, y = get_dataset(n_samples=5000, random_state=seed)
    os.makedirs(os.path.join("data", "raw"), exist_ok=True)
    df_raw = generate_student_dataset(n_samples=5000, random_state=seed)
    df_raw.to_csv(os.path.join("data", "raw", "student_data_raw.csv"), index=False)
    X2d = engineer_features(X2d)

    X_train2d, X_test2d, y_train, y_test = train_test_split(X2d, y, test_size=0.2, random_state=seed, stratify=y)

    X_train_scaled2d, scaler = scale_features(X_train2d)
    X_test_scaled2d, _ = scale_features(X_test2d, scaler)
    os.makedirs("models", exist_ok=True)
    with open(os.path.join("models", "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    timesteps = 5
    n_features = X_train_scaled2d.shape[1]
    n_features_per_step = n_features // timesteps
    usable_features = n_features_per_step * timesteps

    if usable_features < n_features:
        X_train_scaled2d = X_train_scaled2d[:, :usable_features]
        X_test_scaled2d = X_test_scaled2d[:, :usable_features]

    X_train_seq = X_train_scaled2d.reshape(X_train_scaled2d.shape[0], timesteps, n_features_per_step)
    X_test_seq = X_test_scaled2d.reshape(X_test_scaled2d.shape[0], timesteps, n_features_per_step)
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)

    X_train_bal, y_train_bal = apply_smote(X_train_seq, y_train)
    np.save(os.path.join("data", "processed", "X_train_processed.npy"), X_train_seq)
    np.save(os.path.join("data", "processed", "y_train_processed.npy"), y_train_bal)
    np.save(os.path.join("data", "processed", "X_test_processed.npy"), X_test_seq)
    np.save(os.path.join("data", "processed", "y_test_processed.npy"), y_test)

    
    print(f" X_train shape: {X_train_bal.shape}")
    print(f" X_test shape: {X_test_seq.shape}")

    input_shape = (timesteps, n_features_per_step)
    model = build_cnn_lstm(input_shape=input_shape, learning_rate=float(cfg.get("learning_rate", 0.001)))
    fmt = getattr(model, "_format", "keras")

    os.makedirs(paths.get("models_dir", "models"), exist_ok=True)
    os.makedirs(paths.get("results_dir", "results"), exist_ok=True)

    if fmt == "keras" and keras is not None:
        early_stopping = keras.callbacks.EarlyStopping(monitor="val_auc", patience=10, restore_best_weights=True, verbose=1, mode="max")
        model_checkpoint = keras.callbacks.ModelCheckpoint(
            os.path.join(paths.get("models_dir", "models"), "best_cnn_lstm_model.h5"),
            monitor="val_auc",
            save_best_only=True,
            verbose=0,
            mode="max",
        )
        reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-7)
        history = model.fit(
            X_train_bal,
            y_train_bal,
            validation_data=(X_test_seq, y_test),
            epochs=int(cfg.get("epochs", 20)),
            batch_size=int(cfg.get("batch_size", 64)),
            callbacks=[early_stopping, model_checkpoint, reduce_lr],
            verbose=2,
        )
    else:
        history = model.fit(
            X_train_bal,
            y_train_bal,
            validation_data=(X_test_seq, y_test),
            epochs=int(cfg.get("epochs", 20)),
            batch_size=int(cfg.get("batch_size", 64)),
            verbose=2,
        )

    y_prob = model.predict(X_test_seq, verbose=0).reshape(-1)
    y_pred = (y_prob >= 0.5).astype(np.int32)
    metrics = compute_metrics(y_test, y_pred, y_prob)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Non-Dropout", "Dropout"]))

    metrics_path = os.path.join(paths.get("results_dir", "results"), "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    hist_path = os.path.join(paths.get("results_dir", "results"), "training_history.csv")
    import csv
    keys = list(history.history.keys())
    rows = zip(*[history.history[k] for k in keys])
    with open(hist_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        writer.writerows(rows)

    fmt = getattr(model, "_format", "keras")
    base_name = "cnn_lstm"
    if fmt == "keras":
        model_path = os.path.join(paths.get("models_dir", "models"), base_name + ".keras")
    else:
        model_path = os.path.join(paths.get("models_dir", "models"), base_name + ".joblib")
    model.save(model_path)
    if fmt == "keras":
        model.save(os.path.join(paths.get("models_dir", "models"), "final_cnn_lstm_model.h5"))

    meta = {
        "format": fmt,
        "timesteps": timesteps,
        "features_per_step": n_features_per_step,
        "input_shape": list(input_shape),
    }
    with open(os.path.join(paths.get("models_dir", "models"), "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Saved model to", model_path)
    print("Saved metrics to", metrics_path)
    print(json.dumps(metrics, indent=2))

    os.makedirs(paths.get("results_dir", "results"), exist_ok=True)
    final_metrics_path = os.path.join(paths.get("results_dir", "results"), "final_metrics.json")
    cm = confusion_matrix(y_test, y_pred)
    specificity = float(recall_score(y_test, y_pred, pos_label=0))
    final_metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "auc_roc": float(roc_auc_score(y_test, y_prob)),
        "specificity": specificity,
    }
    with open(final_metrics_path, "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        fig = plt.figure(figsize=(24, 18))
        fig.patch.set_facecolor("white")
        plt.subplot(2, 3, 1)
        if "loss" in history.history:
            plt.plot(history.history["loss"], label="Train")
        if "val_loss" in history.history:
            plt.plot(history.history["val_loss"], label="Val")
        plt.title("Loss")
        plt.legend(); plt.grid()
        plt.subplot(2, 3, 2)
        if "accuracy" in history.history:
            plt.plot(history.history["accuracy"], label="Train")
        if "val_accuracy" in history.history:
            plt.plot(history.history["val_accuracy"], label="Val")
        plt.title("Accuracy")
        plt.legend(); plt.grid()
        plt.subplot(2, 3, 3)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title("Confusion Matrix")
        plt.subplot(2, 3, 4)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
        plt.plot([0, 1], [0, 1], "r--")
        plt.title("ROC"); plt.legend()
        plt.subplot(2, 3, 5)
        pr, rc, _ = precision_recall_curve(y_test, y_prob)
        plt.plot(rc, pr)
        plt.title("Precision-Recall")
        plt.subplot(2, 3, 6)
        keys = list(final_metrics.keys()); vals = list(final_metrics.values())
        plt.bar(keys, vals)
        plt.title("Metrics"); plt.xticks(rotation=45)
        plt.tight_layout()
        out_png2 = os.path.join(paths.get("results_dir", "results"), "model_results_complete.png")
        plt.savefig(out_png2, dpi=300)
        plt.close()
    except Exception:
        pass

    if fmt == "keras" and keras is not None:
        try:
            best_path = os.path.join(paths.get("models_dir", "models"), "best_cnn_lstm_model.h5")
            if os.path.exists(best_path):
                model.load_weights(best_path)
                y_prob = model.predict(X_test_seq, verbose=0).reshape(-1)
                y_pred = (y_prob >= 0.5).astype(np.int32)
        except Exception:
            pass

        def build_baseline_dnn(inp_shape):
            m = keras.models.Sequential([
                keras.layers.Flatten(input_shape=inp_shape),
                keras.layers.Dense(128, activation="relu"),
                keras.layers.Dropout(0.3),
                keras.layers.Dense(64, activation="relu"),
                keras.layers.Dropout(0.3),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dropout(0.2),
                keras.layers.Dense(1, activation="sigmoid"),
            ])
            m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy", keras.metrics.AUC(name="auc")])
            return m
        baseline_model = build_baseline_dnn(input_shape)
        try:
            es = keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)
            baseline_model.fit(X_train_bal, y_train_bal, epochs=50, batch_size=32, validation_split=0.2, callbacks=[es], verbose=0)
        except Exception:
            pass
        y_pred_b_proba = baseline_model.predict(X_test_seq, verbose=0).reshape(-1)
        y_pred_b = (y_pred_b_proba >= 0.5).astype(np.int32)
        baseline_metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred_b)),
            "precision": float(precision_score(y_test, y_pred_b)),
            "recall": float(recall_score(y_test, y_pred_b)),
            "f1_score": float(f1_score(y_test, y_pred_b)),
            "auc_roc": float(roc_auc_score(y_test, y_pred_b_proba)),
        }
        comparison = {
            "baseline_dnn": baseline_metrics,
            "cnn_lstm": final_metrics,
            "improvements": {k: final_metrics[k] - baseline_metrics.get(k, 0.0) for k in final_metrics},
        }
        with open(os.path.join(paths.get("results_dir", "results"), "model_comparison.json"), "w", encoding="utf-8") as f:
            json.dump(comparison, f, indent=2)

    sample_idx = np.random.choice(X_test_seq.shape[0], size=min(10, X_test_seq.shape[0]), replace=False)
    sample_X = X_test_seq[sample_idx]
    sample_y = y_test[sample_idx]
    demo_rows = []
    for i, idx in enumerate(sample_idx):
        p = float(model.predict(sample_X[i:i+1], verbose=0).reshape(-1)[0])
        pred = int(p >= 0.5)
        demo_rows.append({
            "student_id": int(idx),
            "actual": int(sample_y[i]),
            "predicted": pred,
            "probability": p,
        })
    pd.DataFrame(demo_rows).to_csv(os.path.join(paths.get("results_dir", "results"), "real_time_predictions.csv"), index=False)

    final_summary = {
        "dataset_samples": int(X2d.shape[0] + X_test2d.shape[0] + X_train2d.shape[0]) if isinstance(X2d, np.ndarray) else 5000,
        "features": int(X_train2d.shape[1]),
        "cnn_lstm_performance": final_metrics,
        "architecture": "CNN-LSTM Hybrid" if fmt == "keras" else "Logistic Regression (Fallback)",
        "parameters": int(getattr(model, "count_params", lambda: 0)()),
        "date": datetime.now().strftime("%Y-%m-%d"),
    }
    with open(os.path.join(paths.get("results_dir", "results"), "FA2_complete_summary.json"), "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2)

if __name__ == "__main__":
    main()
