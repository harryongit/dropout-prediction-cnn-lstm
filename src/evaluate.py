import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix

def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary")
    metrics = {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
    if y_prob is not None:
        try:
            auc = float(roc_auc_score(y_true, y_prob))
            metrics["auc_roc"] = auc
        except Exception:
            pass
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.astype(np.int32).tolist()
    return metrics

