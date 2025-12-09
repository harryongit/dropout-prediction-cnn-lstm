import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

def scale_features(X: np.ndarray, scaler: StandardScaler | None = None) -> tuple:
    if X.ndim == 3:
        n, t, f = X.shape
        X2d = X.reshape(n, t * f)
        if scaler is None:
            scaler = StandardScaler()
            X2d = scaler.fit_transform(X2d)
        else:
            X2d = scaler.transform(X2d)
        X_scaled = X2d.reshape(n, t, f).astype(np.float32)
        return X_scaled, scaler
    elif X.ndim == 2:
        if scaler is None:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
        else:
            X_scaled = scaler.transform(X)
        return X_scaled.astype(np.float32), scaler
    else:
        raise ValueError("X must be 2D or 3D array")

def apply_smote(X: np.ndarray, y: np.ndarray) -> tuple:
    if X.ndim == 3:
        n, t, f = X.shape
        X2d = X.reshape(n, t * f)
        smote = SMOTE(k_neighbors=5)
        X_res, y_res = smote.fit_resample(X2d, y)
        X_res_seq = X_res.reshape(X_res.shape[0], t, f).astype(np.float32)
        return X_res_seq, y_res.astype(np.int32)
    elif X.ndim == 2:
        smote = SMOTE(k_neighbors=5)
        X_res, y_res = smote.fit_resample(X, y)
        return X_res.astype(np.float32), y_res.astype(np.int32)
    else:
        raise ValueError("X must be 2D or 3D array")

def engineer_features(X: np.ndarray) -> np.ndarray:
    return X
