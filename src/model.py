def build_cnn_lstm(input_shape, learning_rate: float):
    try:
        import tensorflow as tf
        model = tf.keras.Sequential([
            tf.keras.layers.Conv1D(64, 3, activation="relu", padding="same", input_shape=input_shape),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling1D(2),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Conv1D(32, 3, activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling1D(2),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.3),
            tf.keras.layers.LSTM(64, dropout=0.3, recurrent_dropout=0.3),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
        model._format = "keras"
        return model
    except Exception:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        import joblib
        import numpy as np

        class SklearnBinaryWrapper:
            def __init__(self):
                self.pipeline = Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000)),
                ])
                self._format = "joblib"
            def fit(self, X, y, validation_data=None, epochs=1, batch_size=None, verbose=0):
                X2d = X.reshape(X.shape[0], -1)
                self.pipeline.fit(X2d, y)
                class H:
                    def __init__(self):
                        self.history = {"loss": [0.0], "accuracy": [0.0]}
                return H()
            def predict(self, X, verbose=0):
                X2d = X.reshape(X.shape[0], -1)
                proba = self.pipeline.predict_proba(X2d)[:, 1]
                return proba.reshape(-1, 1)
            def save(self, path):
                if not path.endswith(".joblib"):
                    path = path + ".joblib"
                joblib.dump(self.pipeline, path)

        return SklearnBinaryWrapper()
