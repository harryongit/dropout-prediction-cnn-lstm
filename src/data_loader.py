import pandas as pd
import numpy as np

def load_raw_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def generate_student_dataset(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    np.random.seed(random_state)

    data = {
        "student_id": np.arange(1, n_samples + 1),
        "semester_1_gpa": np.random.uniform(4.5, 10.0, n_samples),
        "semester_2_gpa": np.random.uniform(4.5, 10.0, n_samples),
        "attendance_rate": np.random.uniform(60, 100, n_samples),
        "assignment_completion_rate": np.random.uniform(50, 100, n_samples),
        "lms_login_frequency": np.random.randint(2, 30, n_samples),
        "forum_participation_count": np.random.randint(0, 50, n_samples),
        "resource_access_count": np.random.randint(10, 500, n_samples),
        "gpa_trend": np.random.uniform(-2, 2, n_samples),
        "attendance_trend": np.random.uniform(-30, 30, n_samples),
        "engagement_trend": np.random.uniform(-50, 50, n_samples),
        "admission_type": np.random.choice(["regular", "management", "sponsored"], n_samples),
        "background_engineering": np.random.choice([0, 1], n_samples),
        "distance_from_campus_km": np.random.uniform(5, 200, n_samples),
    }
    df = pd.DataFrame(data)

    dropout_probability = (
        0.3 * (1 - df["semester_2_gpa"] / 10.0)
        + 0.2 * (1 - df["attendance_rate"] / 100.0)
        + 0.15 * (1 - df["lms_login_frequency"] / 30.0)
        + 0.2 * (df["gpa_trend"] < -0.5).astype(float)
        + 0.15 * np.random.random(n_samples)
    )
    df["dropout"] = (dropout_probability > 0.5).astype(int)
    return df

def get_dataset(n_samples: int = 5000, random_state: int = 42) -> tuple:
    df = generate_student_dataset(n_samples=n_samples, random_state=random_state)
    df_processed = pd.get_dummies(df, columns=["admission_type"], drop_first=True)
    X = df_processed.drop(["student_id", "dropout"], axis=1)
    y = df_processed["dropout"].values.astype(np.int32)
    return X.values.astype(np.float32), y

