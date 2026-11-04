import os, json, yaml, hashlib, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

with open("lab04/src/config.yaml", "r") as f:
    config = yaml.safe_load(f)

SEED = config["dataset"]["random_seed"]
np.random.seed(SEED)
os.makedirs("lab04/results", exist_ok=True)

def compute_df_sha256(df):
    h = pd.util.hash_pandas_object(df, index=True)
    return hashlib.sha256(h.values.tobytes()).hexdigest()

def compute_array_sha256(arr):
    if hasattr(arr, "toarray"):
        arr = arr.toarray()
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()

class OutlierClipper(BaseEstimator, TransformerMixin):
    def __init__(self, lower_quantile=0.01, upper_quantile=0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.lower_bounds_ = X_df.quantile(self.lower_quantile).values
        self.upper_bounds_ = X_df.quantile(self.upper_quantile).values
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_bounds_, self.upper_bounds_)

class AdultFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        df = X.copy()
        df["net_capital"] = df["capital-gain"].astype(float) - df["capital-loss"].astype(float)
        df["has_capital_activity"] = ((df["capital-gain"].astype(float) > 0) | (df["capital-loss"].astype(float) > 0)).astype(int)
        df["hours_per_age_ratio"] = df["hours-per-week"].astype(float) / (df["age"].astype(float) + 1e-5)
        return df

if __name__ == "__main__":
    print("1. Загрузка UCI Adult (v2)...")
    adult = fetch_openml(name="adult", version=2, as_frame=True)
    df_raw = adult.frame.copy()
    raw_sha256 = compute_df_sha256(df_raw)

    target_col = "class"
    num_cols = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
    cat_cols = [c for c in df_raw.columns if c not in num_cols + [target_col]]

    raw_labels = df_raw[target_col].astype(str).str.strip().str.rstrip(".")
    invalid_labels_count = int((~raw_labels.isin({"<=50K", ">50K"})).sum())
    label_distribution = raw_labels.value_counts(normalize=True).round(4).to_dict()

    range_violations = {}
    for col, (low, high) in config["validation_ranges"].items():
        vals = pd.to_numeric(df_raw[col], errors="coerce")
        range_violations[col] = int(((vals < low) | (vals > high) | vals.isna()).sum())

    missing_per_col = df_raw.isna().sum().to_dict()
    raw_duplicates = int(df_raw.duplicated().sum())

    y_clean = (raw_labels == ">50K").astype(int)
    X_raw = df_raw.drop(columns=[target_col])

    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y_clean, test_size=config["dataset"]["test_size"], random_state=SEED, stratify=y_clean
    )

    train_combined = X_train.copy()
    train_combined[target_col] = y_train
    train_dups_removed = int(train_combined.duplicated().sum())
    train_combined = train_combined.drop_duplicates()
    X_train = train_combined.drop(columns=[target_col])
    y_train = train_combined[target_col]

    engineered_num_cols = num_cols + ["net_capital", "has_capital_activity", "hours_per_age_ratio"]
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clipper", OutlierClipper(0.01, 0.99)),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, engineered_num_cols),
        ("cat", categorical_transformer, cat_cols)
    ])
    full_pipeline = Pipeline([
        ("feature_engineering", AdultFeatureEngineer()),
        ("preprocessor", preprocessor)
    ])

    X_train_processed = full_pipeline.fit_transform(X_train, y_train)
    X_test_processed = full_pipeline.transform(X_test)

    train_sha256 = compute_array_sha256(X_train_processed)
    test_sha256 = compute_array_sha256(X_test_processed)

    joblib.dump(full_pipeline, "lab04/results/leakage_free_pipeline.joblib")

    validation_report = {
        "dataset_name": "UCI Adult (OpenML v2)",
        "random_seed": SEED,
        "shapes": {
            "raw_total": list(df_raw.shape),
            "train_after_dedup": list(X_train.shape),
            "test_raw": list(X_test.shape),
            "train_transformed": list(X_train_processed.shape),
            "test_transformed": list(X_test_processed.shape)
        },
        "schema_and_range_validation": {
            "range_violations_count": range_violations,
            "missing_values_per_column": {k: int(v) for k, v in missing_per_col.items() if v > 0}
        },
        "duplicate_detection": {
            "raw_total_duplicates": raw_duplicates,
            "train_duplicates_removed": train_dups_removed
        },
        "label_quality_audit": {
            "invalid_or_corrupted_labels": invalid_labels_count,
            "class_balance": label_distribution
        },
        "sha256_hashes": {
            "raw_dataset_sha256": raw_sha256,
            "processed_X_train_sha256": train_sha256,
            "processed_X_test_sha256": test_sha256
        }
    }
    with open("lab04/results/validation_report.json", "w") as f:
        json.dump(validation_report, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    missing_s = pd.Series(missing_per_col)
    missing_s = missing_s[missing_s > 0]
    axes[0].bar(missing_s.index, missing_s.values, color="#d62728")
    axes[0].set_title("Missing Values Count per Feature")
    axes[1].bar(list(label_distribution.keys()), [v * 100 for v in label_distribution.values()], color=["#1f77b4", "#2ca02c"])
    axes[1].set_title("Class Distribution (%)")
    plt.tight_layout()
    plt.savefig("lab04/results/data_quality_summary.png", dpi=200)
    print("Готово! SHA256 (Raw):", raw_sha256)
