"""
Model training on the cleaned college-admissions dataset.

Trains three pipelines:
    - Logistic Regression
    - Random Forest
    - XGBoost

Saves:
    - Fitted pipelines              -> models/<name>.joblib
    - Test split (X_test, y_test)   -> models/test_split.joblib
    - Protected attrs for test rows -> models/test_protected.joblib

Fairness evaluation is intentionally NOT performed here. A separate
script (fairness_evaluation.py) should load the artifacts above.
"""

import os
import warnings

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score
from xgboost import XGBClassifier


#Configuration
RANDOM_STATE = 42
TEST_SIZE = 0.20
DATA_PATH = "../data/processed/admission_cleaned.csv"
OUTPUT_DIR = "models"
os.makedirs(OUTPUT_DIR, exist_ok=True)



#1. Loading data
try:
    df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )
except pd.errors.EmptyDataError:
    raise ValueError("Dataset file is empty.")
except pd.errors.ParserError as e:
    raise ValueError(f"Could not parse dataset: {e}")

df = df.dropna(subset=["admission_status"]).reset_index(drop=True)
df["admission_status"] = df["admission_status"].astype(int)



#2. Feature engineering
#Protected attributes are still derived here so we can persist them for the fairness script,
#but they are NOT used as model features.
df["income_quartile"] = pd.qcut(
    df["family_income"], q=4,
    labels=["Q1_lowest", "Q2", "Q3", "Q4_highest"],
).astype(str)

protected_cols = ["gender", "state", "income_quartile", "age"]

drop_for_training = ["student_id", "admission_status"] + protected_cols
feature_cols = [c for c in df.columns if c not in drop_for_training]

X = df[feature_cols].copy()
y = df["admission_status"].copy()

numeric_feats = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_feats = X.select_dtypes(exclude=[np.number]).columns.tolist()

print(f"Numeric features ({len(numeric_feats)}): {numeric_feats}")
print(f"Categorical features ({len(categorical_feats)}): {categorical_feats}")



#3. Train/test split (stratified) — keep indices for downstream alignment
try:
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df.index,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
    )

    if X_train.empty or X_test.empty:
        raise ValueError("Training or testing dataset is empty.")

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

except ValueError as e:
    raise ValueError(f"Train/test splitting failed: {e}") from e
except Exception as e:
    raise RuntimeError(f"Unexpected error during train/test splitting: {e}") from e


#Persist test split + protected attributes so fairness eval can use them
try:
    joblib.dump(
        {
            "X_test": X_test,
            "y_test": y_test,
            "idx_test": idx_test,
        },
        os.path.join(OUTPUT_DIR, "test_split.joblib"),
    )

    test_protected = df.loc[
        idx_test, protected_cols
    ].reset_index(drop=True)

    joblib.dump(
        test_protected,
        os.path.join(OUTPUT_DIR, "test_protected.joblib"),
    )

    print("Test split and protected attributes saved successfully.")

except (OSError, PermissionError) as e:
    raise OSError(f"Could not save test data: {e}") from e
except Exception as e:
    raise RuntimeError(f"Unexpected error while saving test data: {e}") from e



#4. Preprocessing pipeline
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_feats),
    ("cat", categorical_transformer, categorical_feats),
])



#5. Define the three models
try:
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
        ),
    }

except Exception as e:
    raise RuntimeError(f"Failed to initialize models: {e}") from e



#6. Train, sanity-check, and save each pipeline
summary_rows = []

for name, model in models.items():
    print(f"\n=== Training {name} ===")
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)

    #Sanity check: overall test metrics only (no fairness / group breakdown)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    tpr = recall_score(y_test, y_pred, pos_label=1, zero_division=np.nan)
    sel_rate = float(np.mean(y_pred))

    print(f"  test accuracy   : {acc:.4f}")
    print(f"  test selection  : {sel_rate:.4f}")
    print(f"  test TPR (recall): {tpr:.4f}")

    summary_rows.append({
        "Model": name,
        "Accuracy": acc,
        "SelectionRate": sel_rate,
        "TPR": tpr,
    })

    #Save the fitted pipeline for the fairness-evaluation script
    out_path = os.path.join(OUTPUT_DIR, f"{name}.joblib")
    joblib.dump(pipe, out_path)
    print(f"  saved -> {out_path}")