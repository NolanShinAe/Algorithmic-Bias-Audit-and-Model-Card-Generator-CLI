"""
Fairness Evaluation Engine

Loads trained models and testing files.
Evaluates each model across protected attributes.
Saves fairness assessment results for PDF reporting.
"""

import os
import joblib
import pandas as pd
import numpy as np

from fairness_metrics import evaluate_model
from huggingface_hub import hf_hub_download
import joblib


#Storing folders
model_dir = "models"
output_dir = "fairness_results"


#Download rf model from Hugging Face
path = hf_hub_download(
    repo_id="agunt2020/CLI_bias_audit_model",
    filename="RandomForest.joblib",
)
rf_model = joblib.load(path)


protected_attributes = [
    "gender",
    "state",
    "income_quartile",
    "age"
]

#Loading testing data
test_data = joblib.load(os.path.join(model_dir, "test_split.joblib"))

X_test = test_data["X_test"]
y_test = test_data["y_test"]

protected_data = joblib.load(os.path.join(model_dir, "test_protected.joblib"))


#Loading the models
models = {
    "RandomForest": rf_model,
    "LogisticRegression": joblib.load(os.path.join(model_dir, "LogisticRegression.joblib")),
    "XGBoost": joblib.load(os.path.join(model_dir, "XGBoost.joblib"))
}

#Evaluating the models
all_results = []
group_results = []
overall_results = []

for model in models:
    print(f"Evaluating: {model}")
