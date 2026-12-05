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

path = hf_hub_download(
    repo_id="agunt2020/CLI_bias_audit_model",
    filename="RandomForest.joblib",
)
rf_model = joblib.load(path)
