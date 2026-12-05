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
