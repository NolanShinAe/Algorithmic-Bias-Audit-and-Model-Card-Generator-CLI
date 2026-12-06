"""
Fairness Evaluation Engine

Loads trained models and testing files.
Evaluates each model across protected attributes.
Saves fairness assessment results for PDF reporting.
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from ai_fairness_audit.evaluation.fairness_metrics import evaluate_model

# Default models created by model_training.py
DEFAULT_MODELS = [
    "LogisticRegression",
    "RandomForest",
    "XGBoost",
]

def load_test_data(model_dir):
    """
    Load the saved test split and protected attributes.
    Expected files:
        test_split.joblib
        test_protected.joblib
    """
    model_dir = Path(model_dir)

    test_split_path = model_dir / "test_split.joblib"
    protected_path = model_dir / "test_protected.joblib"

    if not test_split_path.is_file():
        raise FileNotFoundError(
            f"Test split file not found: {test_split_path}"
        )

    if not protected_path.is_file():
        raise FileNotFoundError(
            f"Protected attributes file not found: {protected_path}"
        )

    try:
        test_data = joblib.load(test_split_path)
        protected_data = joblib.load(protected_path)

    except Exception as e:
        raise RuntimeError(
            f"Could not load testing artifacts: {e}"
        ) from e

    required_keys = {"X_test", "y_test"}
    missing_keys = required_keys - set(test_data.keys())

    if missing_keys:
        raise KeyError(
            f"Test split is missing required keys: {sorted(missing_keys)}"
        )

    X_test = test_data["X_test"]
    y_test = test_data["y_test"]

    if not isinstance(protected_data, pd.DataFrame):
        raise TypeError(
            "test_protected.joblib must contain a pandas DataFrame."
        )

    if len(X_test) == 0:
        raise ValueError("The test dataset is empty.")

    if not (len(X_test) == len(y_test) == len(protected_data)):
        raise ValueError(
            "The test features, target, and protected attributes "
            "must contain the same number of rows."
        )

    # Reset indexes to guarantee positional alignment across artifacts.
    if hasattr(X_test, "reset_index"):
        X_test = X_test.reset_index(drop=True)

    if hasattr(y_test, "reset_index"):
        y_test = y_test.reset_index(drop=True)

    protected_data = protected_data.reset_index(drop=True)

    return X_test, y_test, protected_data



def load_models(model_dir, model_names=None):
    """
    Load trained models from the local models directory.
    Each model must be saved as:
        <model_name>.joblib
    """
    model_dir = Path(model_dir)

    if model_names is None:
        model_names = DEFAULT_MODELS

    models = {}

    for model_name in model_names:
        model_path = model_dir / f"{model_name}.joblib"

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        try:
            models[model_name] = joblib.load(model_path)

        except Exception as e:
            raise RuntimeError(
                f"Could not load model '{model_name}': {e}"
            ) from e

    return models


def validate_inputs(
    X_test,
    y_test,
    protected_data,
    protected_attributes,
    models,
):
    """Validate the data and evaluation configuration."""
    if not protected_attributes:
        raise ValueError(
            "At least one protected attribute must be specified."
        )

    missing_attributes = [
        attribute
        for attribute in protected_attributes
        if attribute not in protected_data.columns
    ]

    if missing_attributes:
        raise ValueError(
            "The following protected attributes were not found "
            f"in test_protected.joblib: {missing_attributes}"
        )

    for attribute in protected_attributes:
        if protected_data[attribute].isna().any():
            raise ValueError(
                f"Protected attribute '{attribute}' contains missing values."
            )

    if hasattr(y_test, "isna") and y_test.isna().any():
        raise ValueError("The test target contains missing values.")

    if hasattr(X_test, "isna") and X_test.isna().to_numpy().any():
        raise ValueError(
            "The test features contain missing values. "
            "Check your training preprocessing pipeline."
        )

    if not models:
        raise ValueError("No models were loaded for evaluation.")



def run_evaluation(
        model_dir="models",
        output_dir="fairness_results",
        protected_attributes=None,
        model_names=None
):
    """
    Run fairness evaluation for each model and protected attribute.
    """
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)

    #Load testing artifacts once.
    X_test, y_test, protected_data = load_test_data(model_dir)

    #If no attributes are specified, use all saved protected columns.
    if protected_attributes is None:
        protected_attributes = protected_data.columns.tolist()

        #Load locally trained models.
        models = load_models(
            model_dir=model_dir,
            model_names=model_names
        )

        validate_inputs(
            X_test=X_test,
            y_test=y_test,
            protected_data=protected_data,
            protected_attributes=protected_attributes,
            models=models
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        # Store fairness metrics for every model and attribute.
        all_results = []

        # Store group-level metrics separately for each attribute.
        group_results = {
            attribute: []
            for attribute in protected_attributes
        }

        #Store overall model performance results.
        overall_results = []

        for model_name, model in models.items():
            print(f"\nEvaluating model: {model_name}")

            for attribute in protected_attributes:
                print(f"  Protected attribute: {attribute}")

                sensitive_features = protected_data[attribute]

                try:
                    results = evaluate_model(
                        model=model,
                        X_test=X_test,
                        y_test=y_test,
                        sensitive_features=sensitive_features
                    )

                except Exception as e:
                    raise RuntimeError(
                        f"Evaluation failed for model '{model_name}' "
                        f"and protected attribute '{attribute}': {e}"
                    ) from e

                # Collect overall fairness metrics.
                all_results.append({
                    "Model": model_name,
                    "Protected_Attribute": attribute,

                    "Demographic_Parity_Difference":
                        results["demographic_parity_difference"],

                    "Demographic_Parity_Ratio":
                        results["demographic_parity_ratio"],

                    "Equal_Opportunity_Difference":
                        results["equal_opportunity_difference"],

                    "Equalized_Odds_Difference":
                        results["equalized_odds_difference"],
                })

                # Collect group-level performance metrics.
                group_df = results["group_metrics"].copy()

                group_df.index.name = attribute
                group_df = group_df.reset_index()

                group_df["Model"] = model_name

                group_results[attribute].append(group_df)

                # Collect overall performance metrics.
                overall_df = results["overall_metrics"].to_frame().T

                overall_df["Model"] = model_name
                overall_df["Protected_Attribute"] = attribute

                overall_results.append(overall_df)

        # Combine the collected results.
        fairness_df = pd.DataFrame(all_results)

        overall_df = pd.concat(
            overall_results,
            ignore_index=True,
        )

        # Save the fairness assessment outputs.
        fairness_path = output_dir / "fairness_metrics.csv"
        overall_path = output_dir / "overall_performance_metrics.csv"

        fairness_df.to_csv(fairness_path, index=False)
        overall_df.to_csv(overall_path, index=False)

        group_paths = {}

        for attribute, results_list in group_results.items():

            if not results_list:
                continue

            attribute_df = pd.concat(
                results_list,
                ignore_index=True,
            )

            group_path = output_dir / f"{attribute}_group_metrics.csv"

            attribute_df.to_csv(group_path, index=False)

            group_paths[attribute] = group_path

        print("\nModel evaluation completed successfully.")
        print("------------------------------------------")
        print(f"Models evaluated: {list(models.keys())}")
        print(f"Protected attributes: {protected_attributes}")
        print(f"Results directory: {output_dir}")

        print("\nFairness metrics:")
        print(fairness_df)

        print("\nOverall performance:")
        print(overall_df)

        return {
            "fairness": fairness_df,
            "overall": overall_df,
            "groups": group_results,
            "fairness_path": fairness_path,
            "overall_path": overall_path,
            "group_paths": group_paths,
        }


def main():
    """Command-line interface for the evaluation engine."""
    parser = argparse.ArgumentParser(
        description="Evaluate model fairness across protected attributes."
    )

    parser.add_argument(
        "--model-dir",
        default="models",
        help="Directory containing trained models and test artifacts."
    )

    parser.add_argument(
        "--output-dir",
        default="fairness_results",
        help="Directory where evaluation CSV files will be saved."
    )

    parser.add_argument(
        "--protected",
        nargs="*",
        default=None,
        help=(
            "Protected attributes to evaluate. "
            "If omitted, all columns in test_protected.joblib are used.")
    )

    parser.add_argument(
        "--models",
        nargs="*",
        default=DEFAULT_MODELS,
        help="Model names to evaluate."
    )

    args = parser.parse_args()
    run_evaluation(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        protected_attributes=args.protected,
        model_names=args.models
    )

    if __name__ == "__main__":
        main()
