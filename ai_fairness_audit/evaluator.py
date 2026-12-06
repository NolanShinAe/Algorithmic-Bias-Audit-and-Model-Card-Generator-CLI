"""
Fairness Evaluation Engine

Loads trained models and testing files.
Evaluates each model across protected attributes.
Saves fairness assessment results for PDF reporting.
"""

import os
import pandas as pd

from fairness_metrics import evaluate_model
from huggingface_hub import hf_hub_download
import joblib



#Defining the directories for storing the trained models and evaluation results
model_dir = "models"
output_dir = "fairness_results"

os.makedirs(output_dir, exist_ok=True)


#Download and load rf model from Hugging Face repo
try:
    path = hf_hub_download(
        repo_id="agunt2020/CLI_bias_audit_model",
        filename="RandomForest.joblib",
    )

    rf_model = joblib.load(path)

except Exception as e:
    print(f"Error downloading or loading Random Forest model: {e}")
    raise



#Defining the protected attributes
protected_attributes = [
    "gender",
    "state",
    "income_quartile",
    "age"
]


#Loading testing data and protected attributes
try:
    test_data = joblib.load(os.path.join(model_dir, "test_split.joblib"))

    X_test = test_data["X_test"]
    y_test = test_data["y_test"]

    protected_data = joblib.load(os.path.join(model_dir, "test_protected.joblib"))

except (FileNotFoundError, KeyError, EOFError, OSError) as e:
    print(f"Error loading testing data: {e}")
    raise


#Loading the trained models
models = {
    "RandomForest": rf_model,
    "LogisticRegression": joblib.load(os.path.join(model_dir, "LogisticRegression.joblib")),
    "XGBoost": joblib.load(os.path.join(model_dir, "XGBoost.joblib"))
}



#Evaluating the performance and fairness of each model
#Stores the overall fairness metrics for each model and protected attribute
all_results = []

#Stores group-level performance metrics separately for each protected attribute
group_results = {
    attribute: [] for attribute in protected_attributes
}

#Stores overall model performance metrics for each evaluation
overall_results = []


#Loops through each model to evaluate its performance
for model_name, model in models.items():
    print(f"\n\nEvaluating: {model_name}")

    for attribute in protected_attributes:
        print(f"Protected attribute: {attribute}")

        try:
            sensitive_features = protected_data[attribute]

            #Calculate fairness and performance metrics using the evaluation function
            results = evaluate_model(
                model=model,
                X_test=X_test,
                y_test=y_test,
                sensitive_features=sensitive_features
            )

        except Exception as e:
            print(
                f"Error evaluating {model_name} "
                f"for {attribute}: {e}"
            )
            raise


        #Save fairness metrics for current model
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
                results["equalized_odds_difference"]
        })


        #Save group-level metrics
        group_df = results["group_metrics"].copy()
        group_df.index.name = attribute

        #Reset index to create a column
        group_df = group_df.reset_index()

        #Add model name
        group_df["Model"] = model_name
        group_results[attribute].append(group_df)


        #Save overall performance metrics
        overall_df = results["overall_metrics"].to_frame().T

        overall_df["Model"] = model_name
        overall_df["Protected_Attribute"] = attribute

        overall_results.append(overall_df)


#Combing the results into dataframes
fairness_df = pd.DataFrame(all_results)

overall_df = pd.concat(overall_results, ignore_index=True)


#Exporting results to csv
try:
    fairness_df.to_csv(os.path.join(output_dir, "fairness_metrics.csv"), index=False)

    overall_df.to_csv(os.path.join(output_dir, "overall_performance_metrics.csv"), index=False)

    #Combining group-level performance results for each protected attribute and saving them
    for attribute, results_list in group_results.items():

        attribute_df = pd.concat(
            results_list,
            ignore_index=True
        )

        attribute_df.to_csv(
            os.path.join(
                output_dir,
                f"{attribute}_group_metrics.csv"
            ),
            index=False
        )

except (OSError, PermissionError) as e:
    print(f"Error saving evaluation results: {e}")
    raise



print("\nModel evaluation completed successfully!")
print(f"Results saved in: {output_dir}")

print("\n\nFairness metrics:")
print(fairness_df)

print("\n\nOverall performance:")
print(overall_df)
