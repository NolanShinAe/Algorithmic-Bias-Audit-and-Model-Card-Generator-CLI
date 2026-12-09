from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equal_opportunity_difference,
    equalized_odds_difference,
    selection_rate,
    true_positive_rate,
    false_negative_rate,
    count
)

from sklearn.metrics import accuracy_score


def evaluate_model (model, X_test, y_test, sensitive_features):
    """
    Parameters:
        model: previously trained model
        X_test: input features from testing dataset
        y_test: actual test outcomes
        sensitive_features: sensitive or demographic trait (e.g. gender)
    """

    #Check that the datasets contain observations
    if len(X_test) == 0:
        raise ValueError("X_test cannot be empty.")

    #Check that all inputs contain the same number of observations
    if not (
            len(X_test) == len(y_test) == len(sensitive_features)
    ):
        raise ValueError(
            "X_test, y_test and sensitive_features "
            "must contain the same number of observations."
        )

    #Check for missing values
    if hasattr(X_test, "isnull") and X_test.isnull().values.any():
        raise ValueError("X_test contains missing values.")

    if hasattr(y_test, "isnull") and y_test.isnull().any():
        raise ValueError("y_test contains missing values.")

    if hasattr(sensitive_features, "isnull") and sensitive_features.isnull().any():
        raise ValueError("sensitive_features contains missing values.")



    try:
        #Generate model predictions
        y_pred = model.predict(X_test)

        #Define the metrics to calculate
        metrics = {
            "count": count,
            "selection_rate": selection_rate,
            "true_positive_rate": true_positive_rate,
            "false_negative_rate": false_negative_rate,
            "accuracy": accuracy_score
        }

        #Calculate metrics for each sensitive group
        metric_frame = MetricFrame(
            metrics=metrics,
            y_true=y_test,
            y_pred=y_pred,
            sensitive_features=sensitive_features
        )

        #Calculate the fairness metrics
        results = {
            "demographic_parity_difference":
                demographic_parity_difference(
                    y_true=y_test,
                    y_pred=y_pred,
                    sensitive_features=sensitive_features
                ),

            "demographic_parity_ratio":
                demographic_parity_ratio(
                    y_true=y_test,
                    y_pred=y_pred,
                    sensitive_features=sensitive_features
                ),

            "equal_opportunity_difference":
                equal_opportunity_difference(
                    y_true=y_test,
                    y_pred=y_pred,
                    sensitive_features=sensitive_features
                ),

            "equalized_odds_difference":
                equalized_odds_difference(
                    y_true=y_test,
                    y_pred=y_pred,
                    sensitive_features=sensitive_features
                ),

            "group_metrics": metric_frame.by_group,
            "overall_metrics": metric_frame.overall
        }

        return results

    except Exception as e:
        raise RuntimeError(
            f"Model evaluation failed: {e}"
        ) from e