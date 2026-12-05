from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equal_opportunity_difference,
    equalized_odds_difference,
    selection_rate,
    true_positive_rate,
    false_negative_rate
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


    #Generates model predictions
    y_pred = model.predict(X_test)

    #Defining the metrics to calculate
    metrics = {
        "selection_rate": selection_rate,
        "true_positive_rate": true_positive_rate,
        "false_negative_rate": false_negative_rate,
        "accuracy": accuracy_score
    }

    #Calculating metrics for each sensitive group
    metric_frame = MetricFrame(
        metrics = metrics,
        y_true = y_test,
        y_pred = y_pred,
        sensitive_features = sensitive_features
    )

    #Calculating the fairness metrics
    results = {
        "demographic_parity_difference":
            demographic_parity_difference(
                y_true = y_test,
                y_pred = y_pred,
                sensitive_features = sensitive_features
            ),

        "demographic_parity_ratio":
            demographic_parity_ratio(
                y_true = y_test,
                y_pred = y_pred,
                sensitive_features = sensitive_features
            ),

        "equal_opportunity_difference":
            equal_opportunity_difference(
                y_true = y_test,
                y_pred = y_pred,
                sensitive_features = sensitive_features
            ),

        "equalized_odds_difference":
            equalized_odds_difference(
                y_true = y_test,
                y_pred = y_pred,
                sensitive_features = sensitive_features
            ),

        "group_metrics": metric_frame.by_group,
        "overall_metrics": metric_frame.overall
    }

    return results