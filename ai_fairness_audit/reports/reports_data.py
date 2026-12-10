"""
Loads evaluator CSV outputs and builds the context dictionary
for the Jinja2 fairness assessment report.
"""

import json
import pandas as pd

from pathlib import Path


#Default configurations
DEFAULT_THRESHOLDS = {
    "Demographic_Parity_Ratio": {
        "pass_min": 0.80,
        "warn_min": 0.70},
    "Demographic_Parity_Difference": {
        "pass_max": 0.10,
        "warn_max": 0.20},
    "Equal_Opportunity_Difference": {
        "pass_max": 0.05,
        "warn_max": 0.10},
    "Equalized_Odds_Difference": {
        "pass_max": 0.10,
        "warn_max": 0.20}}


ATTR_LABEL = {
    "age": "Age at application",
    "gender": "Gender",
    "state": "State",
    "income_quartile": "Socioeconomic status"}


METRIC_LABEL = {
    "Demographic_Parity_Ratio": "Disparate impact ratio",
    "Demographic_Parity_Difference": "Demographic parity difference",
    "Equal_Opportunity_Difference": "Equal opportunity difference",
    "Equalized_Odds_Difference": "Equalized odds difference"}


METRIC_CALL = {
    "Demographic_Parity_Ratio": "demographic_parity_ratio",
    "Demographic_Parity_Difference": "demographic_parity_difference",
    "Equal_Opportunity_Difference": "equal_opportunity_difference",
    "Equalized_Odds_Difference": "equalized_odds_difference"}


#Loading thresholds from JSON or use the defaults
def load_thresholds(thresholds_path=None):

    thresholds = DEFAULT_THRESHOLDS.copy()

    if thresholds_path is None:
        return thresholds

    path = Path(thresholds_path)
    if not path.exists():
        raise FileNotFoundError(f"Threshold configuration not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        custom_thresholds = json.load(file)

    if not isinstance(custom_thresholds, dict):
        raise ValueError("Threshold configuration must be a JSON object.")

    thresholds.update(custom_thresholds)

    return thresholds



def status_for(metric_name, value, thresholds=None):
    """
    Return a status and display symbol for a metric.

    Metrics without configured thresholds are informational,
    rather than automatically passing.
    """

    if value is None or pd.isna(value):
        return "warning", "N/A"

    thresholds = thresholds or DEFAULT_THRESHOLDS
    threshold = thresholds.get(metric_name)

    if threshold is None:
        return "informational", "Info"

    if "pass_max" in threshold:
        if value <= threshold["pass_max"]:
            return "pass", "Pass"

        if value <= threshold["warn_max"]:
            return "warning", "Warning"

        return "fail", "Fail"

    if "pass_min" in threshold:
        if value >= threshold["pass_min"]:
            return "pass", "Pass"

        if value >= threshold["warn_min"]:
            return "warning", "Warning"

        return "fail", "Fail"

    return "warning", "N/A"

#Returning the highest-severity status
def worst_status(statuses):

    order = {
        "informational": 0,
        "pass": 1,
        "warning": 2,
        "fail": 3}

    return max(statuses, key=lambda status: order.get(status, 2)) if statuses else "warning"



#Loading the evaluation results and construct the report context
def load_report_context(
        results_dir="fairness_results",
        model_dir="models",
        model_metadata_path="models/model_metadata.json",
        target_model=None,
        generated_override=None,
        metadata=None,
        thresholds_path=None):

    results_dir = Path(results_dir)
    metadata = metadata or {}
    thresholds = load_thresholds(thresholds_path)


    #Loading the evaluator outputs
    fairness_path = results_dir / "fairness_metrics.csv"
    overall_path = results_dir / "overall_performance_metrics.csv"

    if not fairness_path.exists():
        raise FileNotFoundError(f"Missing file: {fairness_path}")

    if not overall_path.exists():
        raise FileNotFoundError(f"Missing file: {overall_path}")

    fairness = pd.read_csv(fairness_path)
    overall = pd.read_csv(overall_path)

    required_fairness_columns = {
        "Model",
        "Protected_Attribute",
        "Demographic_Parity_Ratio",
        "Demographic_Parity_Difference",
        "Equal_Opportunity_Difference",
        "Equalized_Odds_Difference"}

    missing = required_fairness_columns - set(fairness.columns)

    if missing:
        raise ValueError(f"fairness_metrics.csv is missing columns: {sorted(missing)}")

    if fairness.empty:
        raise ValueError("fairness_metrics.csv contains no results.")


    #Loading the group-level CSVs
    group_frames = {}

    for path in results_dir.glob("*_group_metrics.csv"):
        attr = path.name.removesuffix("_group_metrics.csv")
        group_frames[attr] = pd.read_csv(path)

    #Selecting the report model
    available_models = fairness["Model"].dropna().unique().tolist()

    if not available_models:
        raise ValueError("No model results were found.")

    if target_model is not None:
        if target_model not in available_models:
            raise ValueError(f"Model {target_model!r} not found. Available models: {available_models}")

        primary_model = target_model
    else:
        order = {
            "informational": 0,
            "pass": 1,
            "warning": 2,
            "fail": 3}

        primary_model = None
        worst_score = -1

        metric_columns = list(METRIC_LABEL.keys())

        for model, subset in fairness.groupby("Model"):
            statuses = []

            for metric in metric_columns:
                if metric not in subset.columns:
                    continue

                values = pd.to_numeric(subset[metric], errors="coerce")

                value = (values.min()
                         if metric == "Demographic_Parity_Ratio"
                         else values.abs().max())

                status, _ = status_for(metric, value, thresholds)
                statuses.append(status)

            model_status = worst_status(statuses)
            score = order.get(model_status, 2)

            if score > worst_score:
                worst_score = score
                primary_model = model

    #Filtering the results for the selected model
    primary_fair = fairness[fairness["Model"] == primary_model].copy()

    primary_overall = overall[overall["Model"] == primary_model].copy()

    if primary_overall.empty:
        raise ValueError(f"No overall performance results found for {primary_model}.")

    #Building the protected attribute sections
    attribute_blocks = []

    for _, row in primary_fair.iterrows():

        attr = row["Protected_Attribute"]

        attribute_label = ATTR_LABEL.get(attr, attr.replace("_", " ").title())

        gdf = group_frames.get(attr)
        groups = []
        reference_group = "N/A"
        reference_rate = None

        if gdf is not None and not gdf.empty:
            gdf = gdf[gdf["Model"] == primary_model].copy()

            if not gdf.empty and "selection_rate" in gdf.columns:
                group_col = attr if attr in gdf.columns else None

                if group_col is not None:
                    rates = pd.to_numeric(gdf["selection_rate"], errors="coerce")

                    if rates.notna().any():

                        reference_index = rates.idxmax()
                        reference_row = gdf.loc[reference_index]

                        reference_group = reference_row[group_col]
                        reference_rate = rates.loc[reference_index]

                        for _, group in gdf.iterrows():

                            selection_rate = group.get("selection_rate")
                            tpr = group.get("true_positive_rate")
                            fnr = group.get("false_negative_rate")
                            accuracy = group.get("accuracy")

                            ratio = None

                            if (reference_rate is not None
                                and pd.notna(reference_rate)
                                and reference_rate != 0
                                and pd.notna(selection_rate)):

                                ratio = selection_rate / reference_rate

                            def percentage(value):
                                if value is None or pd.isna(value):
                                    return None
                                return round(float(value) * 100, 2)

                            groups.append({
                                "name": str(group[group_col]),
                                "is_reference": (group[group_col] == reference_group),
                                "count": (
                                    int(group["count"])
                                    if "count" in group.index
                                       and pd.notna(group["count"])
                                    else None),
                                "selection_rate_pct": percentage(selection_rate),
                                "ratio_to_reference": (round(ratio, 2)
                                                       if ratio is not None
                                                       else None),
                                "tpr_pct": percentage(tpr),
                                "fnr_pct": percentage(fnr),
                                "accuracy_pct": percentage(accuracy)})

        #Fairness metric statuses
        metrics = []

        for metric in METRIC_LABEL:
            raw_value = row.get(metric)

            value = (float(raw_value)
                     if raw_value is not None and pd.notna(raw_value)
                     else None)

            status, symbol = status_for(metric, value, thresholds)

            metrics.append({
                "key": metric,
                "label": METRIC_LABEL[metric],
                "fairlearn_call": METRIC_CALL[metric],
                "value": round(value, 3) if value is not None else None,
                "status": status,
                "symbol": symbol})

        attr_status = worst_status([metric["status"] for metric in metrics])

        attribute_blocks.append({
            "key": attr,
            "label": attribute_label,
            "reference_group": str(reference_group),
            "reference_rate_pct": (
                round(reference_rate * 100, 1)
                if reference_rate is not None
                and pd.notna(reference_rate)
                else None),
            "n_groups": len(groups),
            "status": attr_status,
            "metrics": metrics,
            "groups": groups})

    # Overall fairness assessment
    failing_attrs = [attr["label"]
                     for attr in attribute_blocks
                     if attr["status"] == "fail"]

    warning_attrs = [attr["label"]
                     for attr in attribute_blocks
                     if attr["status"] == "warning"]

    overall_status = worst_status([attr["status"] for attr in attribute_blocks])


    #Overall model performance
    ov = primary_overall.iloc[0].to_dict()

    def overall_percentage(key):
        value = ov.get(key)

        if value is None or pd.isna(value):
            return None

        return round(float(value) * 100, 2)

    performance = {
        "accuracy": overall_percentage("accuracy"),
        "selection_rate": overall_percentage("selection_rate"),
        "tpr": overall_percentage("true_positive_rate"),
        "fnr": overall_percentage("false_negative_rate")}

    #Model metadata
    model_metadata = {}

    if model_metadata_path is not None:
        model_metadata_path = Path(model_metadata_path)

        if model_metadata_path.exists():
            with open(model_metadata_path, "r", encoding="utf-8") as file:
                all_model_metadata = json.load(file)

            if not isinstance(all_model_metadata, dict):
                raise ValueError("Model metadata JSON must contain an object.")

            #Selecting metadata belonging to the current model
            model_metadata = all_model_metadata.get(primary_model, {})

            if not isinstance(model_metadata, dict):
                raise ValueError(f"Metadata for {primary_model!r} must be a JSON object.")

    #Assemble final report context
    report_metadata = {
        "report_id": metadata.get("report_id", "ABC-XXXX-XXXX"),
        "audit_period": metadata.get("audit_period", "Not specified"),
        "auditors": ", ".join(metadata.get("auditors", [])),
        "organization": metadata.get("organization", "Not specified"),
        "report_classification": metadata.get("report_classification", "Internal, confidential")}

    context = {
        **report_metadata,

        "generated": (generated_override or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")),

        "model": {
            "name": model_metadata.get("name", primary_model),
            "version": model_metadata.get("version", "Not specified"),
            "architecture": model_metadata.get("architecture", primary_model),
            "framework": model_metadata.get("framework", "Not specified"),
            "task": metadata.get("task", "Not specified"),
            "owner": metadata.get("report_owner", model_metadata.get("owner", "Not specified")),
            "lifecycle": model_metadata.get("lifecycle", "Not specified"),},
        "favorable_outcome": metadata.get("favorable_outcome", "Not specified"),
        "report_prefix": metadata.get("report_prefix", "ABC"),
        "report_owner": metadata.get("report_owner", "Not specified"),
        "report_classification": metadata.get("report_classification", "Internal, confidential"),
        "dataset": metadata.get("dataset",
            {"name": "Not specified",
             "records": "N/A",
             "target": "Not specified"}),

        "overall_status": overall_status,
        "failing_attributes": failing_attrs,
        "warning_attributes": warning_attrs,
        "attribute_blocks": attribute_blocks,
        "performance": performance,
        "all_models": sorted(available_models),
        "primary_model": primary_model,
    }

    return context
