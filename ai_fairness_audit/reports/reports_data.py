"""
report_data.py

Loads the CSV outputs of evaluator.py and builds the context dict
for the Jinja2 report template. Applies the pass/warn/fail thresholds
from the sample audit report card.
"""

import os
import json
import pandas as pd

# ---------------------------------------------------------------------------
# Thresholds (from sample_report.pdf, Section 3 "Metric definitions")
# Each entry: pass_max, warn_max  (for "lower is better" metrics)
# For DIR (higher is better): pass_min, warn_min
# ---------------------------------------------------------------------------
THRESHOLDS = {
    "Demographic_Parity_Ratio":        {"pass_min": 0.80, "warn_min": 0.70},   # DIR
    "Demographic_Parity_Difference":   {"pass_max": 0.10, "warn_max": 0.20},   # DPD
    "Equal_Opportunity_Difference":    {"pass_max": 0.05, "warn_max": 0.10},   # ~FNR gap proxy
    "Equalized_Odds_Difference":       {"pass_max": 0.10, "warn_max": 0.20},
    # group-level metrics use these:
    "selection_rate":                  None,
    "true_positive_rate":              None,
    "false_negative_rate":             None,
    "accuracy":                        None,
}

# Human-readable display names
ATTR_LABEL = {
    "gender":          "Gender",
    "state":           "State",
    "income_quartile": "Socioeconomic status",
    "age":             "Age at application",
}

METRIC_LABEL = {
    "Demographic_Parity_Ratio":       "Disparate impact ratio",
    "Demographic_Parity_Difference":  "Demographic parity difference",
    "Equal_Opportunity_Difference":   "Equal opportunity difference",
    "Equalized_Odds_Difference":      "Equalized odds difference",
}

METRIC_CALL = {
    "Demographic_Parity_Ratio":      "demographic_parity_ratio",
    "Demographic_Parity_Difference": "demographic_parity_difference",
    "Equal_Opportunity_Difference":  "equal_opportunity_difference",
    "Equalized_Odds_Difference":     "equalized_odds_difference",
}


def status_for(metric_name, value):
    """Return ('pass'|'warning'|'fail', symbol) for a scalar metric."""
    if value is None or pd.isna(value):
        return "warning", "!"
    t = THRESHOLDS.get(metric_name)
    if t is None:
        return "pass", "OK"
    if "pass_max" in t:
        if value <= t["pass_max"]:
            return "pass", "Pass"
        if value <= t["warn_max"]:
            return "warning", "Warning"
        return "fail", "Fail"
    # DIR-style: higher is better
    if value >= t["pass_min"]:
        return "pass", "Pass"
    if value >= t["warn_min"]:
        return "warning", "Warning"
    return "fail", "Fail"


def worst_status(statuses):
    """Combine per-metric statuses into an attribute-level status."""
    order = {"pass": 0, "warning": 1, "fail": 2}
    return max(statuses, key=lambda s: order[s]) if statuses else "warning"


def load_report_context(
    results_dir: str = "fairness_results",
    model_dir: str = "models",
    model_metadata_path: str = "models/model_metadata.json",
    audit_period: str = "N/A",
    report_id: str = "BAA-2026-XXX",
    target_model: str | None = None,
    generated_override: str | None = None,
    auditors: str = "",
    organization: str = "",
) -> dict:
    # ---- Fairness metrics (one row per model × attribute) -----------------
    fairness = pd.read_csv(os.path.join(results_dir, "fairness_metrics.csv"))

    # ---- Overall performance (one row per model × attribute) --------------
    overall = pd.read_csv(os.path.join(results_dir, "overall_performance_metrics.csv"))

    # ---- Group-level metrics per attribute --------------------------------
    group_frames = {}
    for attr in ATTR_LABEL.keys():
        path = os.path.join(results_dir, f"{attr}_group_metrics.csv")
        if os.path.exists(path):
            group_frames[attr] = pd.read_csv(path)

    # ---- Choose the "primary" model for this report ----------------------
    available_models = fairness["Model"].unique().tolist()

    if target_model is not None:
        if target_model not in available_models:
            raise ValueError(
                f"target_model={target_model!r} not found in fairness_metrics.csv. "
                f"Available: {available_models}"
            )
        primary_model = target_model
    else:
        # Fallback: pick the highest-risk model (previous behaviour)
        primary_model = None
        worst = -1
        order = {"pass": 0, "warning": 1, "fail": 2}
        for model, sub in fairness.groupby("Model"):
            model_statuses = []
            for metric in ["Demographic_Parity_Ratio",
                           "Demographic_Parity_Difference",
                           "Equal_Opportunity_Difference",
                           "Equalized_Odds_Difference"]:
                s, _ = status_for(metric, sub[metric].min())
                model_statuses.append(s)
            score = order[worst_status(model_statuses)]
            if score > worst:
                worst, primary_model = score, model

    # ---- Slice to the chosen model ---------------------------------------
    primary_fair    = fairness[fairness["Model"] == primary_model].copy()
    primary_overall = overall[overall["Model"] == primary_model].copy()

    # ---- Build per-attribute blocks --------------------------------------
    attribute_blocks = []
    for _, row in primary_fair.iterrows():
        attr = row["Protected_Attribute"]
        gdf = group_frames.get(attr)
        if gdf is not None:
            gdf = gdf[gdf["Model"] == primary_model].copy()
            # The first column of the group CSV is the attribute value
            group_col = gdf.columns[0]
            reference_row = gdf.loc[gdf["selection_rate"].idxmax()]
            reference_group = reference_row[group_col]
            reference_rate = reference_row["selection_rate"]

            groups = []
            for _, g in gdf.iterrows():
                ratio = (g["selection_rate"] / reference_rate
                         if reference_rate else None)
                groups.append({
                    "name": str(g[group_col]),
                    "is_reference": g[group_col] == reference_group,
                    "n": int(g.get("count", 0)) if "count" in g else None,
                    "selection_rate_pct": round(g["selection_rate"] * 100, 1),
                    "ratio_to_reference": round(ratio, 2) if ratio is not None else None,
                    "tpr_pct": round(g["true_positive_rate"] * 100, 1),
                    "fnr_pct": round(g["false_negative_rate"] * 100, 1),
                    "accuracy_pct": round(g["accuracy"] * 100, 1),
                })
        else:
            reference_group, groups = "N/A", []

        metrics = []
        for metric in ["Demographic_Parity_Ratio",
                       "Demographic_Parity_Difference",
                       "Equal_Opportunity_Difference",
                       "Equalized_Odds_Difference"]:
            val = float(row[metric])
            st, sym = status_for(metric, val)
            metrics.append({
                "key": metric,
                "label": METRIC_LABEL[metric],
                "fairlearn_call": METRIC_CALL[metric],
                "value": round(val, 3),
                "status": st,
                "symbol": sym,
            })
        attr_status = worst_status([m["status"] for m in metrics])

        attribute_blocks.append({
            "key": attr,
            "label": ATTR_LABEL[attr],
            "reference_group": str(reference_group),
            "reference_rate_pct": round(reference_rate * 100, 1) if reference_rate else None,
            "n_groups": len(groups),
            "status": attr_status,
            "metrics": metrics,
            "groups": groups,
        })

    # ---- Overall compliance roll-up --------------------------------------
    failing_attrs = [a["label"] for a in attribute_blocks if a["status"] == "fail"]
    warning_attrs = [a["label"] for a in attribute_blocks if a["status"] == "warning"]
    overall_status = "fail" if failing_attrs else ("warning" if warning_attrs else "pass")

    # ---- Overall model performance (from overall_performance_metrics.csv)
    ov = primary_overall.iloc[0].to_dict()
    performance = {
        "accuracy": round(float(ov.get("accuracy", 0)) * 100, 1),
        "selection_rate": round(float(ov.get("selection_rate", 0)) * 100, 1),
        "tpr": round(float(ov.get("true_positive_rate", 0)) * 100, 1),
        "fnr": round(float(ov.get("false_negative_rate", 0)) * 100, 1),
    }

    # ---- Model metadata (optional JSON file written by the training step)
    meta = {}
    if os.path.exists(model_metadata_path):
        with open(model_metadata_path) as f:
            meta = json.load(f)

    context = {
        "report_id": report_id,
        "audit_period": audit_period,
        "generated": generated_override
                     or pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "auditors": auditors,
        "organization": organization,
        "model": {
            "name": meta.get("name", primary_model),
            "version": meta.get("version", "1.0.0"),
            "architecture": meta.get("architecture", primary_model),
            "framework": meta.get("framework", "scikit-learn / XGBoost"),
            "task": "Binary classification: admit / do not admit",
            "owner": meta.get("owner", "Admissions Analytics"),
            "lifecycle": "Pre-deployment validation",
        },
        "dataset": meta.get("dataset", {
            "name": "College Admissions (cleaned)",
            "records": meta.get("n_records", "N/A"),
            "target": "admitted (1) / not admitted (0)",
        }),
        "overall_status": overall_status,
        "failing_attributes": failing_attrs,
        "warning_attributes": warning_attrs,
        "attribute_blocks": attribute_blocks,
        "performance": performance,
        "all_models": sorted(fairness["Model"].unique().tolist()),
        "primary_model": primary_model,
    }
    return context