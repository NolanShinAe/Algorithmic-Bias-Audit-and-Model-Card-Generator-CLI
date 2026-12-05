"""
Render the fairness audit PDF from evaluator.py CSV outputs.

Pipeline:
  1. Load CSVs produced by evaluator.py.
  2. Classify every metric into pass / warning / fail using the thresholds
     defined in the sample report (DIR, DPD, FPR gap, FNR gap).
  3. Build the Jinja2 context, render HTML, convert to PDF via xhtml2pdf.

Usage:
    python render_report.py \
        --results fairness_results \
        --out output/BAA-report.pdf \
        --report-id BAA-2026-014 \
        --model-name AdmitRank --model-version 2.1.0
"""

import argparse
import datetime as dt
import os

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape
from xhtml2pdf import pisa


# ---------------------------------------------------------------------------
# 1. Threshold table (mirrors sample_report.pdf p.5)
# ---------------------------------------------------------------------------
# Each entry: (pass_bound, warning_bound, direction)
#   direction = "min" means higher is better (pass if value >= pass_bound)
#   direction = "max" means lower is better (pass if value <= pass_bound)
THRESHOLDS = {
    "Demographic_Parity_Ratio":      {"pass": 0.80, "warn": 0.70, "direction": "min"},
    "Demographic_Parity_Difference": {"pass": 0.10, "warn": 0.20, "direction": "max"},
    "False_Positive_Rate_Gap":       {"pass": 0.05, "warn": 0.10, "direction": "max"},
    "False_Negative_Rate_Gap":       {"pass": 0.05, "warn": 0.10, "direction": "max"},
    "Equal_Opportunity_Difference":  {"pass": 0.10, "warn": 0.20, "direction": "max"},
    "Equalized_Odds_Difference":     {"pass": 0.10, "warn": 0.20, "direction": "max"},
}


def classify(metric_name: str, value: float) -> str:
    """Return 'pass' | 'warning' | 'fail' for a metric value."""
    if pd.isna(value):
        return "warning"          # insufficient data -> treat conservatively
    cfg = THRESHOLDS.get(metric_name)
    if cfg is None:
        return "pass"
    if cfg["direction"] == "min":
        if value >= cfg["pass"]:
            return "pass"
        if value >= cfg["warn"]:
            return "warning"
        return "fail"
    else:  # "max"
        if value <= cfg["pass"]:
            return "pass"
        if value <= cfg["warn"]:
            return "warning"
        return "fail"


STATUS_GLYPH = {"pass": "✓ Pass", "warning": "! Warning", "fail": "✗ Fail"}


# ---------------------------------------------------------------------------
# 2. Data loading helpers
# ---------------------------------------------------------------------------
# Mapping from CSV attribute key to the human-readable label used in the PDF.
ATTRIBUTE_LABELS = {
    "gender": "Gender",
    "state": "State / region",
    "income_quartile": "Socioeconomic status",
    "age": "Age at application",
}

# Reference-group label per attribute (highest selection rate = baseline).
# The sample report names the reference explicitly; we derive the label from
# the group with the max selection rate in the group-level CSV.
METRIC_COLUMNS = [
    ("Demographic_Parity_Ratio",      "Disparate impact ratio", "DIR"),
    ("Demographic_Parity_Difference", "Demographic parity difference", "DPD"),
    ("False_Positive_Rate_Gap",       "False positive rate disparity", "FPR gap"),
    ("False_Negative_Rate_Gap",       "False negative rate disparity", "FNR gap"),
]


def load_fairness(results_dir: str) -> pd.DataFrame:
    """fairness_metrics.csv: one row per (Model, Protected_Attribute)."""
    return pd.read_csv(os.path.join(results_dir, "fairness_metrics.csv"))


def load_overall(results_dir: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(results_dir, "overall_performance_metrics.csv"))


def load_group(results_dir: str, attribute: str) -> pd.DataFrame:
    path = os.path.join(results_dir, f"{attribute}_group_metrics.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    # evaluator.py sets group_df.index.name = attribute before reset_index()
    # so the first column is the attribute name; normalise to "Group".
    if attribute in df.columns:
        df = df.rename(columns={attribute: "Group"})
    elif df.columns[0] not in ("Group", "Model"):
        df = df.rename(columns={df.columns[0]: "Group"})
    return df


# ---------------------------------------------------------------------------
# 3. Build the report context
# ---------------------------------------------------------------------------
def build_context(results_dir: str, meta: dict) -> dict:
    fairness = load_fairness(results_dir)
    overall = load_overall(results_dir)

    # The report is written for a *single* chosen model. Pick the model with
    # the best overall accuracy from overall_performance_metrics.csv unless
    # overridden.
    primary_model = meta.get("model_name")
    if primary_model and primary_model in fairness["Model"].unique():
        model_key = primary_model
    else:
        # fall back: choose the model with highest mean accuracy
        acc_col = [c for c in overall.columns if c.lower() == "accuracy"][0]
        model_key = (
            overall.groupby("Model")[acc_col].mean().idxmax()
        )

    fair_m = fairness[fairness["Model"] == model_key].copy()
    overall_m = overall[overall["Model"] == model_key].copy()

    # Classify each metric per attribute and track worst-case attribute status
    attribute_rows = []
    for _, row in fair_m.iterrows():
        attr = row["Protected_Attribute"]
        metric_states = {}
        for col, _, _ in METRIC_COLUMNS:
            metric_states[col] = classify(col, row.get(col))
        worst = (
            "fail" if "fail" in metric_states.values()
            else "warning" if "warning" in metric_states.values()
            else "pass"
        )
        attribute_rows.append({
            "key": attr,
            "label": ATTRIBUTE_LABELS.get(attr, attr.title()),
            "metrics": [
                {
                    "column": col,
                    "label": label,
                    "short": short,
                    "value": row.get(col),
                    "state": metric_states[col],
                    "glyph": STATUS_GLYPH[metric_states[col]],
                    "formatted": _fmt(row.get(col)),
                }
                for col, label, short in METRIC_COLUMNS
            ],
            "status": worst,
            "status_glyph": STATUS_GLYPH[worst],
        })

    # Overall compliance = worst of all attributes (any fail -> fail)
    all_states = [r["status"] for r in attribute_rows]
    overall_status = (
        "fail" if "fail" in all_states
        else "warning" if "warning" in all_states
        else "pass"
    )
    overall_status_glyph = STATUS_GLYPH[overall_status]

    # Counts for the executive summary chips
    n_pass = sum(1 for r in attribute_rows for m in r["metrics"] if m["state"] == "pass")
    n_warn = sum(1 for r in attribute_rows for m in r["metrics"] if m["state"] == "warning")
    n_fail = sum(1 for r in attribute_rows for m in r["metrics"] if m["state"] == "fail")

    # Group-level detail for each attribute
    group_tables = {}
    for r in attribute_rows:
        g = load_group(results_dir, r["key"])
        if g.empty:
            continue
        # Filter to the primary model
        if "Model" in g.columns:
            g = g[g["Model"] == model_key]
        # Derive reference group = row with the highest selection rate
        sel_col = next((c for c in g.columns if "selection" in c.lower()), None)
        if sel_col:
            ref_idx = g[sel_col].idxmax()
            ref_group = g.loc[ref_idx, "Group"]
            g["ratio_to_ref"] = g[sel_col] / g.loc[ref_idx, sel_col]
        else:
            ref_group = g["Group"].iloc[0]
            g["ratio_to_ref"] = 1.0
        group_tables[r["key"]] = {
            "reference_group": ref_group,
            "reference_rate": (
                float(g.loc[g["Group"] == ref_group, sel_col].iloc[0]) if sel_col else None
            ),
            "rows": g.to_dict(orient="records"),
            "columns": list(g.columns),
        }

    # Headline "key points" — find worst DIR and worst FNR gap among failing attrs
    key_points = _headline_points(attribute_rows, group_tables)

    return {
        "meta": {
            **meta,
            "generated": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        },
        "primary_model": model_key,
        "overall_status": overall_status,
        "overall_status_glyph": overall_status_glyph,
        "n_pass": n_pass, "n_warn": n_warn, "n_fail": n_fail,
        "n_checks": n_pass + n_warn + n_fail,
        "attribute_rows": attribute_rows,
        "overall_metrics": overall_m.to_dict(orient="records"),
        "group_tables": group_tables,
        "key_points": key_points,
        "thresholds": THRESHOLDS,
        "status_glyph": STATUS_GLYPH,
    }


def _fmt(v):
    if pd.isna(v):
        return "n/a"
    return f"{v:.3f}"


def _headline_points(attribute_rows, group_tables):
    """Recreate the 'Key points for decision-makers' bullet list."""
    points = []
    for r in attribute_rows:
        dir_metric = next(m for m in r["metrics"] if m["short"] == "DIR")
        fnr_metric = next(m for m in r["metrics"] if m["short"] == "FNR gap")
        if dir_metric["state"] == "fail":
            gt = group_tables.get(r["key"], {})
            ref = gt.get("reference_group", "reference")
            # lowest selection-rate group
            lowest = None
            if gt.get("rows"):
                sel_col = next((c for c in gt["columns"] if "selection" in c.lower()), None)
                if sel_col:
                    lowest = min(gt["rows"], key=lambda x: x[sel_col])
            if lowest:
                points.append(
                    f"{lowest['Group']} applicants are selected at "
                    f"{dir_metric['value']:.2f} times the rate of the "
                    f"{ref} reference group."
                )
        if fnr_metric["state"] in ("fail", "warning"):
            points.append(
                f"Qualified applicants in {r['label']} show a false-negative "
                f"gap of {fnr_metric['value']*100:.0f} points vs. the reference group."
            )
    if not points:
        points.append("All audited attributes fall within tolerance.")
    return points


# ---------------------------------------------------------------------------
# 4. Render
# ---------------------------------------------------------------------------
def render(context: dict, template_dir: str, out_path: str):
    env = Environment(
        loader=FileSystemLoader(template_dir),
        autoescape=select_autoescape(["html", "xml"]),
    )
    # expose status glyphs to template
    env.globals["glyph"] = STATUS_GLYPH
    template = env.get_template("report.html.j2")
    html = template.render(**context)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as fh:
        pisa.CreatePDF(src=html, dest=fh, encoding="utf-8")
    print(f"Wrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="fairness_results")
    ap.add_argument("--out", default="output/BAA-report.pdf")
    ap.add_argument("--template-dir", default="templates")
    ap.add_argument("--report-id", default="BAA-2026-014")
    ap.add_argument("--model-name", default=None,
                    help="Model key in fairness_metrics.csv. Default: best accuracy.")
    ap.add_argument("--model-version", default="2.1.0")
    ap.add_argument("--organization", default="Example University (ILLUSTRATIVE DATA)")
    ap.add_argument("--dataset-name", default="Elite College Admissions Dataset")
    ap.add_argument("--auditor", default="Independent AI Governance Team")
    args = ap.parse_args()

    meta = {
        "report_id": args.report_id,
        "model_name": args.model_name,
        "model_version": args.model_version,
        "organization": args.organization,
        "dataset_name": args.dataset_name,
        "auditor": args.auditor,
    }
    ctx = build_context(args.results, meta)
    render(ctx, args.template_dir, args.out)


if __name__ == "__main__":
    main()