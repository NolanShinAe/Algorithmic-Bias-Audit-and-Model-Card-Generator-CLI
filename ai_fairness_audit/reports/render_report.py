"""
Report generator for CLI.
User can use their own fairness thresholds in a JSON file.
"""

import json
import pandas as pd

from pathlib import Path
from datetime import datetime
from jinja2 import Environment, FileSystemLoader, select_autoescape
from xhtml2pdf import pisa
from ai_fairness_audit.reports.reports_data import load_report_context




DEFAULT_TEMPLATE = Path(__file__).with_name("report_template.html.j2")

DEFAULT_METADATA = {
    "report_prefix": "ABC",
    "audit_period": "Not specified",
    "auditors": [],
    "organization": "Not specified",
    "report_owner": "Not specified",
}

#Loads optional report metadata from a JSON file and metadata overrides from user
def load_metadata(metadata_path=None, metadata_overrides=None):

    metadata = DEFAULT_METADATA.copy()

    if metadata_path is not None:
        metadata_path = Path(metadata_path)

        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        with open(metadata_path, "r", encoding="utf-8") as file:
            custom_metadata = json.load(file)
        if not isinstance(custom_metadata, dict):
            raise ValueError("Report metadata must be a JSON object.")

        metadata.update(custom_metadata)

    if metadata_overrides:
        metadata.update(metadata_overrides)

    return metadata

def discover_models(results_dir):
    """
    Discover model names from fairness_metrics.csv.

    This allows users to generate reports for models
    other than the models used in this project.
    """

    fairness_path = Path(results_dir) / "fairness_metrics.csv"

    if not fairness_path.exists():
        raise FileNotFoundError(
            f"Fairness metrics file not found: {fairness_path}"
        )

    fairness_df = pd.read_csv(fairness_path)

    if "Model" not in fairness_df.columns:
        raise ValueError(
            "fairness_metrics.csv must contain a 'Model' column."
        )

    models = (
        fairness_df["Model"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    if not models:
        raise ValueError(
            "No model names were found in fairness_metrics.csv."
        )

    return models



#Converting rendered HTML into a PDF
def generate_pdf(html_content, output_path):

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "wb") as pdf_file:
        result = pisa.CreatePDF(
            src=html_content,
            dest=pdf_file,
            encoding="utf-8")

    if result.err:
        raise RuntimeError(f"PDF generation failed for {output_path}")

    return output_path



#Generates one PDF report per model
def run_reports(
    results_dir="fairness_results",
    metadata_path=None,
    output_dir="reports",
    models=None,
    metadata_overrides=None,
    template_path=None,
    thresholds_path=None,
    model_metadata_path=None,):

    results_dir = Path(results_dir)
    output_dir = Path(output_dir)

    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")
    if not results_dir.is_dir():
        raise NotADirectoryError(f"Results path is not a directory: {results_dir}")

    if models is None:
        models = discover_models(results_dir)

    if isinstance(models, str):
        models = [models]

    if not models:
        raise ValueError("At least one model must be specified.")

    template_path = (
        Path(template_path)
        if template_path is not None
        else DEFAULT_TEMPLATE
    )

    if not template_path.exists():
        raise FileNotFoundError(f"Report template not found: {template_path}")

    metadata = load_metadata(metadata_path=metadata_path, metadata_overrides=metadata_overrides,)

    environment = Environment(
        loader=FileSystemLoader(str(template_path.parent)),
        autoescape = select_autoescape(
            enabled_extensions=("html", "htm", "j2")))

    template = environment.get_template(template_path.name)
    output_dir.mkdir(parents=True, exist_ok=True)

    generated_reports = []


    for model_name in models:

        print(f"Generating report for {model_name}...")

        report_context = load_report_context(
            results_dir=results_dir,
            target_model=model_name,
            metadata=metadata,
            thresholds_path=thresholds_path,
            model_metadata_path=model_metadata_path,)

        report_context["report_date"] = datetime.now().strftime("%Y-%m-%d")
        html_content = template.render(**report_context)

        report_prefix = metadata.get("report_prefix", "ABC")
        output_path = (output_dir / f"{report_prefix}-{model_name}-fairness-report.pdf")

        generated_path = generate_pdf(html_content, output_path)
        generated_reports.append(generated_path)

        print(f"Report saved: {generated_path}\n\n\n")

    return generated_reports
