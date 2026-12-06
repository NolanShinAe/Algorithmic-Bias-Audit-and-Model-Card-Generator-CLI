
import argparse
import json
from pathlib import Path
from datetime import datetime

from jinja2 import Environment, FileSystemLoader
from xhtml2pdf import pisa

# If using the package structure:
from ai_fairness_audit.reports.reports_data import load_report_context


DEFAULT_MODELS = [
    "LogisticRegression",
    "RandomForest",
    "XGBoost",
]

DEFAULT_METADATA = {
    "report_prefix": "BAA",
    "audit_period": "Not specified",
    "auditors": ["Cam Underwood"],
    "organization": "American University",
    "report_owner": "Admissions Analytics",
}


def load_metadata(metadata_path=None, metadata_overrides=None):
    """
    Load report metadata from a JSON file and apply any
    metadata overrides supplied by the caller.
    """
    metadata = DEFAULT_METADATA.copy()

    if metadata_path:
        metadata_path = Path(metadata_path)

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {metadata_path}"
            )

        with open(metadata_path, "r", encoding="utf-8") as file:
            file_metadata = json.load(file)

        if not isinstance(file_metadata, dict):
            raise ValueError("Report metadata must be a JSON object.")

        metadata.update(file_metadata)

    if metadata_overrides:
        metadata.update(metadata_overrides)

    return metadata


def generate_pdf(html_content, output_path):
    """Convert rendered HTML into a PDF file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "wb") as pdf_file:
        result = pisa.CreatePDF(
            html_content,
            dest=pdf_file
        )

    if result.err:
        raise RuntimeError(
            f"PDF generation failed for {output_path}"
        )

    return output_path


def run_reports(
    results_dir="fairness_results",
    metadata_path="config/report_metadata.json",
    output_dir="reports",
    models=None,
    metadata_overrides=None,
    template_path=None,
    thresholds_path="config/thresholds.json",
    model_metadata_path="models/model_metadata.json",
):
    """
    Generate one PDF fairness report per selected model.

    Parameters
    ----------
    results_dir : str or Path
        Directory containing evaluator CSV outputs.

    metadata_path : str or Path, optional
        JSON file containing report metadata.

    output_dir : str or Path
        Directory where generated PDFs will be saved.

    models : list[str], optional
        Models to include. Defaults to DEFAULT_MODELS.

    metadata_overrides : dict, optional
        Metadata values that override JSON configuration.

    template_path : str or Path, optional
        Location of the Jinja2 HTML template.

    thresholds_path : str or Path, optional
        JSON file containing fairness thresholds.

    model_metadata_path : str or Path, optional
        JSON file containing model information.

    Returns
    -------
    list[Path]
        Paths to the generated PDF reports.
    """

    results_dir = Path(results_dir)
    output_dir = Path(output_dir)

    if not results_dir.exists():
        raise FileNotFoundError(
            f"Results directory not found: {results_dir}"
        )

    if not results_dir.is_dir():
        raise NotADirectoryError(
            f"Results path is not a directory: {results_dir}"
        )

    models = DEFAULT_MODELS if models is None else models

    if not models:
        raise ValueError("At least one model must be specified.")

    if template_path is None:
        template_path = (
            Path(__file__).parent / "report_template.html.j2"
        )
    else:
        template_path = Path(template_path)

    if not template_path.exists():
        raise FileNotFoundError(
            f"Report template not found: {template_path}"
        )

    metadata = load_metadata(
        metadata_path=metadata_path,
        metadata_overrides=metadata_overrides,
    )

    environment = Environment(
        loader=FileSystemLoader(str(template_path.parent))
    )

    template = environment.get_template(template_path.name)

    output_dir.mkdir(parents=True, exist_ok=True)

    generated_reports = []

    for model_name in models:

        report_context = load_report_context(
            results_dir=results_dir,
            target_model=model_name,
            metadata=metadata,
            thresholds_path=thresholds_path,
            model_metadata_path=model_metadata_path,
        )

        report_context["report_date"] = datetime.now().strftime(
            "%Y-%m-%d"
        )

        html_content = template.render(**report_context)

        report_prefix = metadata.get("report_prefix", "BAA")

        output_path = (
            output_dir /
            f"{report_prefix}-{model_name}-fairness-report.pdf"
        )

        generated_path = generate_pdf(
            html_content,
            output_path
        )

        generated_reports.append(generated_path)

        print(f"Generated report: {generated_path}")

    return generated_reports



def main():
    parser = argparse.ArgumentParser(
        description="Generate PDF fairness assessment reports."
    )

    parser.add_argument(
        "--results-dir",
        default="fairness_results",
        help="Directory containing fairness evaluation CSV files."
    )

    parser.add_argument(
        "--metadata",
        default="config/report_metadata.json",
        help="Path to the report metadata JSON."
    )

    parser.add_argument(
        "--thresholds",
        default="config/thresholds.json",
        help="Path to the fairness thresholds JSON."
    )

    parser.add_argument(
        "--model-metadata",
        default="models/model_metadata.json",
        help="Path to the model metadata JSON."
    )

    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Directory where PDF reports will be saved."
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Models to generate reports for."
    )

    parser.add_argument(
        "--template",
        default=None,
        help="Optional path to a custom Jinja2 HTML template."
    )

    args = parser.parse_args()

    run_reports(
        results_dir=args.results_dir,
        metadata_path=args.metadata,
        thresholds_path=args.thresholds,
        model_metadata_path=args.model_metadata,
        output_dir=args.output_dir,
        models=args.models,
        template_path=args.template,
    )


if __name__ == "__main__":
    main()
