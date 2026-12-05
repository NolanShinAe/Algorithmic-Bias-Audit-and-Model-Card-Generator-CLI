#!/usr/bin/env python3
"""
Algorithmic Bias Audit & Model Card Generator CLI

A command-line tool to evaluate machine learning models for demographic bias
and generate standardized model cards/reports.
"""

import sys
import logging
from pathlib import Path
from typing import Tuple

import click

# Configure basic logging for professional output
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


# ==========================================
# Core Logic Stubs (To be implemented)
# ==========================================

def load_data(data_path: Path) -> dict:
    """
    Stub: Loads the dataset into memory (e.g., using pandas or polars).
    In a real implementation, this would return a DataFrame.
    """
    logger.info(f"Reading CSV data from {data_path}...")
    # Simulate loading data
    return {"rows": 1000, "columns": ["par_income_bin", "gender", "admission_status"]}


def run_bias_audit(data: dict, model_name: str, sensitive_features: Tuple[str, ...]) -> dict:
    """
    Stub: Executes the bias audit algorithms (e.g., demographic parity, equalized odds).
    """
    logger.info(f"Auditing model '{model_name}' across features: {', '.join(sensitive_features)}")
    # Simulate audit results
    return {
        "model": model_name,
        "features_audited": list(sensitive_features),
        "metrics": {
            "demographic_parity_diff": 0.12,
            "equalized_odds_diff": 0.08
        },
        "status": "completed"
    }


# Add this import at the top of your file
from fpdf import FPDF


def generate_report(audit_results: dict, output_format: str, output_path: Path) -> None:
    """
    Renders the audit results into the specified format (HTML or PDF).
    """
    logger.info(f"Rendering {output_format.upper()} report...")

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_format == 'html':
        # --- HTML Generation ---
        # Create a list of features for the HTML
        features_list = "".join([f"<li>{feature}</li>" for feature in audit_results['features_audited']])

        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <title>Bias Audit Report: {audit_results['model']}</title>
            <style>
                body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 40px; color: #333; }}
                h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
                h2 {{ color: #2980b9; margin-top: 30px; }}
                .card {{ background: #f9f9f9; border-left: 5px solid #3498db; padding: 15px; margin: 15px 0; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }}
                .metric-value {{ font-weight: bold; font-size: 1.2em; color: #2c3e50; }}
                ul {{ list-style-type: square; }}
            </style>
        </head>
        <body>
            <h1>Algorithmic Bias Audit Report</h1>
            <p><strong>Model Evaluated:</strong> {audit_results['model']}</p>
            <p><strong>Status:</strong> {audit_results['status'].upper()}</p>

            <h2>Sensitive Features Audited</h2>
            <ul>{features_list}</ul>

            <h2>Bias Metrics</h2>
            <div class="card">
                <p>Demographic Parity Difference</p>
                <p class="metric-value">{audit_results['metrics']['demographic_parity_diff']}</p>
            </div>
            <div class="card">
                <p>Equalized Odds Difference</p>
                <p class="metric-value">{audit_results['metrics']['equalized_odds_diff']}</p>
            </div>
        </body>
        </html>
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

    elif output_format == 'pdf':
        # --- PDF Generation using fpdf2 ---
        class AuditPDF(FPDF):
            def header(self):
                self.set_font('Arial', 'B', 15)
                self.cell(0, 10, 'Algorithmic Bias Audit Report', 0, 1, 'C')
                self.ln(5)

        pdf = AuditPDF()
        pdf.add_page()

        # Model Info
        pdf.set_font("Arial", size=12)
        pdf.cell(0, 10, f"Model: {audit_results['model']}", ln=True)
        pdf.cell(0, 10, f"Status: {audit_results['status'].upper()}", ln=True)
        pdf.ln(10)

        # Features
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 10, "Sensitive Features Audited:", ln=True)
        pdf.set_font("Arial", size=11)
        for feature in audit_results['features_audited']:
            pdf.cell(10, 8, "-", ln=0)  # Bullet point
            pdf.cell(0, 8, feature, ln=True)
        pdf.ln(10)

        # Metrics
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 10, "Bias Metrics:", ln=True)
        pdf.set_font("Arial", size=11)

        for metric_name, value in audit_results['metrics'].items():
            # Format the metric name nicely (replace underscores with spaces)
            formatted_name = metric_name.replace('_', ' ').title()
            pdf.cell(0, 10, f"{formatted_name}: {value}", ln=True)

        pdf.output(str(output_path))

    logger.info(f"Report successfully written to {output_path}")


# ==========================================
# CLI Definition
# ==========================================

@click.command(
    context_settings=dict(help_option_names=['-h', '--help']),
    help="Evaluate ML models for algorithmic bias and generate standardized model cards."
)
@click.option(
    '-d', '--data',
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
    required=True,
    help="Path to the input dataset (CSV format)."
)
@click.option(
    '-m', '--model',
    type=str,
    required=True,
    help="The model type or path being evaluated (e.g., 'gemma-4', 'qwen-3')."
)
@click.option(
    '-s', '--sensitive-features',
    type=str,
    multiple=True,
    required=True,
    help="Demographic columns to audit for bias. Can be passed multiple times (e.g., -s gender -s par_income_bin)."
)
@click.option(
    '-f', '--output-format',
    type=click.Choice(['html', 'pdf', 'json'], case_sensitive=False),
    default='html',
    show_default=True,
    help="The format of the final generated report."
)
@click.option(
    '-o', '--output',
    type=click.Path(dir_okay=False, writable=True, path_type=Path),
    required=True,
    help="File path where the generated report card should be saved."
)
def cli(data: Path, model: str, sensitive_features: Tuple[str, ...], output_format: str, output: Path):
    """Main entry point for the CLI tool."""

    # --- Additional Custom Validation ---
    # Check if the output directory exists (click checks if the file is writable, but not if the parent dir exists)
    if not output.parent.exists():
        raise click.BadParameter(
            f"The output directory '{output.parent}' does not exist. Please create it first.",
            param_hint="'-o' / '--output'"
        )

    # Ensure output file has the correct extension matching the format
    if output.suffix.lower() != f".{output_format}":
        logger.warning(
            f"Output file extension '.{output.suffix}' does not match format '{output_format}'. Appending correct extension.")
        output = output.with_suffix(f".{output_format}")

    # --- Execution Pipeline ---
    try:
        click.secho(f"\n🚀 Starting Bias Audit for model: {model}", fg='cyan', bold=True)

        # 1. Load Data
        dataset = load_data(data)

        # 2. Run Audit
        audit_results = run_bias_audit(dataset, model, sensitive_features)

        # 3. Generate Report
        generate_report(audit_results, output_format, output)

        click.secho(f"\n✅ Audit complete! Report saved to: {output.resolve()}\n", fg='green', bold=True)

    except KeyboardInterrupt:
        click.secho("\n\n⚠️ Audit interrupted by user. Exiting gracefully.", fg='yellow', err=True)
        sys.exit(130)
    except Exception as e:
        click.secho(f"\n❌ An unexpected error occurred: {e}", fg='red', bold=True, err=True)
        logger.debug("Traceback:", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    cli()