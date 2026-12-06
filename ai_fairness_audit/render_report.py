"""
render_report.py

Renders one audit report PDF per evaluated model
(LogisticRegression, RandomForest, XGBoost) from the CSV outputs of
evaluator.py, then converts each to PDF via xhtml2pdf (ReportLab-backed).

Usage:
    python render_report.py --results fairness_results --outdir reports
"""

import argparse
import os
from datetime import datetime, timezone

from jinja2 import Environment, FileSystemLoader, select_autoescape

from reports_data import load_report_context

# The three models we render one report per model for.
MODELS_TO_REPORT = ["LogisticRegression", "RandomForest", "XGBoost"]

# Fixed header metadata
AUDITORS = "Aparajita Reddy Gunturu and Christine Alawode"
ORGANIZATION = "American University"


def render_html(context: dict, template_dir: str = ".",
                template_name: str = "report_template.html.j2") -> str:
    env = Environment(
        loader=FileSystemLoader(template_dir),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template(template_name)
    return template.render(**context)


def render_pdf(html_str: str, out_path: str) -> None:
    from xhtml2pdf import pisa

    with open(out_path, "wb") as f:
        status = pisa.CreatePDF(
            src=html_str,
            dest=f,
            encoding="utf-8",
        )
    if status.err:
        raise RuntimeError(
            f"xhtml2pdf reported {status.err} error(s) while rendering {out_path}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="fairness_results",
                    help="Directory containing evaluator.py CSV outputs")
    ap.add_argument("--model-meta", default="models/model_metadata.json")
    ap.add_argument("--outdir", default="reports",
                    help="Directory to write per-model PDFs into")
    ap.add_argument("--report-id-prefix", default="BAA-2026-014",
                    help="Report ID prefix; the model name is appended")
    ap.add_argument("--audit-period", default="N/A")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # One timestamp for the whole run, so all three reports agree.
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # Reuse the intermediate HTML dir for debugging
    html_dir = os.path.join(args.outdir, "html")
    os.makedirs(html_dir, exist_ok=True)

    summary = []

    for model_name in MODELS_TO_REPORT:
        print(f"\nRendering report for {model_name} ...")

        context = load_report_context(
            results_dir=args.results,
            model_metadata_path=args.model_meta,
            report_id=f"{args.report_id_prefix}-{model_name}",
            audit_period=args.audit_period,
            target_model=model_name,          # <-- NEW: pin the model
            generated_override=generated,     # <-- NEW: shared timestamp
            auditors=AUDITORS,                # <-- NEW
            organization=ORGANIZATION,        # <-- NEW
        )

        html = render_html(context)

        # Save intermediate HTML for debugging
        html_path = os.path.join(html_dir, f"bias_audit_report_{model_name}.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html)

        # Final PDF
        pdf_path = os.path.join(args.outdir, f"bias_audit_report_{model_name}.pdf")
        render_pdf(html, pdf_path)

        status = context["overall_status"]
        summary.append({
            "model": model_name,
            "pdf": pdf_path,
            "status": status,
            "failing": context["failing_attributes"],
            "warning": context["warning_attributes"],
        })
        print(f"  -> {pdf_path}  [{status}]")

    # Print a run summary
    print("\n================ RUN SUMMARY ================")
    for row in summary:
        extra = ""
        if row["failing"]:
            extra = f" failing: {', '.join(row['failing'])}"
        elif row["warning"]:
            extra = f" warning: {', '.join(row['warning'])}"
        print(f"{row['model']:20s} {row['status']:8s} {row['pdf']}{extra}")

    print("\nAll reports written to:", args.outdir)


if __name__ == "__main__":
    main()