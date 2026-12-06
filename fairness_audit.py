
"""
fairness_audit.py

Main command-line interface for the AI Fairness Auditing Tool.

Commands:
    preprocess - Prepare a dataset.
    evaluate   - Evaluate saved models for fairness.
    report     - Generate PDF fairness reports.
    run        - Run evaluation followed by report generation.

Note:
    Model training and test-split preparation must be completed
    before evaluation. The current admissions training script is
    a project-specific example, not a generic training component.
"""

import argparse
import sys

from ai_fairness_audit.preprocessing.preprocess import preprocess_data
from ai_fairness_audit.evaluation.evaluator import run_evaluation
from ai_fairness_audit.reports.render_report import run_reports


# ------------------------------------------------------------
# PREPROCESS COMMAND
# ------------------------------------------------------------

def handle_preprocess(args):

    preprocess_data(
        input_path=args.input,
        target_column=args.target,
        protected_columns=args.protected,
        id_columns=args.id_columns,
        output_dir=args.output_dir,
        missing_protected=args.missing_protected,
    )


# ------------------------------------------------------------
# EVALUATE COMMAND
# ------------------------------------------------------------

def handle_evaluate(args):

    run_evaluation(
        model_dir=args.model_dir,
        output_dir=args.results_dir,
        protected_attributes=args.protected,
        model_names=args.models,
    )


# ------------------------------------------------------------
# REPORT COMMAND
# ------------------------------------------------------------

def handle_report(args):

    run_reports(
        results_dir=args.results_dir,
        metadata_path=args.metadata,
        output_dir=args.reports_dir,
        models=args.models,
        thresholds_path=args.thresholds,
        model_metadata_path=args.model_metadata,
        template_path=args.template,
    )


# ------------------------------------------------------------
# RUN COMMAND
# ------------------------------------------------------------

def handle_run(args):

    print("\nStarting fairness evaluation...")

    run_evaluation(
        model_dir=args.model_dir,
        output_dir=args.results_dir,
        protected_attributes=args.protected,
        model_names=args.models,
    )

    print("\nEvaluation completed.")
    print("\nGenerating fairness reports...")

    run_reports(
        results_dir=args.results_dir,
        metadata_path=args.metadata,
        output_dir=args.reports_dir,
        models=args.models,
        thresholds_path=args.thresholds,
        model_metadata_path=args.model_metadata,
        template_path=args.template,
    )

    print("\nFairness audit workflow completed.")
    print(f"Evaluation results: {args.results_dir}")
    print(f"PDF reports: {args.reports_dir}")


# ------------------------------------------------------------
# ARGUMENT PARSER
# ------------------------------------------------------------

def build_parser():

    parser = argparse.ArgumentParser(
        prog="fairness-audit",
        description=(
            "A command-line tool for evaluating machine learning "
            "models for fairness and generating PDF reports."
        ),
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # --------------------------------------------------------
    # PREPROCESS
    # --------------------------------------------------------

    preprocess_parser = subparsers.add_parser(
        "preprocess",
        help="Prepare and validate a dataset.",
    )

    preprocess_parser.add_argument(
        "--input",
        required=True,
        help="Path to the input CSV dataset.",
    )

    preprocess_parser.add_argument(
        "--target",
        required=True,
        help="Name of the target column.",
    )

    preprocess_parser.add_argument(
        "--protected",
        nargs="*",
        default=[],
        help="Protected attribute columns.",
    )

    preprocess_parser.add_argument(
        "--id-columns",
        nargs="*",
        default=[],
        help="Identifier columns to exclude from model features.",
    )

    preprocess_parser.add_argument(
        "--output-dir",
        default="processed",
        help="Directory for processed dataset files.",
    )

    preprocess_parser.add_argument(
        "--missing-protected",
        choices=["drop", "error"],
        default="drop",
        help="How to handle rows with missing protected attributes.",
    )

    preprocess_parser.set_defaults(func=handle_preprocess)

    # --------------------------------------------------------
    # EVALUATE
    # --------------------------------------------------------

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate saved models for fairness.",
    )

    add_evaluation_arguments(evaluate_parser)

    evaluate_parser.set_defaults(func=handle_evaluate)

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    report_parser = subparsers.add_parser(
        "report",
        help="Generate PDF fairness reports.",
    )

    add_report_arguments(report_parser)

    report_parser.set_defaults(func=handle_report)

    # --------------------------------------------------------
    # RUN
    # --------------------------------------------------------

    run_parser = subparsers.add_parser(
        "run",
        help="Run fairness evaluation and generate PDF reports.",
    )

    add_evaluation_arguments(run_parser)
    add_report_arguments(run_parser)

    run_parser.set_defaults(func=handle_run)

    return parser


# ------------------------------------------------------------
# SHARED ARGUMENTS
# ------------------------------------------------------------

def add_evaluation_arguments(parser):

    parser.add_argument(
        "--model-dir",
        default="models",
        help="Directory containing trained models and test data.",
    )

    parser.add_argument(
        "--results-dir",
        default="fairness_results",
        help="Directory for fairness evaluation CSV files.",
    )

    parser.add_argument(
        "--protected",
        nargs="*",
        default=None,
        help="Protected attributes to evaluate. Defaults to all saved attributes.",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=["LogisticRegression", "RandomForest", "XGBoost"],
        help="Names of saved models to evaluate.",
    )


def add_report_arguments(parser):

    parser.add_argument(
        "--reports-dir",
        default="reports",
        help="Directory for generated PDF reports.",
    )

    parser.add_argument(
        "--metadata",
        default="config/report_metadata.json",
        help="Path to report metadata JSON.",
    )

    parser.add_argument(
        "--thresholds",
        default="config/thresholds.json",
        help="Path to fairness thresholds JSON.",
    )

    parser.add_argument(
        "--model-metadata",
        default="models/model_metadata.json",
        help="Path to model metadata JSON.",
    )

    parser.add_argument(
        "--template",
        default=None,
        help="Optional path to a custom HTML report template.",
    )


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():

    parser = build_parser()
    args = parser.parse_args()

    try:
        args.func(args)

    except (FileNotFoundError, NotADirectoryError, ValueError,
            RuntimeError, KeyError) as error:

        print(f"\nError: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
