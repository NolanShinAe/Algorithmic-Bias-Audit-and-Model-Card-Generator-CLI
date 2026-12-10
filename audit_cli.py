"""
Main command-line interface for the AI Fairness Auditing Tool.
Commands:
    preprocess - Prepare a dataset.
    evaluate   - Evaluate saved models for fairness.
    report     - Generate PDF fairness reports.
"""
import argparse
import sys

from ai_fairness_audit.preprocessing.preprocess import preprocess_data
from ai_fairness_audit.evaluation.evaluator import run_evaluation
from ai_fairness_audit.reports.render_report import run_reports

DEFAULT_MODELS = [
    "LogisticRegression",
    "RandomForest",
    "XGBoost"]

#Preprocess command
def handle_preprocess(args):

    preprocess_data(
        input_path=args.input,
        target_column=args.target,
        protected_columns=args.protected,
        id_columns=args.id_columns,
        output_dir=args.output_dir,
        missing_protected=args.missing_protected)


#Evaluate command
def handle_evaluate(args):

    run_evaluation(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        protected_attributes=args.protected,
        model_names=args.models)


#Report command
def handle_report(args):

    run_reports(
        results_dir=args.results_dir,
        metadata_path=args.metadata,
        thresholds_path=args.thresholds,
        model_metadata_path=args.model_metadata,
        output_dir=args.output_dir,
        models=args.models,
        template_path=args.template, )



#Argument parser
def build_parser():

    parser = argparse.ArgumentParser(
        prog="fairness-audit",
        description=("A command-line tool for evaluating machine learning "
                     "models for fairness and generating PDF reports."))

    subparsers = parser.add_subparsers(dest="command", required=True)


    #Preprocess
    preprocess_parser = subparsers.add_parser(
        "preprocess",
        description="Preprocess a dataset for AI fairness auditing.")

    add_preprocess_arguments(preprocess_parser)

    preprocess_parser.set_defaults(func=handle_preprocess)


    #Evaluate
    evaluate_parser = subparsers.add_parser(
        "evaluate",
        description="Evaluate model fairness across protected attributes.")

    add_evaluation_arguments(evaluate_parser)

    evaluate_parser.set_defaults(func=handle_evaluate)


    #Report
    report_parser = subparsers.add_parser(
        "report",
        description="Generate PDF fairness audit reports summarising fairness evaluation results.")
    add_report_arguments(report_parser)

    report_parser.set_defaults(func=handle_report)

    return parser

def add_preprocess_arguments(parser):

    parser.add_argument(
        "--input",
        required=True,
        help="Path to the input CSV dataset.")

    parser.add_argument(
        "--target",
        required=True,
        help="Name of the target/outcome column to be predicted.")

    parser.add_argument(
        "--protected",
        nargs="*",
        default=[],
        help="Name of protected attribute(s) columns, separated by spaces.")

    parser.add_argument(
        "--id-columns",
        nargs="*",
        default=[],
        help="Name of identifier column(s) to exclude from predictive features,"
             " separated by spaces.")

    parser.add_argument(
        "--output-dir",
        default="data/processed",
        help="Name of directory where processed files will be saved.")

    parser.add_argument(
        "--missing-protected",
        choices=["drop", "error"],
        default="drop",
        help="How to handle rows with missing protected attributes. "
             "'drop' removes those rows; 'error' stops preprocessing.")




def add_evaluation_arguments(parser):

    parser.add_argument(
        "--model-dir",
        default="models",
        help="Name of directory containing models and test data.")

    parser.add_argument(
        "--output-dir",
        default="fairness_results",
        help="Name of directory where fairness evaluation CSV files will be saved.")

    parser.add_argument(
        "--protected",
        nargs="*",
        default=None,
        help=("Name of protected attributes to evaluate, separated by spaces. "
              "If omitted, all columns in test_protected.joblib are used."))

    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Name of model(s) to evaluate, separated by spaces.")




def add_report_arguments(parser):

    parser.add_argument(
        "--results-dir",
        default="fairness_results",
        help="Name of directory containing fairness evaluation CSV files.")

    parser.add_argument(
        "--metadata",
        default=None,
        help="Path to a JSON file containing report details.")

    parser.add_argument(
        "--thresholds",
        default=None,
        help="Path to a JSON file defining the pass and warning "
            "thresholds for fairness metrics.")

    parser.add_argument(
        "--model-metadata",
        default=None,
        help="Path to a JSON file containing model details.")

    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Name of directory where PDF reports will be saved.")

    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Name of the model(s) for which PDF reports should be generated. "
             "If omitted, reports are generated for all models found in the evaluation results."
    )

    parser.add_argument(
        "--template",
        default=None,
        help="Path to a custom Jinja2 HTML template used to format the PDF reports. "
             "If omitted, the default report template is used.")


#Main
def main():

    parser = build_parser()
    args = parser.parse_args()

    try:
        args.func(args)
    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError, KeyError) as error:
        print(f"\nError: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
