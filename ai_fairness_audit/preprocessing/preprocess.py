

"""
Generic dataset preprocessing for the AI Fairness Audit CLI.

The script does not assume a particular dataset or column naming scheme.
The user specifies the target, protected attributes, and identifier columns.

The cleaned dataset retains all original columns so that a separate
model-training script can perform dataset-specific feature engineering.
"""

import argparse
from pathlib import Path

import pandas as pd


def load_dataset(input_path):
    """Load a CSV dataset and perform basic validation."""
    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    if not input_path.is_file():
        raise ValueError(f"Input path is not a file: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The input CSV file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Could not parse the CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("The dataset contains no rows.")

    if len(df.columns) != len(set(df.columns)):
        raise ValueError("The dataset contains duplicate column names.")

    return df


def validate_columns(df, target_column, protected_columns, id_columns):
    """Check that all requested columns exist and do not overlap."""
    requested = [target_column] + protected_columns + id_columns

    missing = [column for column in requested if column not in df.columns]
    if missing:
        raise ValueError(
            f"The following requested columns were not found: {missing}"
        )

    if len(protected_columns) != len(set(protected_columns)):
        raise ValueError("Protected attribute columns must be unique.")

    if len(id_columns) != len(set(id_columns)):
        raise ValueError("Identifier columns must be unique.")

    if target_column in protected_columns or target_column in id_columns:
        raise ValueError(
            "The target column cannot also be a protected attribute "
            "or identifier."
        )

    overlap = set(protected_columns) & set(id_columns)
    if overlap:
        raise ValueError(
            f"Columns cannot be both protected attributes and identifiers: "
            f"{sorted(overlap)}"
        )


def preprocess_data(
    input_path,
    target_column,
    protected_columns=None,
    id_columns=None,
    output_dir="processed",
    missing_protected="drop",
):
    """
    Prepare a dataset for model training and fairness evaluation.

    Rows with missing target values are always removed.
    Missing protected values are either dropped or treated as an error.
    Missing predictive-feature values are retained for downstream
    model pipelines to impute.
    """
    protected_columns = protected_columns or []
    id_columns = id_columns or []

    df = load_dataset(input_path)

    validate_columns(
        df,
        target_column,
        protected_columns,
        id_columns,
    )

    if missing_protected not in {"drop", "error"}:
        raise ValueError(
            "missing_protected must be either 'drop' or 'error'."
        )

    original_rows = len(df)

    # Remove rows without a known target.
    df = df.dropna(subset=[target_column]).copy()

    # Protected attributes must be available for group fairness analysis.
    if protected_columns:
        missing_protected_rows = df[protected_columns].isna().any(axis=1)

        if missing_protected_rows.any():
            count = int(missing_protected_rows.sum())

            if missing_protected == "error":
                raise ValueError(
                    f"{count} rows have missing protected attribute values. "
                    "Use --missing-protected drop to remove them."
                )

            df = df.loc[~missing_protected_rows].copy()

    if df.empty:
        raise ValueError(
            "No rows remain after removing missing target/protected values."
        )

    # Reset index so all exported files have matching row order.
    df = df.reset_index(drop=True)

    # Identify predictive features automatically.
    excluded_columns = (
        [target_column] + protected_columns + id_columns
    )
    feature_columns = [
        column for column in df.columns
        if column not in excluded_columns
    ]

    if not feature_columns:
        raise ValueError(
            "No predictive features remain after excluding the target, "
            "protected attributes, and identifiers."
        )

    # Create output directory.
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Keep every original column in this file.
    cleaned_path = output_path / "cleaned.csv"
    df.to_csv(cleaned_path, index=False)

    # Export separate components, preserving row alignment.
    features_path = output_path / "features.csv"
    target_path = output_path / "target.csv"

    df[feature_columns].to_csv(features_path, index=False)
    df[[target_column]].to_csv(target_path, index=False)

    protected_path = None
    if protected_columns:
        protected_path = output_path / "protected.csv"
        df[protected_columns].to_csv(protected_path, index=False)

    identifiers_path = None
    if id_columns:
        identifiers_path = output_path / "identifiers.csv"
        df[id_columns].to_csv(identifiers_path, index=False)

    # Print a concise preprocessing summary.
    removed_rows = original_rows - len(df)

    print("\nPreprocessing completed successfully.")
    print("------------------------------------")
    print(f"Input dataset:          {input_path}")
    print(f"Output directory:       {output_path}")
    print(f"Original rows:          {original_rows}")
    print(f"Rows removed:           {removed_rows}")
    print(f"Rows retained:          {len(df)}")
    print(f"Target column:          {target_column}")
    print(f"Protected attributes:   {protected_columns}")
    print(f"Identifier columns:     {id_columns}")
    print(f"Predictive features:    {len(feature_columns)}")
    print(f"Cleaned dataset:        {cleaned_path}")
    print(f"Features:               {features_path}")
    print(f"Target:                 {target_path}")

    if protected_path:
        print(f"Protected attributes:   {protected_path}")

    if identifiers_path:
        print(f"Identifiers:            {identifiers_path}")

    return {
        "cleaned": cleaned_path,
        "features": features_path,
        "target": target_path,
        "protected": protected_path,
        "identifiers": identifiers_path,
        "rows_original": original_rows,
        "rows_retained": len(df),
        "feature_columns": feature_columns,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess a dataset for AI fairness auditing."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to the input CSV dataset.",
    )

    parser.add_argument(
        "--target",
        required=True,
        help="Name of the target/outcome column.",
    )

    parser.add_argument(
        "--protected",
        nargs="*",
        default=[],
        help="Protected attribute columns, separated by spaces.",
    )

    parser.add_argument(
        "--id-columns",
        nargs="*",
        default=[],
        help="Identifier columns to exclude from predictive features.",
    )

    parser.add_argument(
        "--output-dir",
        default="processed",
        help="Directory where processed files will be saved.",
    )

    parser.add_argument(
        "--missing-protected",
        choices=["drop", "error"],
        default="drop",
        help="How to handle rows with missing protected attributes.",
    )

    args = parser.parse_args()

    preprocess_data(
        input_path=args.input,
        target_column=args.target,
        protected_columns=args.protected,
        id_columns=args.id_columns,
        output_dir=args.output_dir,
        missing_protected=args.missing_protected,
    )


if __name__ == "__main__":
    main()
