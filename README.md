# Algorithmic Bias Audit and Model Card Generator-CLI

<!-- TOC -->
* [Algorithmic Bias Audit and Model Card Generator-CLI](#algorithmic-bias-audit-and-model-card-generator-cli)
  * [Background](#background)
  * [Project Overview](#project-overview)
  * [Features](#features)
  * [Project Structure](#project-structure)
  * [Installation](#installation)
  * [Configuration](#configuration)
      * [Model Metadata example](#example-code-and-description)
      * [Report Metadata example](#example-code-and-description-1)
      * [Thresholds example](#example-code-and-description-2)
  * [Usage Instructions](#usage-instructions-)
  * [Demo](#demo)
  * [Definitions](#definitions)
<!-- TOC -->

## Background
Artificial intelligence (AI) systems are increasingly being used to support high-stakes decisions, including
university admissions, employment screening, and credit eligibility. However, machine learning models can produce
biased outcomes that disproportionately affect certain demographic groups, potentially reinforcing existing
social inequalities. 

To address these risks, organizations and governments have introduced frameworks and regulations, such as the 
National Institute of Standards and Technology's AI Risk Management Framework (NIST AI RMF)  and the 
European Union's AI Act. These frameworks emphasize responsible AI development, accountability, transparency, 
and risk management.

Despite these efforts, assessing ML models for potential algorithmic bias can be complex and time-consuming. This
creates a need for accessible tools that can help developers evaluate model fairness, interpret assessment results,
and identify potential disparities before deploying AI systems.

## Project Overview
This project introduces an automated command-line interface (CLI) tool designed to audit potential algorithmic bias 
in previously trained ML models. The tool calculates selected statistical fairness metrics and 
automatically generates PDF evaluation reports summarizing model performance and fairness results. 
It also maps assessment findings to relevant considerations from frameworks such as the 
NIST AI Risk Management Framework (AI RMF) and the EU AI Act to support responsible AI evaluation. The project 
also includes a policy brief interpreting the assessment results and offering recommendations for 
identifying, understanding, and mitigating potential algorithmic biases.

## Features
This interface allows users to upload their own demographic dataset as well as select their own fairness metrics and 
thresholds for the dataset of their choosing. Users mainly interact with this app through the PyCharm terminal. 
First, they have to preprocess the data (remove missing or duplicate values), then train their own models. 
Afterward, they can generate reports based off of how many models they used on the dataset. The reports will 
give them an overview of the models and their performance, then have a results matrix where they can view the 
models performance on each protected value based on the fairness metrics and thresholds they defined. They can 
also see individual group-level matrices for each protected attribute. In each matrix (and the overall summary of 
the model), the user will see whether the model complies, partially complies, or fails to comply to the thresholds 
they defined.

## Project Structure
The following directory tree outlines the organization of the project and summarizes the purpose of its
main files and directories.
```
Algorithmic-Bias-Audit-and-Model-Card-Generator-CLI
├── README.md
├── ai_fairness_audit
│   ├── __init__.py
│   ├── evaluation
│   │   ├── __init__.py
│   │   ├── evaluator.py
│   │   └── fairness_metrics.py
│   ├── preprocessing
│   │   ├── __init__.py
│   │   └── preprocess.py
│   └── reports
│       ├── __init__.py
│       ├── render_report.py
│       ├── report_template.html.j2
│       └── reports_data.py
├── audit_cli.py
├── config
│   ├── model_metadata.json
│   ├── report_metadata.json
│   └── thresholds.json
├── data
│   ├── processed
│   │   ├── cleaned.csv
│   │   ├── features.csv
│   │   ├── identifiers.csv
│   │   ├── protected.csv
│   │   └── target.csv
│   └── raw
│       ├── adult.csv
│       └── genz_college_admission_prediction.csv
├── fairness_results
│   ├── age_group_metrics.csv
│   ├── fairness_metrics.csv
│   ├── gender_group_metrics.csv
│   ├── income_quartile_group_metrics.csv
│   ├── overall_performance_metrics.csv
│   └── state_group_metrics.csv
├── model_training.py
├── models
│   ├── LogisticRegression.joblib
│   ├── RandomForest.joblib
│   ├── XGBoost.joblib
│   ├── test_protected.joblib
│   └── test_split.joblib
├── policy_brief
│   └── Model Comparison Policy Brief.pdf
├── reports
│   ├── CSC493-LogisticRegression-fairness-report.pdf
│   ├── CSC493-RandomForest-fairness-report.pdf
│   └── CSC493-XGBoost-fairness-report.pdf
└── requirements.txt
```
Descriptions of the files and folders in project structure.

| File/Directory                   | Description                                                                                                                  |
|----------------------------------|------------------------------------------------------------------------------------------------------------------------------|
| ai_fairness_audit/               | Contains the modules responsible for data preprocessing, model evaluation, fairness calculations, and PDF report generation. |
| ai_fairness_audit/evaluation/    | Contains the model evaluation and fairness metrics files.                                                                    |
| evaluator.py                     | Evaluates models with fairness metrics across protected attributes.                                                          |
| fairness_metrics.py              | Defines the function to calculate the selected statistical fairness metrics.                                                 |
| ai_fairness_audit/preprocessing/ | Contains the files for preparing and cleaning the datasets before evaluation.                                                |
| preprocess.py                    | Cleans and separates the dataset.                                                                                            |
| ai_fairness_audit/reports/       | Contains the files used to prepare and generate the PDF reports.                                                             |
| render_report.py                 | Renders the fairness assessment reports.                                                                                     |
| report_template.html.j2          | Defines the HTML template used to format the generated reports.                                                              |
| reports_data.py                  | Builds the context dictionary to be used for the reports.                                                                    |
| audit_cli.py                     | Main entry point for running the algorithmic fairness audit through the command line.                                        |
| config/                          | Contains the JSON configuration files for model metadata, report metadata, and fairness thresholds.                          |
| data/                            | Stores the raw and processed datasets used for model training and evaluation.                                                |
| fairness_results/                | Stores the CSV files containing overall performance metrics, fairness metrics, and group-level results.                      |
| model_training.py                | Contains the code used to train the ML models.                                                                               |
| models/                          | Stores the trained ML models and test data files.                                                                            |
| policy_brief/                    | Contains the policy brief presenting the model comparison findings and recommendations.                                      |
| reports/                         | Stores the generated PDF fairness assessment reports for each model.                                                         |
| README.md                        | Provides an overview of the project, installation instructions and configuration details.                                    |
| requirements.txt                 | Lists the Python packages and their version requirements needed to install and run the project.                              |

## Installation
Follow the steps below to download the project and install its dependencies.
1. Clone the GitHub repository to your local machine: `git clone https://github.com/NolanShinAe/Algorithmic-Bias-Audit-and-Model-Card-Generator-CLI.git`
2. Navigate into the project directory: `cd Algorithmic-Bias-Audit-and-Model-Card-Generator-CLI`
3. Create a Python virtual environment to manage project dependencies:  macOS/Linux: `python3 -m venv .venv`  Windows: `python -m venv .venv`
4. Activate the virtual environment: macOS/Linux: `source venv/bin/activate`  Windows: `venv\Scripts\activate`
5. Install the required Python packages using the provided requirements file: `pip install -r requirements.txt`

## Configuration
The tool uses JSON configuration files located in the `config/` directory to customize model information, report metadata, and fairness assessment thresholds.
1. Model Metadata (`model_metadata.json`): Stores information about the machine learning models being evaluated, such as their names, model types, and other identifying details.
#### Example code and description
```
"LogisticRegression": {
    "name": "Logistic Regression",
    "version": "1.0.0",
    "architecture": "Logistic Regression",
    "framework": "scikit-learn",
    "owner": "Admissions Analytics",
    "lifecycle": "Evaluation"
    }
 ```

| Field        | Description                                          |
|--------------|------------------------------------------------------|
| name         | Display name of the machine learning model           |
| version      | Version identifier of the model                      |
| architecture | Model architecture or algorithm type                 |
| framework    | Machine learning framework used to develop the model |
| owner        | Team or organization responsible for the model       |
| lifecycle    | Current stage in the model lifecycle                 |

2. Report Metadata (`report_metadata.json`): Contains information displayed in the generated PDF reports, such as the project name, report title, evaluation details, and other relevant metadata.
#### Example code and description
```
{
  "report_id": "BAA-2026-9328",
  "report_prefix": "CSC493",
  "audit_period": "2026 Academic Admissions Cycle",
  "auditors": ["Aparajita Reddy Gunturu", "Christine Alawode"],
  "organization": "American University",
  "report_classification": "Internal",
  "report_owner": "Admissions Analytics",
  "task": "Binary classification: admit/do not admit",
  "favorable_outcome": "admitted = 1",
  "dataset": {
    "name": "College Admissions",
    "records": 1000000,
    "target": "admission_status"
    }
}
```

| Field                 | Description                                                       |
|-----------------------|-------------------------------------------------------------------|
| report_id             | Unique identifier assigned to the report                          |
| report_prefix         | Prefix used to identify the report                                |
| audit_period          | Period covered by the fairness assessment                         |
| auditors              | Individuals responsible for conducting the audit                  |
| organization          | Organization associated with the assessment                       |
| report_classification | Classification level of the report                                |
| report_owner          | Team or department responsible for the report                     |
| task                  | Machine learning task being evaluated                             |
| favorable_outcome     | Outcome considered favorable by the assessment                    |
| dataset               | Contains the dataset name, number of records, and target variable |

3. Fairness Thresholds (`thresholds.json`): Defines the threshold values used to assess model fairness. These thresholds determine how fairness metric results are evaluated and categorized in the generated reports.
Note: Users should review and adjust the configuration files as needed before running an audit. The JSON structure and accepted values must be maintained to ensure the tool processes the configuration correctly.
#### Example code and description
```
{
    "Demographic_Parity_Ratio": {
        "pass_min": 0.80,
        "warn_min": 0.70
    },
    "Demographic_Parity_Difference": {
        "pass_max": 0.10,
        "warn_max": 0.20
    },
    "Equal_Opportunity_Difference": {
        "pass_max": 0.05,
        "warn_max": 0.10
    },
    "Equalized_Odds_Difference": {
        "pass_max": 0.10,
        "warn_max": 0.20
    }
}
```

| Fairness Metric                     | Passing Threshold | Warning Threshold |
|-------------------------------------|-------------------|-------------------|
| Demographic Parity Ratio (DIR)      | >= 0.8            | >= 0.7            |
| Demographic Parity Difference (DPD) | <= 0.1            | <= 0.2            |
| Equal Opportunity Difference        | <= 0.05           | <= 0.1            |
| Equalized Odds Difference           | <= 0.1            | <= 0.2            |


## Usage Instructions 
Follow the steps below to perform a fairness audit using the command-line interface.
1. Prepare the input files by ensuring that the required dataset and previously trained machine learning model files are available in their respective directories. Datasets should be placed in the appropriate `data/` directory. Trained models should be available in the `models/` directory.
2. Review the JSON configuration files in the `config/` directory and update the model metadata, report metadata, and fairness thresholds as needed.
3. Run the CLI tool by executing the following command from the project root directory: `python audit_cli.py`
   ### Subcommands & Arguments 
   #### Preprocess
            --input INPUT: Path to the input .csv dataset
            --target TARGET: Name of the target or outcome column to be predicted
            --protected {PROTECTED...}: List of protected attribute columns, seperated by spaces
            --id-columns {ID_COLUMNS...}: List of identifier columns to exclude from prediction, seperated by columns
            --output-dir OUTPUT_DIR: Name of the directory where the output files will be saved
            --missing-protected {drop, error}: How to handle rows with missing protected attributes
                   * Drop: Removes rows
                   * Error: Stops preprocessing

   #### Evaluate
            --model-dir [MODEL_DIR]: Name of directory containing models and test data
            --results-dir [RESULTS_DIR]: Name of directory containing fairness evaluation.csv files
            --thresholds [THRESHOLDS]: Path to a JSON file containing the pass and warning thresholds for fairness metrics
            --model-metadata [MODEL_METADATA]: Path to a JSON file containing model details

   #### Report
             --models [MODEL] or {MODELS...}: Name of the models for which PDF reports should be generated. If omitted, reports are generated for all models found in the evaluation results
             --template [TEMPLATE]: Path to a custom jinja2 HTML template used to format the PDF reports. If omitted, the default report template is used

4. After the audit completes, the tool generates PDF fairness assessment reports and saves the evaluation results in the project directories.
   * PDF Reports: `reports/`
   * Fairness Results: `fairness_results/`
   * The generated reports summarize model performance, fairness metric results, and relevant regulatory framework considerations.

## Demo
The following video demonstrates the workflow of the Algorithmic Bias Audit CLI tool, including 
executing the audit, evaluating model performance, calculating fairness metrics, and generating PDF fairness reports.

Download Link:
[code_demo.mov](code_demo.mov)

## Definitions
| Feature                      | Definition                                                                                                       |
|------------------------------|------------------------------------------------------------------------------------------------------------------|
| Accuracy                     | The percentage of model predictions that correctly match with the true outcome                                   |
| Selection Rate               | The percentage of applicants that got selected                                                                   |
| True Positive Rate (TPR)     | Percentage of qualified applicants correctly identified                                                          |
| False Negative Rate (FNR)    | Percentage of qualified applicants incorrectly rejected                                                          |
| Command Line Interface (CLI) | Text-based program that lets users interact with a software application by typing texts (commands) into a window |

Fairness Metrics: 
  * Disparate Impact Ratio (DIR): Measures the ratio of favorable outcomes (e.g., approval rates) received by an unprivileged group compared to a privileged/reference group.
    * Ideal score: 1.0 (meaning both groups receive positive outcomes at the exact same rate). 
    * Rule of thumb: Under the legal "four-fifths rule," a score below 0.80 (or above 1.25) typically flags potential bias.
  * Demographic Parity Difference (DPD): Measures the absolute difference between the positive outcome rates of the unprivileged group and the reference group. While DIR divides the two rates, DPD subtracts them.
    * Ideal score: 0.0 (zero difference in approval rates between groups).
  * Equalized Opportunity: Measures the difference in True Positive Rates between groups. It checks whether qualified individuals from different groups have an equal chance of receiving a favorable outcome (ignoring those who shouldn't qualify).
    * Ideal score: 0.0 (qualified applicants are equally likely to be approved regardless of group).
  * Measures the difference in both True Positive Rates and False Positive Rates across groups. It ensures the model makes errors at the same rate for everyone—meaning unqualified applicants are not mistakenly approved at a higher rate for one group over another.
    * Ideal score: 0.0 (both accurate approvals and erroneous approvals happen equally across groups).  

**Note**: Disparate Impact Ratio and Demographic Parity Ratio are the same and are used interchangeably in this project.  

**GitHub Repository**: https://github.com/NolanShinAe/Algorithmic-Bias-Audit-and-Model-Card-Generator-CLI.git