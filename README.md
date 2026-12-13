# Algorithmic Bias Audit and Model Card Generator-CLI

<!-- TOC -->
* [Algorithmic Bias Audit and Model Card Generator-CLI](#algorithmic-bias-audit-and-model-card-generator-cli)
  * [Background](#background)
  * [Project Overview](#project-overview)
  * [Features](#features)
  * [Project Structure](#project-structure)
  * [Installation](#installation)
  * [Configuration](#configuration)
  * [Instructions](#instructions)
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
└── reports
    ├── CSC493-LogisticRegression-fairness-report.pdf
    ├── CSC493-RandomForest-fairness-report.pdf
    └── CSC493-XGBoost-fairness-report.pdf

## Installation

## Configuration

## Instructions

## Demo

## Definitions

Features: Key capabilities or highlights so readers can quickly see what the project can do.
Installation: Copy-paste-ready setup steps, prerequisites, or package manager commands to get the project running locally.
Configuration: Environment variables, config files, or options needed to customize behavior.
Visuals or Demos: Screenshots, GIFs, or sample outputs that show the project in action.
Project Structure or Tech Stack: A brief note on key folders, frameworks, or dependencies—or links to deeper docs and wikis so the README stays scannable.