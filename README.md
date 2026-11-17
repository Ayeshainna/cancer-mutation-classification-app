# Cancer Mutation Classification Web App

A Streamlit application for cancer classification using a frozen ensemble model.

## Features

- Mutation file upload and manual gene input
- Ensemble-based cancer classification
- SHAP and LIME explanations
- Gene annotation information

## Installation

Install dependencies using: pip install -r requirements.txt

## Run

From the repository root, run: streamlit run app/app.py

## Model

The application uses the existing frozen Logistic Regression, Extra Trees, and XGBoost ensemble.

No model training is performed by this application.
