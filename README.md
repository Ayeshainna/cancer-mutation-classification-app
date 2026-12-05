# Cancer Mutation Classification Web App

A Streamlit research prototype for ten-class TCGA cancer-type classification
from binary gene-level somatic mutation profiles (18,506 genes).

## Features

- Mutation file upload (CSV, TSV, MAF, MAF.GZ) and manual gene input
- Input validation: unknown gene symbols and empty or all-zero inputs block prediction
- Prediction with the frozen HYBRID-1 ensemble (equal-weight soft voting of
  logistic regression, Extra Trees and XGBoost) and ten-class probabilities
- Final research explanations, displayed read-only:
  - Global SHAP importance from run `p4fb_20261120T195743Z`
    (100 training samples, three balanced backgrounds)
  - LIME local explanations from run `lime216B_20261121T192523Z`
    (216 explained, 208 eligible, 195 eligible and correctly classified)

The app does not compute SHAP or LIME for user input. SHAP and LIME were
applied to disjoint training samples and are not paired explanations.
Attribution describes model behaviour, not biological causality.

## Artifact integrity

`artifacts/final_xai/FINAL_XAI_MANIFEST.json` records the source run, the
SHA-256 of every explanation file and the frozen model hashes. The app checks
these hashes and the gene and sample mappings before showing any explanation.

The LIME files are verified against the LIME run's own SHA-256 manifest. The
global SHAP file (`Ensemble_global_importance.csv`) is **conditionally
verified**: its contents match the saved output of the notebook that produced
it (`Hybrid_Ensemble_SHAP_Analysis.ipynb`, cells 75-76) and the thesis values,
and it derives from the receipt-verified SHAP run, but no checksum was recorded
when it was created. The SHA-256 pinned for it was generated afterwards for
integrity tracking and is not an original integrity record. Per-sample (local)
SHAP is not included.

## Installation

    pip install -r requirements.txt

## Run

From the repository root:

    streamlit run app/app.py

## Tests

    pip install pytest
    pytest -q tests

No model training is performed by this application.
