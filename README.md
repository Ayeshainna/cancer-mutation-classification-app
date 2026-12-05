# Cancer Mutation Classification Web App

A Streamlit research prototype for ten-class TCGA cancer-type classification
from binary gene-level somatic mutation profiles (18,506 genes).

## Features

- Mutation file upload (CSV, TSV, MAF, MAF.GZ) and manual gene input
- Input validation: unknown gene symbols and empty or all-zero inputs block prediction
- Prediction with the frozen HYBRID-1 ensemble (equal-weight soft voting of
  logistic regression, Extra Trees and XGBoost) and ten-class probabilities
- Explanations of the user's own prediction (Section 5), computed on demand for
  the exact processed input and its predicted class:
  - **SHAP**: baseline Shapley values over the input's mutated genes, reference =
    no mutated genes. Exact (all 2^m subsets) up to 14 genes; above that, a Monte
    Carlo estimate from antithetic permutation sampling with standard errors.
    Contributions add up exactly to f(input) - f(no mutations). This is not the
    research SHAP estimator (cpe2 / TreeExplainer with 20-row training
    backgrounds), so values are not comparable with the research table.
  - **LIME**: the research protocol LIME-S2-PILOT-v6 (removal-only), with its
    parameters read from the pinned pre-registered config. Inputs with 1-9
    genes use the protocol's exhaustive mode (flagged low information).
    The implementation reproduces published research coefficients (tested).
  - Both run on the research canonical ensemble adapter (SHA-256 pinned) and
    are discarded as soon as the input or prediction changes.
  - Limits: up to 1,000 mutated genes; SHAP 40 s and LIME 90 s time limits.
    Beyond a limit the explanation is reported as unavailable; nothing is
    substituted.
- Research results on training samples (Section 6), displayed read-only:
  - Global SHAP importance from run `p4fb_20261120T195743Z`
    (100 training samples, three balanced backgrounds)
  - LIME class summaries from run `lime216B_20261121T192523Z`
    (216 explained, 208 eligible, 195 eligible and correctly classified)

Research SHAP and LIME were applied to disjoint training samples and are not
paired explanations. Attribution describes model behaviour, not biological
causality.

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
research SHAP is not included.

`artifacts/input_xai/` holds the two research files used for input-specific
explanations, both checked against the SHA-256 values recorded by the research
runs: the LIME v6 pre-registered config (`e34f8f22...`) and the canonical
ensemble adapter source (`f5eeba50...`, body `f18a8b1d...`).

## Installation

    pip install -r requirements.txt

## Run

From the repository root:

    streamlit run app/app.py

## Tests

    pip install pytest
    pytest -q tests

No model training is performed by this application.
