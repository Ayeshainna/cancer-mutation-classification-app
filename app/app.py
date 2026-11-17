
import streamlit as st
import pandas as pd
import numpy as np

from pathlib import Path
from io import BytesIO
import importlib.util


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Cancer Mutation Classification",
    page_icon="🧬",
    layout="wide"
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

APP_DIR = PROJECT_ROOT / "app"

PREPROCESSOR_PATH = APP_DIR / "preprocessing.py"
RUNTIME_PATH = APP_DIR / "model_runtime.py"


# ============================================================
# LOAD PREPROCESSING MODULE
# ============================================================

if not PREPROCESSOR_PATH.exists():
    st.error("The preprocessing module could not be found.")
    st.stop()

preprocessing_spec = importlib.util.spec_from_file_location(
    "preprocessing",
    PREPROCESSOR_PATH
)

preprocessing = importlib.util.module_from_spec(
    preprocessing_spec
)

preprocessing_spec.loader.exec_module(
    preprocessing
)


# ============================================================
# LOAD MODEL RUNTIME MODULE
# ============================================================

if not RUNTIME_PATH.exists():
    st.error("The model runtime module could not be found.")
    st.stop()

runtime_spec = importlib.util.spec_from_file_location(
    "model_runtime",
    RUNTIME_PATH
)

model_runtime = importlib.util.module_from_spec(
    runtime_spec
)

runtime_spec.loader.exec_module(
    model_runtime
)


# ============================================================
# CACHED FROZEN MODEL LOADING
# ============================================================

@st.cache_resource
def get_frozen_models():

    models, class_order = (
        model_runtime.load_frozen_models()
    )

    return models, class_order


# ============================================================
# APPLICATION HEADER
# ============================================================

st.title("🧬 Cancer Mutation Classification")

st.subheader(
    "TCGA-Based Multi-Class Cancer Classification"
)

st.markdown(
    """
    This research application converts mutation-level input
    into a binary gene feature representation aligned with
    a previously developed and frozen ensemble model.

    Users can upload mutation files or manually provide
    gene symbols.

    The frozen ensemble consists of Logistic Regression,
    Extra Trees, and XGBoost using equal-weight soft voting.
    """
)

st.divider()


# ============================================================
# RESEARCH DISCLAIMER
# ============================================================

with st.expander("Research Disclaimer", expanded=True):

    st.warning(
        """
        This application is a research prototype.

        It is not a clinical diagnostic system and must not
        be used to diagnose cancer, select treatment, or make
        medical decisions.

        The displayed probabilities are model outputs.
        They are not clinical probabilities or confirmed
        disease risks.

        Manual gene input assumes that the supplied genes
        already represent primary protein-altering mutations.
        """
    )


# ============================================================
# INPUT MODE SELECTION
# ============================================================

st.header("1. Select Input Method")

input_mode = st.radio(
    "Choose how to provide mutation information:",
    [
        "Upload Mutation File",
        "Manual Gene Input"
    ],
    horizontal=True
)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================

SESSION_DEFAULTS = {
    "preprocessing_result": None,
    "input_summary": None,
    "input_warnings": [],
    "input_source": None,
    "prediction_result": None,
    "prediction_error": None,
    "last_input_mode": input_mode
}

for key, default_value in SESSION_DEFAULTS.items():

    if key not in st.session_state:
        st.session_state[key] = default_value


# ============================================================
# HELPER: RESET PREVIOUS RESULTS
# ============================================================

def reset_previous_result():

    st.session_state.preprocessing_result = None
    st.session_state.input_summary = None
    st.session_state.input_warnings = []
    st.session_state.input_source = None
    st.session_state.prediction_result = None
    st.session_state.prediction_error = None


# ============================================================
# RESET WHEN INPUT MODE CHANGES
# ============================================================

if st.session_state.last_input_mode != input_mode:

    reset_previous_result()

    st.session_state.last_input_mode = input_mode


# ============================================================
# HELPER: READ UPLOADED MUTATION FILE
# ============================================================

def read_uploaded_mutation_file(uploaded_file):

    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):
        separator = ","
        compression = None

    elif (
        filename.endswith(".tsv")
        or filename.endswith(".maf")
    ):
        separator = "\t"
        compression = None

    elif filename.endswith(".maf.gz"):
        separator = "\t"
        compression = "gzip"

    else:
        raise ValueError(
            "Unsupported file format. "
            "Upload CSV, TSV, MAF, or MAF.GZ."
        )

    file_bytes = uploaded_file.getvalue()

    if not file_bytes:
        raise ValueError(
            "The uploaded file is empty."
        )

    try:

        dataframe = pd.read_csv(
            BytesIO(file_bytes),
            sep=separator,
            compression=compression,
            comment="#",
            low_memory=False
        )

    except pd.errors.EmptyDataError:

        raise ValueError(
            "The file has no readable header or records."
        )

    except Exception as error:

        raise ValueError(
            f"Unable to read the uploaded file: {error}"
        ) from error

    if dataframe.empty:
        raise ValueError(
            "The uploaded file contains no mutation records."
        )

    required_columns = {
        "Hugo_Symbol",
        "Variant_Classification"
    }

    missing_columns = (
        required_columns - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    return dataframe


# ============================================================
# 2A. FILE UPLOAD INTERFACE
# ============================================================

if input_mode == "Upload Mutation File":

    st.header("2. Upload Mutation File")

    st.info(
        """
        Supported formats: CSV, TSV, MAF, and compressed MAF.GZ.

        Required columns:
        - Hugo_Symbol
        - Variant_Classification
        """
    )

    uploaded_file = st.file_uploader(
        "Choose a mutation file",
        type=["csv", "tsv", "maf", "gz"],
        help=(
            "Upload a mutation-level file containing "
            "the required columns."
        )
    )

    if uploaded_file is not None:

        st.caption(
            f"Selected file: {uploaded_file.name}"
        )

        if st.button(
            "Validate and Process Uploaded File",
            type="primary"
        ):

            reset_previous_result()

            try:

                input_dataframe = (
                    read_uploaded_mutation_file(
                        uploaded_file
                    )
                )

                result = (
                    preprocessing.preprocess_mutation_dataframe(
                        input_dataframe
                    )
                )

                st.session_state.preprocessing_result = result

                st.session_state.input_summary = {
                    "Input rows": result["input_rows"],
                    "Primary mutation rows": result["primary_rows"],
                    "Filtered rows": result["filtered_rows"],
                    "Known genes": result["known_gene_count"],
                    "Unknown genes": result["unknown_gene_count"],
                    "Nonzero features": result["nonzero_features"],
                    "Feature dimension": result["feature_count"]
                }

                st.session_state.input_warnings = (
                    result["warnings"]
                )

                st.session_state.input_source = (
                    uploaded_file.name
                )

            except Exception as error:

                st.error(
                    f"Input validation failed: {error}"
                )


# ============================================================
# 2B. MANUAL GENE INPUT INTERFACE
# ============================================================

else:

    st.header("2. Manual Gene Input")

    st.info(
        """
        Enter gene symbols separated by commas or new lines.

        Manual input assumes that the supplied genes already
        represent primary protein-altering mutations.

        The application cannot verify mutation classification
        when only gene symbols are provided.
        """
    )

    manual_gene_text = st.text_area(
        "Enter gene symbols",
        placeholder="Example: TP53, BRCA1, EGFR",
        height=150
    )

    if st.button(
        "Validate and Process Gene Input",
        type="primary"
    ):

        reset_previous_result()

        try:

            if not manual_gene_text.strip():
                raise ValueError(
                    "Please enter at least one gene symbol."
                )

            gene_symbols = [
                item.strip()
                for item in manual_gene_text.replace(
                    "\n", ","
                ).split(",")
                if item.strip()
            ]

            result = (
                preprocessing.preprocess_manual_gene_input(
                    gene_symbols
                )
            )

            st.session_state.preprocessing_result = result

            st.session_state.input_summary = {
                "Input genes": result["input_gene_count"],
                "Known genes": result["known_gene_count"],
                "Unknown genes": result["unknown_gene_count"],
                "Nonzero features": result["nonzero_features"],
                "Feature dimension": result["feature_count"]
            }

            st.session_state.input_warnings = (
                result["warnings"]
            )

            st.session_state.input_source = (
                "Manual gene input"
            )

        except Exception as error:

            st.error(
                f"Input validation failed: {error}"
            )


# ============================================================
# 3. INPUT VALIDATION RESULTS
# ============================================================

result = st.session_state.preprocessing_result

if result is not None:

    st.divider()

    st.header("3. Input Validation Results")

    st.write(
        f"Input source: {st.session_state.input_source}"
    )

    summary = st.session_state.input_summary

    metric_columns = st.columns(3)

    summary_items = list(summary.items())

    for index, (label, value) in enumerate(summary_items):

        with metric_columns[index % 3]:

            st.metric(
                label=label,
                value=value
            )

    # --------------------------------------------------------
    # Unknown gene validation
    # --------------------------------------------------------

    if result["unknown_gene_count"] > 0:

        st.error(
            "Unknown gene symbols detected. "
            "Prediction is blocked until the input is corrected."
        )

        st.write("Unknown gene symbols:")

        st.code(
            "\n".join(result["unknown_genes"])
        )

    # --------------------------------------------------------
    # All-zero vector validation
    # --------------------------------------------------------

    if result["is_all_zero"]:

        st.error(
            """
            The generated feature vector contains no active
            features. Prediction is blocked.

            An all-zero vector does not establish biological
            absence of mutations.
            """
        )

    # --------------------------------------------------------
    # Display warnings
    # --------------------------------------------------------

    if st.session_state.input_warnings:

        st.subheader("Input Warnings")

        for warning in st.session_state.input_warnings:
            st.warning(warning)

    # --------------------------------------------------------
    # Feature vector preview
    # --------------------------------------------------------

    st.subheader("Binary Feature Vector Preview")

    vector = result["feature_vector"]

    feature_names = preprocessing.FEATURE_NAMES

    preview_df = pd.DataFrame({
        "Feature Index": np.arange(20),
        "Gene Symbol": feature_names[:20],
        "Binary Value": vector[:20]
    })

    st.dataframe(
        preview_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "The table displays only the first 20 features. "
        "The complete vector contains 18,506 features."
    )

    # --------------------------------------------------------
    # Input readiness status
    # --------------------------------------------------------

    st.subheader("Input Readiness")

    input_ready = (
        result["unknown_gene_count"] == 0
        and not result["is_all_zero"]
        and result["feature_count"] == 18506
    )

    if input_ready:

        st.success(
            "Input validation passed. "
            "The feature vector is ready for prediction."
        )

    else:

        st.error(
            "Input is not ready for prediction. "
            "Please correct the issues shown above."
        )

    # --------------------------------------------------------
    # Download processed feature vector
    # --------------------------------------------------------

    if input_ready:

        st.subheader("Processed Feature Vector")

        feature_vector_df = pd.DataFrame(
            [vector],
            columns=feature_names
        )

        csv_bytes = feature_vector_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Processed Feature Vector",
            data=csv_bytes,
            file_name="processed_gene_feature_vector.csv",
            mime="text/csv"
        )

    # ========================================================
    # 4. FROZEN ENSEMBLE PREDICTION
    # ========================================================

    st.divider()

    st.header("4. Frozen Ensemble Prediction")

    st.markdown(
        """
        The prediction uses the previously trained and frozen
        Logistic Regression, Extra Trees, and XGBoost models.

        The three probability outputs are combined using
        equal-weight soft voting.
        """
    )

    if input_ready:

        if st.button(
            "Run Frozen Ensemble Prediction",
            type="primary"
        ):

            st.session_state.prediction_result = None
            st.session_state.prediction_error = None

            try:

                with st.spinner(
                    "Loading frozen models and generating prediction..."
                ):

                    frozen_models, frozen_class_order = (
                        get_frozen_models()
                    )

                    prediction = (
                        model_runtime.predict_frozen_ensemble(
                            result,
                            frozen_models
                        )
                    )

                    if frozen_class_order != (
                        model_runtime.load_class_order()
                    ):
                        raise ValueError(
                            "Model class order verification failed."
                        )

                    st.session_state.prediction_result = (
                        prediction
                    )

            except Exception as error:

                st.session_state.prediction_error = str(error)

    else:

        st.info(
            "Prediction is disabled until input validation passes."
        )

    # --------------------------------------------------------
    # Display prediction errors
    # --------------------------------------------------------

    if st.session_state.prediction_error:

        st.error(
            "Prediction failed: "
            + st.session_state.prediction_error
        )

    # --------------------------------------------------------
    # Display prediction results
    # --------------------------------------------------------

    prediction_result = (
        st.session_state.prediction_result
    )

    if prediction_result is not None:

        st.subheader("Prediction Result")

        predicted_class = (
            prediction_result["predicted_class"]
        )

        # Scientific and user-friendly cancer names
        cancer_display_names = {
            "TCGA-BRCA": "Breast Invasive Carcinoma (Breast Cancer)",
            "TCGA-HNSC": "Head and Neck Squamous Cell Carcinoma (Head and Neck Cancer)",
            "TCGA-LGG": "Brain Lower Grade Glioma (Low-Grade Brain Tumor)",
            "TCGA-LUAD": "Lung Adenocarcinoma (Lung Cancer)",
            "TCGA-LUSC": "Lung Squamous Cell Carcinoma (Lung Cancer)",
            "TCGA-PRAD": "Prostate Adenocarcinoma (Prostate Cancer)",
            "TCGA-SKCM": "Skin Cutaneous Melanoma (Skin Cancer)",
            "TCGA-STAD": "Stomach Adenocarcinoma (Stomach Cancer)",
            "TCGA-THCA": "Thyroid Carcinoma (Thyroid Cancer)",
            "TCGA-UCEC": "Uterine Corpus Endometrial Carcinoma (Endometrial Cancer)",
        }

        probability_table = (
            prediction_result["probability_table"].copy()
        )

        predicted_probability = float(
            prediction_result["probabilities"][
                prediction_result["predicted_class_index"]
            ]
        )

        unknown_display_classes = (
            set(probability_table["Cancer_Class"].astype(str))
            - set(cancer_display_names)
        )

        if predicted_class not in cancer_display_names:
            st.error("The predicted class is missing from the display mapping.")
            st.stop()

        if unknown_display_classes:
            st.error(
                "Some probability classes are missing from the display mapping: "
                + ", ".join(sorted(unknown_display_classes))
            )
            st.stop()

        predicted_cancer_name = cancer_display_names[predicted_class]

        result_columns = st.columns(2)

        with result_columns[0]:

            st.metric(
                label="Predicted Cancer Class",
                value=predicted_class
            )

            st.caption(predicted_cancer_name)

        with result_columns[1]:

            st.metric(
                label="Model Probability",
                value=f"{predicted_probability * 100:.2f}%"
            )

        st.caption(
            "Model probability is an output of the research model "
            "and should not be interpreted as clinical certainty."
        )

        st.write(
            "Ensemble method:",
            prediction_result["ensemble_method"]
        )

        # ----------------------------------------------------
        # Class probability chart
        # ----------------------------------------------------

        st.subheader("10-Class Probability Distribution")

        chart_data = probability_table.copy()

        chart_data["Cancer_Display"] = (
            chart_data["Cancer_Class"].map(cancer_display_names)
        )

        chart_data = chart_data.set_index(
            "Cancer_Display"
        )[["Probability"]]

        st.bar_chart(chart_data)

        # ----------------------------------------------------
        # Probability table
        # ----------------------------------------------------

        st.subheader("Class Probability Details")

        display_table = probability_table.copy()

        display_table["Cancer Name"] = (
            display_table["Cancer_Class"].map(cancer_display_names)
        )

        display_table["Probability (%)"] = (
            display_table["Probability"] * 100
        ).round(4)

        display_table = display_table[
            ["Cancer_Class", "Cancer Name", "Probability (%)"]
        ]

        st.dataframe(
            display_table,
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # Download prediction report
        # ----------------------------------------------------

        report_buffer = BytesIO()

        report_table = probability_table.copy()

        report_table["Cancer_Name"] = (
            report_table["Cancer_Class"].map(cancer_display_names)
        )

        report_table = report_table[
            ["Cancer_Class", "Cancer_Name", "Probability"]
        ]

        report_table.to_csv(
            report_buffer,
            index=False
        )

        st.download_button(
            label="Download Prediction Probability Report",
            data=report_buffer.getvalue(),
            file_name="ensemble_prediction_probabilities.csv",
            mime="text/csv"
        )

        st.info(
            """
            This prediction is a research-model classification.
            It is not a confirmed diagnosis and must not guide
            clinical decisions.
            """
        )


# ============================================================
# 5. CURRENT APPLICATION STATUS
# ============================================================

st.divider()

st.header("Application Status")

st.success(
    """
    - Mutation file upload: Available
    - Manual gene input: Available
    - Input validation: Available
    - Binary feature generation: Available
    - Feature vector preview: Available
    - Feature vector download: Available
    - Frozen ensemble prediction: Integrated
    - Ten-class probability display: Integrated
    - Prediction probability download: Integrated
    - Input-specific SHAP explanation: Integrated
    - Input-specific LIME explanation: Integrated
    """
)

st.info("SHAP explanation: Integrated. LIME explanation: Integrated.")

st.caption(
    "Research prototype. Not intended for clinical diagnosis."
)




# ============================================================
# CELL42_SHARED_INPUT_XAI
# SHAP and LIME use the existing validated application input.
# ============================================================

import numpy as _np
import hashlib as _hashlib

from xai_runtime import (
    load_xai_base_resources,
    load_lime_training_background,
    generate_shap_explanation,
    generate_approximate_shap_explanation,
    generate_lime_explanation
)

st.markdown("---")
st.header("Input-Specific Explainable AI")

st.caption(
    "SHAP and LIME use the same validated mutation input "
    "selected above. No second gene-list entry is required."
)

_current_result = st.session_state.get("preprocessing_result")

if _current_result is not None:

    _xai_vector = _np.asarray(
        _current_result["feature_vector"],
        dtype=_np.uint8
    ).reshape(1, -1)

    _xai_fingerprint = _hashlib.sha256(
        _xai_vector.tobytes()
    ).hexdigest()

    if st.session_state.get("cell42_xai_fingerprint") != _xai_fingerprint:

        st.session_state["cell42_xai_fingerprint"] = (
            _xai_fingerprint
        )

        st.session_state.pop("cell42_shap_result", None)
        st.session_state.pop("cell42_approx_shap_result", None)
        st.session_state.pop("cell42_lime_result", None)

    st.success(
        "XAI input ready: using the validated "
        + str(st.session_state.get("input_source", "mutation input"))
    )

    st.caption(
        "Feature count: "
        + str(_xai_vector.shape[1])
        + " | Active mutation genes: "
        + str(int(_xai_vector.sum()))
    )

    st.warning(
        "SHAP may require substantial computation. "
        "LIME uses the complete 3,555-row dense training background "
        "(approximately 263 MB) and 5,000 perturbations. "
        "Run each explanation only when needed."
    )

    _xai_col1, _xai_col2, _xai_col3 = st.columns(3)

    with _xai_col1:
        _run_approx_shap = st.button(
            "Generate Approximate SHAP",
            key="cell42_run_approx_shap"
        )

    with _xai_col2:
        _run_shap = st.button(
            "Generate Full SHAP (slow)",
            key="cell42_run_shap"
        )

    with _xai_col3:
        _run_lime = st.button(
            "Generate LIME Explanation",
            key="cell42_run_lime"
        )

    if _run_approx_shap:
        try:
            with st.spinner(
                "Generating approximate SHAP explanation "
                "using 1,000 sampling evaluations..."
            ):
                if "cell42_xai_resources" not in st.session_state:
                    st.session_state["cell42_xai_resources"] = (
                        load_xai_base_resources()
                    )

                _approx_shap_output = (
                    generate_approximate_shap_explanation(
                        _xai_vector,
                        st.session_state["cell42_xai_resources"],
                        nsamples=1000,
                        random_state=42
                    )
                )

                st.session_state["cell42_approx_shap_result"] = (
                    _approx_shap_output
                )

            st.success(
                "Approximate SHAP explanation generated."
            )

        except Exception as _error:
            st.error(
                "Approximate SHAP generation failed: "
                + str(_error)
            )

    if _run_shap:
        try:
            with st.spinner(
                "Generating full-feature SHAP explanation..."
            ):
                if "cell42_xai_resources" not in st.session_state:
                    st.session_state["cell42_xai_resources"] = (
                        load_xai_base_resources()
                    )

                _shap_output = generate_shap_explanation(
                    _xai_vector,
                    st.session_state["cell42_xai_resources"],
                    max_evals=37013
                )

                st.session_state["cell42_shap_result"] = (
                    _shap_output
                )

            st.success("SHAP explanation generated.")

        except Exception as _error:
            st.error("SHAP generation failed: " + str(_error))

    if _run_lime:
        try:
            with st.spinner(
                "Loading full LIME background and generating "
                "5,000 perturbations..."
            ):
                if "cell42_xai_resources" not in st.session_state:
                    st.session_state["cell42_xai_resources"] = (
                        load_xai_base_resources()
                    )

                if "cell42_lime_background" not in st.session_state:
                    st.session_state["cell42_lime_background"] = (
                        load_lime_training_background()
                    )

                _lime_output = generate_lime_explanation(
                    _xai_vector,
                    st.session_state["cell42_xai_resources"],
                    st.session_state["cell42_lime_background"],
                    num_samples=5000,
                    num_features=20
                )

                st.session_state["cell42_lime_result"] = (
                    _lime_output
                )

            st.success("LIME explanation generated.")

        except Exception as _error:
            st.error("LIME generation failed: " + str(_error))


    def _get_gene_annotation_map():
        import pandas as pd
        from pathlib import Path

        cached_map = st.session_state.get(
            "cell49_gene_annotation_map"
        )

        if cached_map is not None:
            return cached_map

        annotation_path = (
            Path(__file__).resolve().parent.parent
            / "artifacts"
            / "gene_annotations"
            / "gene_annotation_database.csv"
        )

        annotation_df = pd.read_csv(annotation_path).fillna("")

        annotation_map = (
            annotation_df
            .set_index("gene_symbol")
            [["official_gene_name", "simple_description"]]
            .to_dict(orient="index")
        )

        st.session_state["cell49_gene_annotation_map"] = annotation_map
        return annotation_map


    def _find_xai_gene_column(dataframe, annotation_map):
        normalized = {
            str(column).strip().lower().replace(" ", "_"): column
            for column in dataframe.columns
        }

        for candidate in [
            "gene", "gene_symbol", "hugo_symbol",
            "feature", "feature_name"
        ]:
            if candidate in normalized:
                return normalized[candidate]

        best_column = None
        best_matches = 0

        known_symbols = set(annotation_map.keys())

        for column in dataframe.columns:
            values = dataframe[column].astype(str).str.strip()
            matches = int(values.isin(known_symbols).sum())

            if matches > best_matches:
                best_matches = matches
                best_column = column

        if best_matches == 0:
            raise ValueError(
                "Could not identify the gene-symbol column in the explanation table."
            )

        return best_column


    def _enrich_xai_table(explanation_table):
        table = explanation_table.copy()
        annotation_map = _get_gene_annotation_map()

        gene_column = _find_xai_gene_column(
            table,
            annotation_map
        )

        symbols = table[gene_column].astype(str).str.strip()

        official_names = []
        descriptions = []

        for symbol in symbols:
            annotation = annotation_map.get(symbol, {})

            official_names.append(
                annotation.get("official_gene_name", "")
                or "Official name unavailable"
            )

            descriptions.append(
                annotation.get("simple_description", "")
                or "Description unavailable"
            )

        if "Official Gene Name" in table.columns:
            table = table.drop(columns=["Official Gene Name"])

        if "Simple Description" in table.columns:
            table = table.drop(columns=["Simple Description"])

        gene_position = table.columns.get_loc(gene_column)

        table.insert(
            gene_position + 1,
            "Official Gene Name",
            official_names
        )

        table.insert(
            gene_position + 2,
            "Simple Description",
            descriptions
        )

        return table


    def _render_xai_dot_plot(explanation_table, method_name):
        try:
            import altair as alt
            import pandas as pd

            plot_source = _enrich_xai_table(explanation_table)

            normalized_columns = {
                str(column).strip().lower().replace(" ", "_"): column
                for column in plot_source.columns
            }

            gene_column = _find_xai_gene_column(
                plot_source,
                _get_gene_annotation_map()
            )

            contribution_column = None

            for column_name, original_name in normalized_columns.items():
                if (
                    any(term in column_name for term in [
                        "contribution", "shap_value",
                        "lime_weight", "weight"
                    ])
                    and "absolute" not in column_name
                    and "abs_" not in column_name
                ):
                    contribution_column = original_name
                    break

            if contribution_column is None:
                numeric_columns = [
                    column for column in plot_source.columns
                    if pd.api.types.is_numeric_dtype(plot_source[column])
                    and not any(
                        term in str(column).lower()
                        for term in ["rank", "absolute", "abs_"]
                    )
                ]

                if not numeric_columns:
                    raise ValueError(
                        "No contribution column was identified."
                    )

                contribution_column = numeric_columns[0]

            plot_data = pd.DataFrame({
                "Gene Symbol": plot_source[gene_column].astype(str),
                "Official Gene Name": plot_source["Official Gene Name"].astype(str),
                "Simple Description": plot_source["Simple Description"].astype(str),
                "Contribution": pd.to_numeric(
                    plot_source[contribution_column],
                    errors="coerce"
                )
            }).dropna(subset=["Contribution"])

            if plot_data.empty:
                raise ValueError(
                    "No valid contribution values were found."
                )

            plot_data["AbsContribution"] = (
                plot_data["Contribution"].abs()
            )

            chart = alt.Chart(plot_data).mark_circle(
                size=145,
                opacity=0.9
            ).encode(
                x=alt.X(
                    "Contribution:Q",
                    title=f"{method_name} contribution",
                    axis=alt.Axis(
                        grid=True,
                        format=".3f"
                    )
                ),
                y=alt.Y(
                    "Gene Symbol:N",
                    title=None,
                    sort=alt.SortField(
                        field="AbsContribution",
                        order="descending"
                    )
                ),
                color=alt.condition(
                    alt.datum.Contribution >= 0,
                    alt.value("#16803C"),
                    alt.value("#D64545")
                ),
                tooltip=[
                    alt.Tooltip(
                        "Gene Symbol:N",
                        title="Gene Symbol"
                    ),
                    alt.Tooltip(
                        "Official Gene Name:N",
                        title="Official Full Name"
                    ),
                    alt.Tooltip(
                        "Simple Description:N",
                        title="Gene Description"
                    ),
                    alt.Tooltip(
                        "Contribution:Q",
                        title=f"{method_name} value",
                        format=".6f"
                    )
                ]
            ).properties(
                height=max(380, len(plot_data) * 25)
            )

            zero_line = alt.Chart(
                pd.DataFrame({"zero": [0]})
            ).mark_rule(
                color="#777777",
                strokeDash=[5, 4],
                strokeWidth=1.5
            ).encode(
                x="zero:Q"
            )

            st.altair_chart(
                (zero_line + chart).interactive(),
                use_container_width=True
            )

            st.caption(
                "Green dots indicate positive contributions; "
                "red dots indicate negative contributions. "
                "Hover over a dot to view the gene symbol, official "
                "gene name, description, and contribution."
            )

        except Exception as plot_error:
            st.warning(
                f"{method_name} dot plot could not be rendered: "
                + str(plot_error)
            )

    if "cell42_approx_shap_result" in st.session_state:
        _approx_shap_output = st.session_state[
            "cell42_approx_shap_result"
        ]

        st.markdown(
            "### Approximate SHAP — Top 20 gene contributions"
        )
        st.warning(
            "Approximate explanation using SamplingExplainer "
            "with 1,000 samples. This is a separate exploratory "
            "approximation and is not the original full-feature "
            "PermutationExplainer result. Feature independence "
            "is assumed; contributions may vary due to sampling."
        )
        st.caption(
            "Positive values support the predicted class; "
            "negative values oppose it."
        )

        st.write(
            "Predicted class:",
            st.session_state["cell42_xai_resources"]["class_names"][
                _approx_shap_output["predicted_class_index"]
            ]
        )
        st.write(
            "Predicted probability:",
            round(_approx_shap_output["predicted_probability"], 6)
        )
        st.write(
            "Approximate SHAP base value:",
            round(_approx_shap_output["base_value"], 6)
        )
        st.write(
            "Sampling evaluations:",
            _approx_shap_output["nsamples"]
        )

        st.markdown("#### Approximate SHAP Horizontal Dot Plot")
        _render_xai_dot_plot(
            _approx_shap_output["table"],
            "Approximate SHAP"
        )

        _approx_shap_display_table = _enrich_xai_table(
            _approx_shap_output["table"]
        )
        st.dataframe(
            _approx_shap_display_table,
            use_container_width=True
        )
        st.download_button(
            "Download Approximate SHAP results",
            data=_approx_shap_display_table.to_csv(index=False),
            file_name="new_input_approximate_shap_explanation.csv",
            mime="text/csv",
            key="cell42_download_approx_shap"
        )

    if "cell42_shap_result" in st.session_state:
        _shap_output = st.session_state["cell42_shap_result"]

        st.markdown("### SHAP — Top 20 gene contributions")
        st.caption(
            "Positive values support the predicted class; "
            "negative values oppose it."
        )

        st.write(
            "Predicted class:",
            st.session_state["cell42_xai_resources"]["class_names"][
                _shap_output["predicted_class_index"]
            ]
        )

        st.write(
            "SHAP base value:",
            round(_shap_output["base_value"], 6)
        )

        st.markdown("#### SHAP Horizontal Dot Plot")
        _render_xai_dot_plot(
            _shap_output["table"],
            "SHAP"
        )

        _shap_display_table = _enrich_xai_table(
            _shap_output["table"]
        )

        st.dataframe(
            _shap_display_table,
            use_container_width=True
        )

        st.download_button(
            "Download SHAP results",
            data=_shap_display_table.to_csv(index=False),
            file_name="new_input_shap_explanation.csv",
            mime="text/csv",
            key="cell42_download_shap"
        )

    if "cell42_lime_result" in st.session_state:
        _lime_output = st.session_state["cell42_lime_result"]

        st.markdown("### LIME — Top 20 local gene contributions")

        st.write(
            "Predicted class:",
            st.session_state["cell42_xai_resources"]["class_names"][
                _lime_output["predicted_class_index"]
            ]
        )

        st.write(
            "LIME local prediction:",
            round(_lime_output["local_prediction"], 6)
        )

        st.markdown("#### LIME Horizontal Dot Plot")
        _render_xai_dot_plot(
            _lime_output["table"],
            "LIME"
        )

        _lime_display_table = _enrich_xai_table(
            _lime_output["table"]
        )

        st.dataframe(
            _lime_display_table,
            use_container_width=True
        )

        st.download_button(
            "Download LIME results",
            data=_lime_display_table.to_csv(index=False),
            file_name="new_input_lime_explanation.csv",
            mime="text/csv",
            key="cell42_download_lime"
        )

else:
    st.info(
        "Provide a valid mutation file or manual gene input "
        "in Section 1 before generating explanations."
    )

st.caption(
    "Research use only. The model predicts among ten cancer classes "
    "and does not contain a Healthy/Normal class."
)
