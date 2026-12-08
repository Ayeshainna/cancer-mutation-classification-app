
import streamlit as st
import pandas as pd
import numpy as np

from pathlib import Path
from io import BytesIO
import hashlib
import re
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
    "prediction_input_genes": None,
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
    st.session_state.prediction_input_genes = None
    st.session_state.pop("input_explanation", None)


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
# HELPER: IDENTIFY SAMPLES IN AN UPLOADED FILE
# The frozen model classifies ONE tumour sample. A file holding
# several samples must never be merged into one profile.
# ============================================================

SAMPLE_ID_COLUMN = "sample_id"
BARCODE_COLUMN = "Tumor_Sample_Barcode"

# TCGA sample-level barcode: project-TSS-participant-sample type
# and (optional) vial letter, e.g. TCGA-3C-AAAU-01A. Longer aliquot
# barcodes (…-01A-11D-A41F-09) are cut back to this part.
TCGA_SAMPLE_PATTERN = re.compile(
    r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-\d{2}[A-Z]?)(?:-|$)"
)


def normalize_sample_barcode(value):

    text = str(value).strip()
    match = TCGA_SAMPLE_PATTERN.match(text.upper())

    if match:
        return match.group(1)

    return text


MISSING_ID_TEXT = {"", "nan", "none", "null", "na", "n/a", "<na>"}


def _missing_id_mask(series):

    return series.isna() | (
        series.astype(str).str.strip().str.lower().isin(MISSING_ID_TEXT)
    )


def identify_samples(dataframe):
    """Return (sample_ids, source_column).

    sample_ids is a Series with one sample ID per mutation row, or
    None when the file has no sample column. Raises ValueError when
    any row has a missing or blank sample ID: such rows cannot be
    assigned to a sample, so the file is rejected instead of the
    blanks being read as a sample called "nan".
    """

    has_sample_id = SAMPLE_ID_COLUMN in dataframe.columns
    has_barcode = BARCODE_COLUMN in dataframe.columns

    if not has_sample_id and not has_barcode:
        return None, None

    column = SAMPLE_ID_COLUMN if has_sample_id else BARCODE_COLUMN
    values = dataframe[column]
    missing = _missing_id_mask(values)

    if missing.any():
        raise ValueError(
            f"{int(missing.sum())} of {len(values)} mutation rows have a "
            f"missing or blank '{column}'. Every row must name its sample; "
            "fix or remove those rows and upload the file again."
        )

    if has_sample_id:
        sample_ids = values.astype(str).str.strip()
    else:
        sample_ids = values.map(normalize_sample_barcode)

    if has_sample_id and has_barcode:
        barcodes = dataframe[BARCODE_COLUMN]
        present = ~_missing_id_mask(barcodes)
        normalized = barcodes[present].map(normalize_sample_barcode)
        is_tcga = normalized.str.match(TCGA_SAMPLE_PATTERN)
        conflict = (
            normalized[is_tcga]
            != sample_ids[present][is_tcga].str.upper()
        )
        if conflict.any():
            raise ValueError(
                f"{int(conflict.sum())} rows have a '{SAMPLE_ID_COLUMN}' "
                f"that does not match their '{BARCODE_COLUMN}'. "
                "The sample of those rows is ambiguous."
            )

    return sample_ids, column


def file_fingerprint(uploaded_file):

    file_bytes = uploaded_file.getvalue()

    return (
        uploaded_file.name
        + "|"
        + str(len(file_bytes))
        + "|"
        + hashlib.sha256(file_bytes).hexdigest()
    )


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

    # A new, replaced or removed file clears every earlier
    # validation, prediction and explanation result.

    current_fingerprint = (
        file_fingerprint(uploaded_file)
        if uploaded_file is not None
        else None
    )

    if (
        st.session_state.get("uploaded_file_fingerprint")
        != current_fingerprint
    ):

        reset_previous_result()

        st.session_state.uploaded_file_fingerprint = (
            current_fingerprint
        )
        st.session_state.uploaded_dataframe = None
        st.session_state.uploaded_sample_ids = None
        st.session_state.uploaded_sample_column = None
        st.session_state.uploaded_read_error = None
        st.session_state.selected_sample_id = None

        if uploaded_file is not None:

            try:
                _dataframe = read_uploaded_mutation_file(
                    uploaded_file
                )
                _sample_ids, _sample_column = identify_samples(
                    _dataframe
                )
                st.session_state.uploaded_dataframe = _dataframe
                st.session_state.uploaded_sample_ids = _sample_ids
                st.session_state.uploaded_sample_column = (
                    _sample_column
                )
            except Exception as error:
                st.session_state.uploaded_read_error = str(error)

    if uploaded_file is not None:

        st.caption(
            f"Selected file: {uploaded_file.name}"
        )

        file_dataframe = st.session_state.uploaded_dataframe
        sample_ids = st.session_state.uploaded_sample_ids
        key_suffix = st.session_state.uploaded_file_fingerprint[-16:]

        selected_sample = None
        ready_to_validate = False

        if st.session_state.uploaded_read_error:

            st.error(
                "Input validation failed: "
                + st.session_state.uploaded_read_error
            )

        elif sample_ids is None:

            st.warning(
                "This file has no sample identifier column "
                f"('{SAMPLE_ID_COLUMN}' or '{BARCODE_COLUMN}'). "
                f"All {len(file_dataframe)} mutation rows will be "
                "treated as ONE tumour sample. If the file holds "
                "mutations from more than one sample, the prediction "
                "will be meaningless."
            )

            ready_to_validate = st.checkbox(
                "I confirm that every mutation in this file comes "
                "from a single tumour sample.",
                value=False,
                key="single_sample_confirm_" + key_suffix
            )

        else:

            sample_counts = sample_ids.value_counts(sort=False)

            if len(sample_counts) > 1:

                st.warning(
                    f"This file contains {len(sample_counts)} different "
                    "samples. The model classifies one tumour sample at "
                    "a time, so samples are never merged. Select the "
                    "sample to classify."
                )

                selected_sample = st.selectbox(
                    "Select sample to classify",
                    list(sample_counts.index),
                    format_func=lambda sample: (
                        f"{sample}  "
                        f"({int(sample_counts[sample])} mutation records)"
                    ),
                    key="sample_selector_" + key_suffix
                )

            else:

                selected_sample = sample_counts.index[0]

                st.caption(f"Sample ID: {selected_sample}")

            ready_to_validate = True

            if (
                st.session_state.selected_sample_id
                != selected_sample
            ):
                reset_previous_result()
                st.session_state.selected_sample_id = (
                    selected_sample
                )

        if st.button(
            "Validate and Process Uploaded File",
            type="primary",
            disabled=not ready_to_validate
        ):

            reset_previous_result()

            try:

                input_dataframe = file_dataframe

                if selected_sample is not None:
                    input_dataframe = (
                        file_dataframe.loc[
                            sample_ids == selected_sample
                        ].reset_index(drop=True)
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
                    f"{uploaded_file.name} | sample {selected_sample}"
                    if selected_sample is not None
                    else f"{uploaded_file.name} | whole file "
                    "(confirmed single sample)"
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

        # Suggest exact feature names that differ only in letter case.
        # The input itself is not changed; the user must correct it.
        _upper_lookup = {
            gene.upper(): gene for gene in preprocessing.FEATURE_NAMES
        }
        _suggestions = {
            gene: _upper_lookup[gene.upper()]
            for gene in result["unknown_genes"]
            if gene.upper() in _upper_lookup
        }
        if _suggestions:
            st.info(
                "Possible case corrections (gene symbols are case-sensitive): "
                + ", ".join(
                    f"{given} -> {known}"
                    for given, known in _suggestions.items()
                )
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
        width="stretch",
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
            st.session_state.prediction_input_genes = None
            st.session_state.pop("input_explanation", None)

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

                    # Record exactly which processed input was predicted,
                    # so an explanation can be tied to it.
                    st.session_state.prediction_input_genes = (
                        np.flatnonzero(
                            result["feature_vector"]
                        ).tolist()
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
            width="stretch",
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
# 5. EXPLAINABLE AI: FINAL VERIFIED RESEARCH OUTPUTS
# ------------------------------------------------------------
# This section only DISPLAYS pre-computed, checksum-verified
# outputs from the final research runs:
#   SHAP run p4fb_20261120T195743Z (global importance)
#   LIME run lime216B_20261121T192523Z (local explanations)
# No SHAP or LIME value is computed for user input here.
# ============================================================

import final_xai_artifacts as final_xai

# Remove results left by the earlier in-app explainers, if a browser
# session still holds them, so they can never be displayed again.
for _legacy_key in [
    "cell42_xai_fingerprint",
    "cell42_xai_resources",
    "cell42_lime_background",
    "cell42_shap_result",
    "cell42_approx_shap_result",
    "cell42_lime_result",
]:
    st.session_state.pop(_legacy_key, None)


@st.cache_data(show_spinner=False)
def _cached_global_shap(manifest_sha):
    # manifest_sha is part of the cache key: a changed artifact set
    # gives a new key, so cached tables cannot go stale.
    final_xai.verify_manifest()
    return final_xai.load_global_shap()


@st.cache_data(show_spinner=False)
def _cached_lime(manifest_sha):
    final_xai.verify_manifest()
    return final_xai.load_lime()


@st.cache_data(show_spinner=False)
def _cached_gene_annotations():
    annotation_path = (
        PROJECT_ROOT / "artifacts" / "gene_annotations"
        / "gene_annotation_database.csv"
    )
    annotations = pd.read_csv(annotation_path).fillna("")
    return (
        annotations.set_index("gene_symbol")
        [["official_gene_name", "simple_description"]]
        .to_dict(orient="index")
    )


def _add_gene_names(table, gene_column):
    try:
        annotations = _cached_gene_annotations()
    except Exception:
        return table
    table = table.copy()
    position = table.columns.get_loc(gene_column) + 1
    table.insert(
        position,
        "Official Gene Name",
        [
            annotations.get(str(g), {}).get("official_gene_name", "")
            or "Official name unavailable"
            for g in table[gene_column]
        ],
    )
    return table


def _dot_plot(table, gene_column, value_column, axis_title, signed):
    import altair as alt

    plot_data = table[[gene_column, value_column]].rename(
        columns={gene_column: "Gene", value_column: "Value"}
    )
    plot_data["Order"] = plot_data["Value"].abs()

    if signed:
        color = alt.condition(
            alt.datum.Value >= 0,
            alt.value("#16803C"),
            alt.value("#D64545"),
        )
    else:
        color = alt.value("#2F5D8A")

    chart = alt.Chart(plot_data).mark_circle(size=140, opacity=0.9).encode(
        x=alt.X("Value:Q", title=axis_title, axis=alt.Axis(format=".4f")),
        y=alt.Y(
            "Gene:N",
            title=None,
            sort=alt.SortField(field="Order", order="descending"),
        ),
        color=color,
        tooltip=[
            alt.Tooltip("Gene:N"),
            alt.Tooltip("Value:Q", format=".6f", title=axis_title),
        ],
    ).properties(height=max(300, 24 * len(plot_data)))

    if signed:
        zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(
            color="#777777", strokeDash=[5, 4]
        ).encode(x="zero:Q")
        chart = zero + chart

    st.altair_chart(chart, width="stretch")


# ============================================================
# 5. EXPLANATION OF THIS PREDICTION (input-specific SHAP and LIME)
# ============================================================

import input_xai_ui

st.divider()

_current_result = st.session_state.preprocessing_result
input_xai_ui.render(
    models_getter=get_frozen_models,
    prediction_result=st.session_state.prediction_result,
    predicted_genes=st.session_state.prediction_input_genes,
    current_genes=(
        np.flatnonzero(_current_result["feature_vector"]).tolist()
        if _current_result is not None and "feature_vector" in _current_result
        else None
    ),
    feature_names=preprocessing.FEATURE_NAMES,
    class_names=model_runtime.EXPECTED_CLASSES,
    dot_plot=_dot_plot,
    add_gene_names=_add_gene_names,
)


# ============================================================
# 6. RESEARCH RESULTS: PRE-COMPUTED, TRAINING SAMPLES ONLY
# ============================================================

st.divider()

st.header("6. Research Results (Training Samples, Not Your Input)")

st.info(
    """
    **These are not explanations of your input.** This section shows
    pre-computed results from the final research analysis. They describe how
    the frozen ensemble behaved on **training samples** from the study. Your own
    prediction is explained in Section 5.

    **SHAP and LIME used different samples.** Research SHAP explained 100
    training samples; research LIME explained 216 other training samples
    (sample overlap: 0).

    **Model behaviour, not biology.** A high SHAP or LIME value shows that the
    model relied on a gene. It does not prove that the gene is a cancer driver
    or that it causes the cancer type.
    """
)

try:
    _manifest = final_xai.verify_manifest()
    _manifest_sha = final_xai.sha256_of(final_xai.MANIFEST_PATH)
    final_xai.assert_no_legacy_xai()
    _xai_ready = True
except Exception as _manifest_error:
    _xai_ready = False
    st.error(
        "The final SHAP/LIME artifacts could not be verified, so no "
        "explanations are shown. Prediction is not affected. "
        f"Reason: {_manifest_error}"
    )

if _xai_ready:

    st.caption(
        f"Artifact set: SHAP run {final_xai.SHAP_RUN_ID} | LIME run "
        f"{final_xai.LIME_RUN_ID} | manifest SHA-256 {_manifest_sha[:12]}…"
    )

    _tab_global, _tab_lime = st.tabs([
        "Research: global SHAP importance",
        "Research: LIME class summaries (training samples, not your input)",
    ])

    # --------------------------------------------------------
    # Global SHAP
    # --------------------------------------------------------

    with _tab_global:

        try:
            _shap_per_config, _shap_summary = _cached_global_shap(_manifest_sha)
        except Exception as _shap_error:
            _shap_summary = None
            st.error(
                "Global SHAP results failed verification and are not shown. "
                f"Reason: {_shap_error}"
            )

        if _shap_summary is not None:

            st.markdown(
                f"""
                **Global SHAP importance** (run `{final_xai.SHAP_RUN_ID}`).

                - Ensemble SHAP for HYBRID-1 is the equal average of the member
                  models' SHAP values (logistic regression, Extra Trees, XGBoost).
                - 100 training samples were explained, ten per cancer class.
                - Three class-balanced background sets were used (FB_BG-1_s1,
                  FB_BG-1_s2, FB_BG-1_s3). Results are shown per background and
                  as their mean.
                - Importance is the mean absolute SHAP value over all explained
                  samples and all ten class outputs. It has no sign: it shows
                  how strongly the model used a gene, not in which direction.
                """
            )

            st.caption(
                "Provenance: conditionally verified. The file's contents match "
                "the producing notebook's saved output and the thesis values, and "
                "it derives from the checksum-verified SHAP run; however, no "
                "checksum was recorded when it was created. The SHA-256 checked "
                "by this app was generated afterwards for integrity tracking."
            )

            _view = st.radio(
                "Background",
                ["Mean of three balanced backgrounds"]
                + final_xai.BALANCED_SHAP_CONFIGS,
                horizontal=True,
                key="final_shap_background",
            )

            _top_n = st.slider(
                "Number of genes", 10, 50, 20, step=5, key="final_shap_top_n"
            )

            if _view == "Mean of three balanced backgrounds":
                _shap_view = _shap_summary.head(_top_n)[[
                    "rank_3bg_mean", "gene_symbol", "mean_abs_shap_3bg",
                    "rank_FB_BG-1_s1", "rank_FB_BG-1_s2", "rank_FB_BG-1_s3",
                    "explained_samples_with_mutation",
                ]].rename(columns={
                    "rank_3bg_mean": "Rank",
                    "gene_symbol": "Gene",
                    "mean_abs_shap_3bg": "Mean |SHAP| (3 backgrounds)",
                    "rank_FB_BG-1_s1": "Rank s1",
                    "rank_FB_BG-1_s2": "Rank s2",
                    "rank_FB_BG-1_s3": "Rank s3",
                    "explained_samples_with_mutation":
                        "Explained samples with this mutation (of 100)",
                })
                _value_col = "Mean |SHAP| (3 backgrounds)"
            else:
                _shap_view = (
                    _shap_per_config[_shap_per_config["config"] == _view]
                    .sort_values("rank")
                    .head(_top_n)
                    .assign(
                        mutated_samples=lambda d: d["nonzero_mutated_records"] // 10
                    )
                    [["rank", "gene_symbol", "mean_abs_shap", "mutated_samples"]]
                    .rename(columns={
                        "rank": "Rank",
                        "gene_symbol": "Gene",
                        "mean_abs_shap": f"Mean |SHAP| ({_view})",
                        "mutated_samples":
                            "Explained samples with this mutation (of 100)",
                    })
                )
                _value_col = f"Mean |SHAP| ({_view})"

            for _rank_col in ["Rank s1", "Rank s2", "Rank s3"]:
                if _rank_col in _shap_view.columns:
                    _shap_view[_rank_col] = _shap_view[_rank_col].astype("Int64")

            _dot_plot(_shap_view, "Gene", _value_col, "Mean |SHAP|", signed=False)

            st.dataframe(
                _add_gene_names(_shap_view, "Gene"),
                width="stretch",
                hide_index=True,
            )

            st.warning(
                """
                **How to read this.** IDH1, TP53 and BRAF ranked first to third
                under every balanced background, followed by PIK3CA; below these,
                ranks change between backgrounds. Only 10 of the 100 explained
                samples carried an IDH1 mutation: most of IDH1's attribution comes
                from samples without the mutation, where its absence helps the
                model rule classes in or out. High importance therefore reflects
                model behaviour, not biological causality or driver status.
                Logistic regression and XGBoost SHAP values are Monte-Carlo
                estimates (R = 50 orderings) whose convergence was not
                established.
                """
            )

            # Where do the user's validated genes sit in the global ranking?
            _user_result = st.session_state.get("preprocessing_result")
            if (
                _user_result is not None
                and _user_result.get("known_gene_count", 0) > 0
            ):
                _user_vector = np.asarray(_user_result["feature_vector"])
                _user_genes = [
                    preprocessing.FEATURE_NAMES[i]
                    for i in np.flatnonzero(_user_vector)
                ]
                _lookup = _shap_summary.set_index("gene_symbol")
                _rows = []
                for _gene in _user_genes:
                    if _gene in _lookup.index:
                        _rows.append({
                            "Gene": _gene,
                            "Global rank (3-background mean)":
                                int(_lookup.loc[_gene, "rank_3bg_mean"]),
                            "Mean |SHAP| (3 backgrounds)":
                                float(_lookup.loc[_gene, "mean_abs_shap_3bg"]),
                        })
                    else:
                        _rows.append({
                            "Gene": _gene,
                            "Global rank (3-background mean)": None,
                            "Mean |SHAP| (3 backgrounds)": 0.0,
                        })
                with st.expander(
                    f"Where your {len(_user_genes)} input gene(s) rank in global SHAP",
                    expanded=False,
                ):
                    st.caption(
                        "This is a lookup in the global research ranking. It is "
                        "not an explanation of your prediction. A gene without a "
                        "rank received exactly zero attribution in the research run."
                    )
                    st.dataframe(
                        pd.DataFrame(_rows).sort_values(
                            "Mean |SHAP| (3 backgrounds)", ascending=False
                        ),
                        width="stretch",
                        hide_index=True,
                    )

            st.download_button(
                "Download global SHAP ranking (3 balanced backgrounds)",
                data=_shap_summary.to_csv(index=False),
                file_name=f"global_shap_{final_xai.SHAP_RUN_ID}.csv",
                mime="text/csv",
                key="download_final_global_shap",
            )

    # --------------------------------------------------------
    # LIME
    # --------------------------------------------------------

    with _tab_lime:

        try:
            _lime = _cached_lime(_manifest_sha)
        except Exception as _lime_error:
            _lime = None
            st.error(
                "LIME results failed verification and are not shown. "
                f"Reason: {_lime_error}"
            )

        if _lime is not None:

            _metrics = _lime["metrics"]

            st.markdown(
                f"""
                **Research LIME on training samples. This is NOT an explanation of your input.** (run `{final_xai.LIME_RUN_ID}`,
                protocol LIME-S2-PILOT-v6, Option B).

                - **Local**, not global: each explanation describes one training
                  sample only.
                - Perturbation removes some of the sample's own mutations (never
                  adds new ones). A weighted ridge surrogate is fitted to the
                  ensemble's probability for its predicted class.
                - A **positive** coefficient means that, in the local surrogate,
                  keeping that mutation raises the predicted-class probability; a
                  **negative** coefficient means it lowers it.
                - Sample accounting: **{final_xai.LIME_EXPLAINED}** explained,
                  **{final_xai.LIME_ELIGIBLE}** eligible after quality checks,
                  **{final_xai.LIME_USED}** eligible and correctly classified.
                  The class summaries below use these {final_xai.LIME_USED} samples.
                """
            )

            _counts = pd.DataFrame({
                "Explained": _metrics.groupby("true_class").size(),
                "Eligible": _metrics.groupby("true_class")[
                    "strong_gene_level_evidence_eligible"].sum(),
                "Used (eligible and correct)": _metrics.groupby("true_class")[
                    "used_in_final_analysis"].sum(),
            }).astype(int)
            _counts.index.name = "Cancer class"
            with st.expander("Sample accounting by cancer class"):
                st.dataframe(_counts, width="stretch")

            _lime_classes = [
                c for c in _lime["class_names"]
                if c in set(_metrics.loc[_metrics["used_in_final_analysis"], "true_class"])
            ]
            _lime_class = st.selectbox(
                "Cancer class", _lime_classes, key="final_lime_class"
            )

            st.subheader(f"Class-level LIME summary: {_lime_class}")
            _class_summary = final_xai.lime_class_gene_summary(_lime, _lime_class)
            if _class_summary.empty:
                st.info(
                    "No gene in this class met the audited reporting rule "
                    "(in the top-k of at least two samples)."
                )
            else:
                st.dataframe(_class_summary, width="stretch", hide_index=True)
            if _lime_class == "TCGA-SKCM":
                st.warning("SKCM has only 4 samples: no gene ranking is supported.")
            elif _lime_class == "TCGA-THCA":
                st.warning("THCA (8 samples): BRAF is the only sufficiently supported signal.")
            elif _lime_class == "TCGA-PRAD":
                st.warning("PRAD: SPOP is the only recurring signal.")
            elif _lime_class in ("TCGA-LGG", "TCGA-UCEC"):
                st.warning(
                    "Lower seed stability for this class; only the dominant genes "
                    "should be emphasised."
                )
            st.caption(
                "Evidence tiers come from the audited LIME results table: "
                "SUPPORTED = in the top-k of at least 4 samples with a consistent "
                "sign; DESCRIPTIVE_LOW_N = 2 or 3 samples. Coefficients describe "
                "classifier reliance, not mutation function or driver status."
            )

            st.caption(
                "Per-sample research LIME explanations of individual training "
                "samples are not displayed, so they cannot be mistaken for an "
                "explanation of your input. They remain in the verified artifact files."
            )


# ============================================================
# 7. CURRENT APPLICATION STATUS
# ============================================================

st.divider()

st.header("Application Status")

st.success(
    """
    - Mutation file upload: Available
    - Manual gene input: Available
    - Input validation: Available
    - Binary feature generation: Available
    - Feature vector preview and download: Available
    - Frozen ensemble prediction (HYBRID-1): Available
    - Ten-class probability display and download: Available
    - SHAP for your input: Shapley values over the input's mutated genes vs. no mutations (exact up to 14 genes, Monte Carlo above)
    - LIME for your input: research protocol LIME-S2-PILOT-v6 (removal-only), up to 1,000 mutated genes
    - Research global SHAP importance (run p4fb_20261120T195743Z, training samples): Pre-computed
    - Research LIME class summaries (run lime216B_20261121T192523Z, training samples): Pre-computed
    """
)

st.caption(
    "Research use only. The model predicts among ten cancer classes "
    "and does not contain a Healthy/Normal class. Not intended for "
    "clinical diagnosis."
)
