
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


st.divider()

st.header("5. Explainable AI: Final Research Results")

st.info(
    """
    **What this section shows.** Pre-computed explanations from the final
    research analysis of the frozen HYBRID-1 ensemble. They describe how the
    model behaved on **training samples** from the study.

    **What it does not show.** It does not explain the prediction for the genes
    you entered above. The application does not compute SHAP or LIME for new
    input, because no validated explanation exists for arbitrary inputs.

    **SHAP and LIME used different samples.** SHAP explained 100 training
    samples; LIME explained 216 other training samples (sample overlap: 0).
    They are not paired explanations of the same samples.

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

    _tab_global, _tab_local_shap, _tab_lime = st.tabs([
        "Global SHAP importance",
        "Local SHAP",
        "Research LIME: training samples (not your input)",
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
    # Local SHAP: not available
    # --------------------------------------------------------

    with _tab_local_shap:

        st.warning(
            """
            **Local (per-sample) SHAP explanations are not shown.**

            The approved per-sample SHAP values for the 100 explained training
            samples are stored in files of 41 MB to 192 MB that could not be
            transferred and verified for this version of the application.
            They have not been regenerated, and no substitute is shown.

            The earlier "Full SHAP" and "Approximate SHAP" buttons computed new,
            unvalidated explanations for arbitrary input with a different method
            and background than the research. They have been removed.
            """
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
                  Only these {final_xai.LIME_USED} are available below.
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

            st.subheader("Research training sample (not your input)")
            st.warning(
                "The sample below is a training sample from the research run. "
                "Its class, probability and genes belong to that sample, not "
                "to the prediction you received above."
            )
            _class_samples = _metrics[
                _metrics["used_in_final_analysis"]
                & (_metrics["true_class"] == _lime_class)
            ].sort_values("sample_id")
            _sample_id = st.selectbox(
                f"Training sample ({len(_class_samples)} in {_lime_class})",
                _class_samples["sample_id"].tolist(),
                key="final_lime_sample",
            )

            _sample_meta, _sample_rows = final_xai.lime_sample_explanation(
                _lime, _sample_id
            )

            _meta_cols = st.columns(4)
            _meta_cols[0].metric("Training sample class", _sample_meta["true_class"])
            _meta_cols[1].metric(
                "Training sample probability",
                f"{float(_sample_meta['f_x']) * 100:.2f}%",
            )
            _meta_cols[2].metric("Mutated genes (m)", int(_sample_meta["m"]))
            _meta_cols[3].metric(
                "Surrogate held-out R²", f"{float(_sample_meta['D7_heldout_R2']):.3f}"
            )
            st.caption(
                f"Top-k for this sample: k = {int(_sample_meta['k'])}. "
                f"Mean top-k Jaccard across three seeds: "
                f"{float(_sample_meta['D6_mean_jaccard']):.3f}."
            )

            _lime_top_n = st.slider(
                "Genes to show", 5, max(5, min(30, len(_sample_rows))),
                min(15, max(5, len(_sample_rows))), key="final_lime_top_n",
            ) if len(_sample_rows) > 5 else len(_sample_rows)

            _lime_view = _sample_rows.head(_lime_top_n)[[
                "rank_abs", "gene", "coef_primary", "in_topk",
            ]].rename(columns={
                "rank_abs": "Rank by |coefficient|",
                "gene": "Gene",
                "coef_primary": "LIME coefficient",
                "in_topk": "In top-k",
            })

            _dot_plot(_lime_view, "Gene", "LIME coefficient",
                      "LIME coefficient (local)", signed=True)
            st.dataframe(
                _add_gene_names(_lime_view, "Gene"),
                width="stretch",
                hide_index=True,
            )
            st.caption(
                "Green: keeping the mutation raises the predicted-class "
                "probability in the local surrogate. Red: it lowers it. Only "
                "the sample's own mutated genes have coefficients; genes that are "
                "not mutated in this sample were not perturbed."
            )
            st.download_button(
                "Download this sample's LIME coefficients",
                data=_sample_rows[[
                    "sample_id", "gene", "gene_index", "coef_primary",
                    "rank_abs", "in_topk",
                ]].to_csv(index=False),
                file_name=f"lime_{final_xai.LIME_RUN_ID}_{_sample_id}.csv",
                mime="text/csv",
                key="download_final_lime_sample",
            )


# ============================================================
# 6. CURRENT APPLICATION STATUS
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
    - Global SHAP importance (final run p4fb_20261120T195743Z): Pre-computed research output
    - LIME local explanations (final run lime216B_20261121T192523Z, 195 samples): Pre-computed research output
    - Local SHAP: Not available in this version
    - SHAP/LIME for user input: Not provided (no validated explanation exists)
    """
)

st.caption(
    "Research use only. The model predicts among ten cancer classes "
    "and does not contain a Healthy/Normal class. Not intended for "
    "clinical diagnosis."
)
