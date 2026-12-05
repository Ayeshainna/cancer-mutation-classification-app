"""Read-only loader for the final, approved SHAP and LIME research outputs.

Nothing in this module computes an explanation. It loads pre-computed
research outputs, checks their SHA-256 against pinned values, checks the
gene and sample mappings, and returns tables for display.

Any failed check raises ArtifactIntegrityError. The app then hides that
section and shows the reason; prediction is not affected.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_XAI_DIR = PROJECT_ROOT / "artifacts" / "final_xai"
MANIFEST_PATH = FINAL_XAI_DIR / "FINAL_XAI_MANIFEST.json"
FEATURE_ORDER_PATH = (
    PROJECT_ROOT / "models" / "day6_step6M_final_ensemble" / "feature_order.csv"
)
CLASS_ORDER_PATH = (
    PROJECT_ROOT / "models" / "day6_step6M_final_ensemble" / "class_order.json"
)

SHAP_RUN_ID = "p4fb_20261120T195743Z"
LIME_RUN_ID = "lime216B_20261121T192523Z"

SHAP_GLOBAL_FILE = "shap_p4fb_20261120T195743Z/Ensemble_global_importance.csv"
LIME_METRICS_FILE = (
    "lime216B_20261121T192523Z/lime216B_20261121T192523Z_per_sample_metrics.csv"
)
LIME_COEF_FILE = (
    "lime216B_20261121T192523Z/"
    "lime216B_20261121T192523Z_surrogate_coefficients_all_genes.csv"
)
LIME_REPORT_FILE = (
    "lime216B_20261121T192523Z/lime216B_20261121T192523Z_full216_optionB_report.json"
)
LIME_TABLES_FILE = "lime216B_20261121T192523Z/LIME_Corrected_Results_Tables_v1.csv"

# Pinned SHA-256 values. They are repeated in FINAL_XAI_MANIFEST.json;
# both must agree with the file bytes.
PINNED_SHA256 = {
    SHAP_GLOBAL_FILE: (
        "afc5595112fbe51715304404f1c228bc5c180d548893a78bddeadd1a0be24bc6"
    ),
    LIME_METRICS_FILE: (
        "29ceb4fa9f6832500ec6342ee873b77463a572310557ba7b1ad1fe627b8ecbc0"
    ),
    LIME_COEF_FILE: (
        "702fe2f58378bb38b6eea228eca159063274858b50ab78d681d7ee34f1aa7fd3"
    ),
    LIME_REPORT_FILE: (
        "9c1eadd7bc8af3bdf6530e93be42fc83e902c12e360fc9bed9e2901890bdff69"
    ),
    LIME_TABLES_FILE: (
        "23f668f510b10dfdf5164ec5d2a4cd8265fc2360871a1492024a27808616a01a"
    ),
}

FEATURE_ORDER_SHA256 = (
    "f43a8d305c8c1ab913c8d4cb40f8ce87d165c5f7b9312d68b35cf3f47a9b4211"
)
CLASS_ORDER_SHA256 = (
    "719898ea77579f1c67bc3efec307d50777324566176d3034a2d5a8fd35a9b0a1"
)

BALANCED_SHAP_CONFIGS = ["FB_BG-1_s1", "FB_BG-1_s2", "FB_BG-1_s3"]
EXCLUDED_SHAP_CONFIGS = ["FB_BG-3"]

EXPECTED_FEATURES = 18506
SHAP_EXPLAINED_SAMPLES = 100
SHAP_CLASSES = 10

LIME_EXPLAINED = 216
LIME_ELIGIBLE = 208
LIME_USED = 195

# Files from the earlier, invalid in-app explanation code. They must not
# be present in a deployment of this version.
LEGACY_XAI_PATHS = [
    PROJECT_ROOT / "app" / "xai_runtime.py",
    PROJECT_ROOT / "artifacts" / "xai_background_20261116_192105",
]


class ArtifactIntegrityError(RuntimeError):
    """A final XAI artifact is missing, altered or inconsistent."""


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition, message):
    if not condition:
        raise ArtifactIntegrityError(message)


def _verified_path(relative_name, base_dir=None):
    base_dir = Path(base_dir) if base_dir is not None else FINAL_XAI_DIR
    path = base_dir / relative_name
    _require(path.is_file(), f"Missing final XAI file: {relative_name}")
    actual = sha256_of(path)
    expected = PINNED_SHA256[relative_name]
    _require(
        actual == expected,
        f"SHA-256 mismatch for {relative_name}: expected {expected[:12]}..., "
        f"found {actual[:12]}...",
    )
    return path


def verify_manifest(base_dir=None):
    """Check that the manifest exists and agrees with the pinned values."""
    base_dir = Path(base_dir) if base_dir is not None else FINAL_XAI_DIR
    manifest_path = base_dir / "FINAL_XAI_MANIFEST.json"
    _require(manifest_path.is_file(), "Missing FINAL_XAI_MANIFEST.json")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    _require(manifest["shap"]["run_id"] == SHAP_RUN_ID, "SHAP run ID mismatch.")
    _require(manifest["lime"]["run_id"] == LIME_RUN_ID, "LIME run ID mismatch.")

    listed = {}
    listed.update(manifest["shap"]["files"])
    listed.update(manifest["lime"]["files"])
    _require(
        set(listed) == set(PINNED_SHA256),
        "Manifest file list differs from the pinned file list.",
    )
    for name, entry in listed.items():
        _require(
            entry["sha256"] == PINNED_SHA256[name],
            f"Manifest SHA-256 differs from pinned value for {name}.",
        )
    _require(
        manifest["frozen_model"]["sha256"]["feature_order.csv"]
        == FEATURE_ORDER_SHA256,
        "Manifest feature-order hash mismatch.",
    )
    _require(
        manifest["frozen_model"]["sha256"]["class_order.json"]
        == CLASS_ORDER_SHA256,
        "Manifest class-order hash mismatch.",
    )
    return manifest


def load_feature_map():
    _require(
        sha256_of(FEATURE_ORDER_PATH) == FEATURE_ORDER_SHA256,
        "feature_order.csv does not match the research feature order.",
    )
    table = pd.read_csv(FEATURE_ORDER_PATH)
    _require(len(table) == EXPECTED_FEATURES, "Unexpected feature count.")
    _require(
        table["column_index"].tolist() == list(range(EXPECTED_FEATURES)),
        "Feature index order is not 0..18505.",
    )
    return dict(zip(table["column_index"].astype(int), table["gene_symbol"].astype(str)))


def load_class_names():
    _require(
        sha256_of(CLASS_ORDER_PATH) == CLASS_ORDER_SHA256,
        "class_order.json does not match the research class order.",
    )
    with open(CLASS_ORDER_PATH, "r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    return [mapping[str(i)] for i in range(10)]


def assert_no_legacy_xai():
    present = [str(p.relative_to(PROJECT_ROOT)) for p in LEGACY_XAI_PATHS if p.exists()]
    _require(
        not present,
        "Legacy in-app explanation files are present: " + ", ".join(present),
    )


# ------------------------------------------------------------------
# SHAP (global, run p4fb_20261120T195743Z)
# ------------------------------------------------------------------

def load_global_shap(base_dir=None):
    """Return (per_config, summary) for the three balanced backgrounds.

    per_config: one row per (config, gene) with non-zero attribution.
    summary: one row per gene with the mean over the three backgrounds
    (genes absent from a background count as exact zeros, as documented
    in the run README) and the rank under each background.
    """
    feature_map = load_feature_map()
    path = _verified_path(SHAP_GLOBAL_FILE, base_dir)
    table = pd.read_csv(path)

    expected_columns = [
        "config", "gene_index", "gene_symbol", "mean_abs_shap",
        "mean_signed_shap", "nonzero_count", "samples_with_nonzero_phi",
        "nonzero_mutated_records", "nonzero_nonmutated_records",
    ]
    _require(list(table.columns) == expected_columns, "Unexpected SHAP columns.")
    _require(
        set(table["config"]) == set(BALANCED_SHAP_CONFIGS + EXCLUDED_SHAP_CONFIGS),
        "Unexpected SHAP background configurations.",
    )

    table = table[table["config"].isin(BALANCED_SHAP_CONFIGS)].copy()

    _require(
        table["gene_index"].between(0, EXPECTED_FEATURES - 1).all(),
        "SHAP gene index out of range.",
    )
    mapped = table["gene_index"].map(feature_map)
    _require(
        (mapped == table["gene_symbol"]).all(),
        "SHAP gene_index -> gene_symbol does not match feature_order.csv.",
    )
    _require(
        not table.duplicated(["config", "gene_index"]).any(),
        "Duplicate SHAP rows.",
    )
    _require(
        np.isfinite(table["mean_abs_shap"]).all()
        and (table["mean_abs_shap"] >= 0).all(),
        "Invalid SHAP magnitudes.",
    )
    _require(
        (table["nonzero_count"] <= SHAP_EXPLAINED_SAMPLES * SHAP_CLASSES).all()
        and (table["samples_with_nonzero_phi"] <= SHAP_EXPLAINED_SAMPLES).all(),
        "SHAP counts exceed 100 samples x 10 classes.",
    )
    _require(
        (
            table["nonzero_mutated_records"] + table["nonzero_nonmutated_records"]
            == table["nonzero_count"]
        ).all(),
        "SHAP record counts are inconsistent.",
    )
    _require(
        (table["nonzero_mutated_records"] % SHAP_CLASSES == 0).all(),
        "Mutated-record counts are not whole samples.",
    )

    table["rank"] = (
        table.groupby("config")["mean_abs_shap"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    wide = table.pivot(index="gene_index", columns="config", values="mean_abs_shap")
    wide = wide.reindex(columns=BALANCED_SHAP_CONFIGS).fillna(0.0)
    ranks = table.pivot(index="gene_index", columns="config", values="rank")
    ranks = ranks.reindex(columns=BALANCED_SHAP_CONFIGS)

    mutated = (
        table.groupby("gene_index")["nonzero_mutated_records"].max() // SHAP_CLASSES
    )

    summary = pd.DataFrame({
        "gene_index": wide.index.astype(int),
        "gene_symbol": [feature_map[int(i)] for i in wide.index],
        "mean_abs_shap_3bg": wide.mean(axis=1).values,
        "rank_FB_BG-1_s1": ranks["FB_BG-1_s1"].values,
        "rank_FB_BG-1_s2": ranks["FB_BG-1_s2"].values,
        "rank_FB_BG-1_s3": ranks["FB_BG-1_s3"].values,
        "explained_samples_with_mutation": mutated.reindex(wide.index).values,
    })
    summary = summary.sort_values(
        "mean_abs_shap_3bg", ascending=False, kind="mergesort"
    ).reset_index(drop=True)
    summary.insert(0, "rank_3bg_mean", np.arange(1, len(summary) + 1))

    top3 = set(summary["gene_symbol"].head(3))
    _require(
        top3 == {"IDH1", "TP53", "BRAF"},
        "Leading SHAP genes differ from the approved result (IDH1, TP53, BRAF).",
    )
    idh1 = summary.loc[summary["gene_symbol"] == "IDH1"].iloc[0]
    _require(
        int(idh1["explained_samples_with_mutation"]) == 10,
        "IDH1 should be mutated in 10 of the 100 SHAP samples.",
    )

    return table.reset_index(drop=True), summary


# ------------------------------------------------------------------
# LIME (local, run lime216B_20261121T192523Z)
# ------------------------------------------------------------------

def load_lime(base_dir=None):
    """Return a dict with per-sample metrics, coefficients and tables.

    Only the 195 eligible and correctly classified samples are marked
    usable; the full 216-row metrics are kept for the accounting display.
    """
    feature_map = load_feature_map()
    class_names = load_class_names()

    report_path = _verified_path(LIME_REPORT_FILE, base_dir)
    with open(report_path, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    _require(report["run_id"] == LIME_RUN_ID, "LIME report run ID mismatch.")
    _require(report["status"] == "COMPLETE", "LIME report is not COMPLETE.")
    _require(report["n_samples"] == LIME_EXPLAINED, "LIME report sample count.")
    _require(
        report["burden_and_flags"]["n_strong_gene_level_eligible"] == LIME_ELIGIBLE,
        "LIME report eligible count.",
    )
    _require(report["failure_records"] == [], "LIME report has failures.")

    metrics = pd.read_csv(_verified_path(LIME_METRICS_FILE, base_dir))
    coefs = pd.read_csv(_verified_path(LIME_COEF_FILE, base_dir))
    tables = pd.read_csv(_verified_path(LIME_TABLES_FILE, base_dir))

    _require(len(metrics) == LIME_EXPLAINED, "LIME metrics must have 216 rows.")
    _require(metrics["sample_id"].is_unique, "Duplicate LIME sample IDs.")
    _require(
        set(metrics["true_class"]) <= set(class_names)
        and set(metrics["explained_class"]) <= set(class_names),
        "LIME classes outside the ten-class order.",
    )

    eligible = metrics["strong_gene_level_evidence_eligible"].astype(bool)
    correct = metrics["true_class"] == metrics["explained_class"]
    metrics["used_in_final_analysis"] = eligible & correct

    _require(int(eligible.sum()) == LIME_ELIGIBLE, "LIME eligible count is not 208.")
    _require(
        int(metrics["used_in_final_analysis"].sum()) == LIME_USED,
        "LIME final-analysis count is not 195.",
    )

    _require(
        set(coefs["sample_id"]) == set(metrics["sample_id"]),
        "LIME coefficient samples differ from metric samples.",
    )
    sample_to_j = dict(zip(metrics["sample_id"], metrics["j"]))
    _require(
        (coefs["sample_id"].map(sample_to_j) == coefs["j"]).all(),
        "LIME sample index j differs between coefficient and metric files.",
    )
    per_sample_rows = coefs.groupby("sample_id").size()
    _require(
        (per_sample_rows == metrics.set_index("sample_id")["m"]).all(),
        "LIME coefficient rows per sample differ from the mutated-gene count m.",
    )
    _require(
        coefs["gene_index"].between(0, EXPECTED_FEATURES - 1).all(),
        "LIME gene index out of range.",
    )
    _require(
        (coefs["gene_index"].map(feature_map) == coefs["gene"]).all(),
        "LIME gene_index -> gene does not match feature_order.csv.",
    )
    _require(
        not coefs.duplicated(["sample_id", "gene_index"]).any(),
        "Duplicate LIME coefficients.",
    )
    _require(np.isfinite(coefs["coef_primary"]).all(), "Non-finite LIME coefficients.")

    coefs = coefs.merge(
        metrics[["sample_id", "true_class", "explained_class",
                 "used_in_final_analysis"]],
        on="sample_id",
        how="left",
        validate="many_to_one",
    )

    gene_stats = tables[tables["table"] == "T3_gene_stats"].copy()

    return {
        "report": report,
        "metrics": metrics,
        "coefs": coefs,
        "gene_stats": gene_stats,
        "tables": tables,
        "class_names": class_names,
    }


def lime_sample_explanation(lime_data, sample_id):
    """Approved LIME coefficients for one of the 195 final-analysis samples."""
    metrics = lime_data["metrics"].set_index("sample_id")
    _require(sample_id in metrics.index, f"Unknown LIME sample: {sample_id}")
    _require(
        bool(metrics.loc[sample_id, "used_in_final_analysis"]),
        f"{sample_id} is not one of the 195 samples used in the final LIME analysis.",
    )
    rows = lime_data["coefs"][lime_data["coefs"]["sample_id"] == sample_id]
    rows = rows.sort_values("rank_abs").reset_index(drop=True)
    return metrics.loc[sample_id], rows


def lime_class_gene_summary(lime_data, cancer_class):
    """Audited class-level LIME gene statistics (table T3) for one class.

    Ranks and evidence tiers are taken from the audited table as they are;
    nothing is re-ranked here.
    """
    stats = lime_data["gene_stats"]
    stats = stats[stats["cancer_type"] == cancer_class].copy()
    if stats.empty:
        return pd.DataFrame()

    values = stats.pivot_table(
        index="gene", columns="metric", values="value", aggfunc="first"
    )
    denominators = stats.pivot_table(
        index="gene", columns="metric", values="denominator", aggfunc="first"
    )
    notes = (
        stats[stats["metric"] == "sign_consistency"]
        .set_index("gene")["note"].astype(str)
    )

    def _note_field(note, key):
        for part in note.split(";"):
            part = part.strip()
            if part.startswith(key + "="):
                return part.split("=", 1)[1]
        return ""

    summary = pd.DataFrame({
        "LIME class rank": [
            int(_note_field(notes.get(g, ""), "rank_by_topk_then_median_abs") or 0)
            for g in values.index
        ],
        "Gene": values.index,
        "In top-k (samples)": [
            f"{int(values.loc[g, 'n_samples_in_rep0_topk'])} of "
            f"{int(denominators.loc[g, 'n_samples_in_rep0_topk'])}"
            for g in values.index
        ],
        "Mutated in (samples)": [
            f"{int(values.loc[g, 'n_samples_mutated'])} of "
            f"{int(denominators.loc[g, 'n_samples_mutated'])}"
            for g in values.index
        ],
        "Median |coefficient|": values["median_abs_coef_primary"].values,
        "Positive / negative": [
            f"{int(values.loc[g, 'n_positive'])} / {int(values.loc[g, 'n_negative'])}"
            for g in values.index
        ],
        "Majority sign": [_note_field(notes.get(g, ""), "majority_sign") for g in values.index],
        "Evidence tier": [_note_field(notes.get(g, ""), "evidence") for g in values.index],
    })
    return summary.sort_values("LIME class rank").reset_index(drop=True)
