"""Tests for prediction, artifact integrity and the Streamlit app.

Run from the repository root:  pytest -q tests
"""

from pathlib import Path
import hashlib
import json
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
sys.path.insert(0, str(APP_DIR))

import preprocessing  # noqa: E402
import model_runtime  # noqa: E402
import final_xai_artifacts as fx  # noqa: E402

EXPECTED_CLASSES = [
    "TCGA-BRCA", "TCGA-HNSC", "TCGA-LGG", "TCGA-LUAD", "TCGA-LUSC",
    "TCGA-PRAD", "TCGA-SKCM", "TCGA-STAD", "TCGA-THCA", "TCGA-UCEC",
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="session")
def models():
    loaded, classes = model_runtime.load_frozen_models()
    return loaded, classes


# ------------------------------------------------------------------
# Feature order, class order and model identity
# ------------------------------------------------------------------

def test_feature_order_exact():
    path = ROOT / "models/day6_step6M_final_ensemble/feature_order.csv"
    assert sha256(path) == fx.FEATURE_ORDER_SHA256
    table = pd.read_csv(path)
    assert len(table) == 18506
    assert table["column_index"].tolist() == list(range(18506))
    assert table["gene_symbol"].is_unique
    assert preprocessing.FEATURE_NAMES == table["gene_symbol"].astype(str).tolist()
    assert table["gene_symbol"].iloc[0] == "A1BG"


def test_class_order_exact(models):
    path = ROOT / "models/day6_step6M_final_ensemble/class_order.json"
    assert sha256(path) == fx.CLASS_ORDER_SHA256
    _, classes = models
    assert classes == EXPECTED_CLASSES
    assert model_runtime.load_class_order() == EXPECTED_CLASSES


def test_model_files_match_research_hashes():
    manifest = json.loads((ROOT / "artifacts/final_xai/FINAL_XAI_MANIFEST.json").read_text())
    for name, expected in manifest["frozen_model"]["sha256"].items():
        assert sha256(ROOT / "models/day6_step6M_final_ensemble" / name) == expected, name


def test_models_load(models):
    loaded, _ = models
    assert list(loaded) == ["logistic_regression", "extra_trees", "xgboost"]
    for model in loaded.values():
        assert model.n_features_in_ == 18506
        assert np.array_equal(np.asarray(model.classes_), np.arange(10))


# ------------------------------------------------------------------
# Prediction pipeline
# ------------------------------------------------------------------

def test_prediction_is_equal_weight_soft_vote(models):
    loaded, _ = models
    result = preprocessing.preprocess_manual_gene_input(["TP53", "IDH1", "ATRX"])
    assert result["nonzero_features"] == 3 and result["unknown_genes"] == []
    prediction = model_runtime.predict_frozen_ensemble(result, loaded)

    from scipy.sparse import csr_matrix
    X = csr_matrix(result["feature_vector"].reshape(1, -1))
    manual = np.mean(
        [loaded[n].predict_proba(X)[0] for n in ["logistic_regression", "extra_trees", "xgboost"]],
        axis=0,
    )
    assert np.allclose(prediction["probabilities"], manual, atol=1e-12)
    assert np.isclose(prediction["probabilities"].sum(), 1.0, atol=1e-6)
    assert prediction["predicted_class"] == EXPECTED_CLASSES[int(np.argmax(manual))]
    assert prediction["predicted_class"] == "TCGA-LGG"
    assert list(prediction["probability_table"]["Cancer_Class"].sort_values()) == sorted(EXPECTED_CLASSES)


def test_prediction_reference_values(models):
    # Reference from the original notebook 10 runtime test (cell 16):
    # genes A1BG, A1CF, A2M -> TCGA-PRAD 0.349534, TCGA-THCA 0.269912.
    loaded, _ = models
    result = preprocessing.preprocess_manual_gene_input(["A1BG", "A1CF", "A2M"])
    prediction = model_runtime.predict_frozen_ensemble(result, loaded)
    table = prediction["probability_table"].set_index("Cancer_Class")["Probability"]
    assert prediction["predicted_class"] == "TCGA-PRAD"
    assert table["TCGA-PRAD"] == pytest.approx(0.349534, abs=1e-6)
    assert table["TCGA-THCA"] == pytest.approx(0.269912, abs=1e-6)


def test_file_preprocessing_filters_classifications():
    frame = pd.DataFrame({
        "Hugo_Symbol": ["TP53", "IDH1", "BRAF", "TP53"],
        "Variant_Classification": ["Missense_Mutation", "Silent", "Nonsense_Mutation", "Frame_Shift_Del"],
    })
    result = preprocessing.preprocess_mutation_dataframe(frame)
    active = [preprocessing.FEATURE_NAMES[i] for i in np.flatnonzero(result["feature_vector"])]
    assert active == sorted(["TP53", "BRAF"])
    assert result["filtered_rows"] == 1


def test_unknown_gene_blocks_prediction(models):
    loaded, _ = models
    result = preprocessing.preprocess_manual_gene_input(["TP53", "NOT_A_GENE"])
    assert result["unknown_genes"] == ["NOT_A_GENE"]
    with pytest.raises(ValueError, match="Unknown genes"):
        model_runtime.predict_frozen_ensemble(result, loaded)


def test_empty_and_all_zero_inputs_blocked(models):
    loaded, _ = models
    result = preprocessing.preprocess_manual_gene_input([])
    assert result["is_all_zero"]
    with pytest.raises(ValueError):
        model_runtime.predict_frozen_ensemble(result, loaded)
    with pytest.raises(TypeError):
        preprocessing.preprocess_manual_gene_input("TP53")
    with pytest.raises(ValueError):
        preprocessing.preprocess_mutation_dataframe(pd.DataFrame({"Hugo_Symbol": ["TP53"]}))
    with pytest.raises(ValueError):
        preprocessing.preprocess_mutation_dataframe(
            pd.DataFrame(columns=["Hugo_Symbol", "Variant_Classification"])
        )


def test_lowercase_gene_is_unknown_not_silently_fixed():
    result = preprocessing.preprocess_manual_gene_input(["tp53"])
    assert result["unknown_genes"] == ["tp53"]


# ------------------------------------------------------------------
# Final SHAP / LIME artifacts
# ------------------------------------------------------------------

def test_manifest_and_hashes():
    fx.verify_manifest()
    for name, expected in fx.PINNED_SHA256.items():
        assert sha256(fx.FINAL_XAI_DIR / name) == expected, name


def test_global_shap_mapping_and_values():
    per_config, summary = fx.load_global_shap()
    assert set(per_config["config"]) == set(fx.BALANCED_SHAP_CONFIGS)
    assert "FB_BG-3" not in set(per_config["config"])
    feature = pd.read_csv(fx.FEATURE_ORDER_PATH)
    mapping = dict(zip(feature["column_index"], feature["gene_symbol"]))
    assert (summary["gene_index"].map(mapping) == summary["gene_symbol"]).all()
    assert summary["gene_symbol"].head(3).tolist() == ["IDH1", "TP53", "BRAF"]
    for config in fx.BALANCED_SHAP_CONFIGS:
        top3 = per_config[per_config["config"] == config].nsmallest(3, "rank")["gene_symbol"]
        assert set(top3) == {"IDH1", "TP53", "BRAF"}
    values = summary.set_index("gene_symbol")["mean_abs_shap_3bg"]
    assert round(values["IDH1"], 4) == 0.0156
    assert round(values["TP53"], 4) == 0.0154
    assert round(values["BRAF"], 4) == 0.0120
    thesis = {"IDH1": 0.01560, "TP53": 0.01544, "BRAF": 0.01204,
              "PIK3CA": 0.00667, "PTEN": 0.00593, "TTN": 0.00563}
    for gene, expected in thesis.items():
        assert round(values[gene], 5) == expected, gene
    assert summary["gene_symbol"].head(6).tolist() == list(thesis)
    manifest = json.loads(fx.MANIFEST_PATH.read_text())
    entry = manifest["shap"]["files"][fx.SHAP_GLOBAL_FILE]
    assert entry["provenance_classification"] == "CONDITIONALLY VERIFIED"
    assert entry["sha256_origin"].startswith("NEWLY GENERATED")
    ranks = per_config.set_index(["config", "gene_symbol"])["rank"]
    assert [ranks[(c, "GATA3")] for c in fx.BALANCED_SHAP_CONFIGS] == [9, 7, 45]
    assert [ranks[(c, "NRAS")] for c in fx.BALANCED_SHAP_CONFIGS] == [7, 9, 28]
    idh1 = summary.set_index("gene_symbol").loc["IDH1"]
    assert idh1["explained_samples_with_mutation"] == 10


def test_lime_accounting_and_mapping():
    data = fx.load_lime()
    metrics = data["metrics"]
    assert len(metrics) == 216
    assert int(metrics["strong_gene_level_evidence_eligible"].sum()) == 208
    assert int(metrics["used_in_final_analysis"].sum()) == 195
    coefs = data["coefs"]
    assert len(coefs) == int(metrics["m"].sum()) == 27020
    feature = pd.read_csv(fx.FEATURE_ORDER_PATH)
    mapping = dict(zip(feature["column_index"], feature["gene_symbol"]))
    assert (coefs["gene_index"].map(mapping) == coefs["gene"]).all()
    used = metrics[metrics["used_in_final_analysis"]]
    assert (used["true_class"] == used["explained_class"]).all()
    lgg = fx.lime_class_gene_summary(data, "TCGA-LGG")
    first = lgg.iloc[0]
    assert first["Gene"] == "IDH1" and first["In top-k (samples)"] == "16 of 18"


def test_lime_rejects_excluded_samples():
    data = fx.load_lime()
    metrics = data["metrics"]
    excluded = metrics.loc[~metrics["used_in_final_analysis"], "sample_id"]
    assert len(excluded) == 21
    with pytest.raises(fx.ArtifactIntegrityError):
        fx.lime_sample_explanation(data, excluded.iloc[0])
    with pytest.raises(fx.ArtifactIntegrityError):
        fx.lime_sample_explanation(data, "TCGA-00-0000-01A")
    meta, rows = fx.lime_sample_explanation(data, metrics.loc[metrics["used_in_final_analysis"], "sample_id"].iloc[0])
    assert len(rows) == int(meta["m"])


def test_no_legacy_xai_files():
    fx.assert_no_legacy_xai()
    source = (APP_DIR / "app.py").read_text()
    for banned in ["xai_runtime", "PermutationExplainer", "SamplingExplainer",
                   "LimeTabularExplainer", "Generate Full SHAP", "Generate Approximate SHAP"]:
        assert banned not in source, banned
    requirements = (ROOT / "requirements.txt").read_text()
    assert "shap" not in requirements and "lime" not in requirements


def _copy_final_xai(tmp_path):
    target = tmp_path / "final_xai"
    shutil.copytree(fx.FINAL_XAI_DIR, target)
    return target


def test_missing_file_fails_closed(tmp_path):
    copy = _copy_final_xai(tmp_path)
    (copy / fx.LIME_COEF_FILE).unlink()
    with pytest.raises(fx.ArtifactIntegrityError, match="Missing"):
        fx.load_lime(base_dir=copy)


def test_tampered_file_fails_closed(tmp_path):
    copy = _copy_final_xai(tmp_path)
    path = copy / fx.SHAP_GLOBAL_FILE
    path.write_bytes(path.read_bytes().replace(b"IDH1", b"IDH2", 1))
    with pytest.raises(fx.ArtifactIntegrityError, match="SHA-256 mismatch"):
        fx.load_global_shap(base_dir=copy)


def test_tampered_manifest_fails_closed(tmp_path):
    copy = _copy_final_xai(tmp_path)
    manifest_path = copy / "FINAL_XAI_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["lime"]["run_id"] = "lime_old_invalid_run"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(fx.ArtifactIntegrityError):
        fx.verify_manifest(base_dir=copy)


# ------------------------------------------------------------------
# Streamlit app (headless)
# ------------------------------------------------------------------

def _app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _manual(at, text):
    at.radio[0].set_value("Manual Gene Input").run()
    at.text_area[0].input(text).run()
    [b for b in at.button if b.label.startswith("Validate")][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_app_end_to_end_prediction_and_xai():
    at = _manual(_app(), "TP53, IDH1, ATRX")
    labels = [b.label for b in at.button]
    assert "Run Frozen Ensemble Prediction" in labels
    # No explanation can be requested before a prediction exists.
    assert not any("SHAP" in l or "LIME" in l for l in labels)
    [b for b in at.button if b.label == "Run Frozen Ensemble Prediction"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Predicted Cancer Class"] == "TCGA-LGG"
    assert not [e.value for e in at.error]
    tabs = [t.label for t in at.tabs]
    assert tabs == ["Research: global SHAP importance", "Research: LIME class summaries (training samples, not your input)"]
    # The research per-sample LIME viewer is gone, so a training sample can
    # never be shown next to the user's prediction.
    assert not [s for s in at.selectbox if "Training sample" in str(s.label)]
    text = " ".join(str(m.value) for m in at.markdown)
    assert "p4fb_20261120T195743Z" in text and "lime216B_20261121T192523Z" in text


def test_app_unknown_gene_blocked_with_hint():
    at = _manual(_app(), "tp53, BRAF")
    errors = " ".join(str(e.value) for e in at.error)
    assert "Unknown gene symbols detected" in errors
    assert "Run Frozen Ensemble Prediction" not in [b.label for b in at.button]
    infos = " ".join(str(i.value) for i in at.info)
    assert "tp53 -> TP53" in infos


def test_app_empty_input_rejected():
    at = _manual(_app(), "   ")
    errors = " ".join(str(e.value) for e in at.error)
    assert "Please enter at least one gene symbol" in errors
    assert "Run Frozen Ensemble Prediction" not in [b.label for b in at.button]


def test_app_hides_xai_when_artifact_missing(monkeypatch):
    original = fx.PINNED_SHA256[fx.LIME_COEF_FILE]
    monkeypatch.setitem(fx.PINNED_SHA256, fx.LIME_COEF_FILE, "0" * 64)
    try:
        at = _app()
        errors = " ".join(str(e.value) for e in at.error)
        assert "could not be verified" in errors
        # Prediction remains available.
        at = _manual(at, "TP53, IDH1")
        [b for b in at.button if b.label == "Run Frozen Ensemble Prediction"][0].click().run()
        assert {m.label: m.value for m in at.metric}["Predicted Cancer Class"]
    finally:
        fx.PINNED_SHA256[fx.LIME_COEF_FILE] = original
