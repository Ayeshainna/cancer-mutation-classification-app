"""Tests for input-specific SHAP and LIME (app/input_explainer.py, app/input_xai_ui.py).

Run from the repository root:  pytest -q tests
"""

from itertools import permutations
from math import factorial
from pathlib import Path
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
import input_explainer as ix  # noqa: E402
import final_xai_artifacts as fx  # noqa: E402

LIME_DIR = ROOT / "artifacts" / "final_xai" / "lime216B_20261121T192523Z"


@pytest.fixture(scope="module")
def models():
    return model_runtime.load_frozen_models()[0]


@pytest.fixture(scope="module")
def ens(models):
    return ix.CanonicalEnsemble(models, preprocessing.FEATURE_NAMES)


@pytest.fixture(scope="module")
def params():
    return ix.lime_params(ix.load_lime_config())


def predict(models, genes):
    result = preprocessing.preprocess_manual_gene_input(genes)
    out = model_runtime.predict_frozen_ensemble(result, models)
    return np.flatnonzero(result["feature_vector"]).tolist(), out


def idx(*genes):
    return [preprocessing.FEATURE_TO_INDEX[g] for g in genes]


# ---------------------------------------------------------------- integrity

def test_pinned_files_verified(tmp_path, monkeypatch, models):
    cfg = ix.load_lime_config()
    assert cfg["protocol_id"] == "LIME-S2-PILOT-v6"
    bad = tmp_path / "cfg.json"
    bad.write_bytes(ix.CONFIG_PATH.read_bytes() + b" ")
    with pytest.raises(ix.ExplanationIntegrityError):
        ix.load_lime_config(bad)
    tampered = tmp_path / "adapter.py"
    tampered.write_bytes(ix.ADAPTER_PATH.read_bytes().replace(b"/ 3.0", b"/ 2.0"))
    monkeypatch.setattr(ix, "ADAPTER_PATH", tampered)
    with pytest.raises(ix.ExplanationIntegrityError):
        ix.CanonicalEnsemble(models, preprocessing.FEATURE_NAMES)


def test_params_read_from_config(params):
    assert params["r_max"] == 0.5 and params["sigma"] == 0.25 and params["alpha"] == 1.0
    assert params["local_agreement_max"] == 0.05 and params["flat_var"] == 1e-4
    assert [ix.lime_n_rows(m) for m in (10, 62, 361, 1000, 1500)] == [2000, 2000, 7220, 20000, 20000]


@pytest.mark.parametrize("genes", [
    ["IDH1", "TP53", "ATRX"], ["BRAF"], ["SPOP"], ["PTEN", "PIK3CA", "ARID1A", "KRAS"],
    ["GATA3", "PIK3CA", "CDH1"], ["KRAS", "STK11", "KEAP1"],
])
def test_explained_function_equals_app_prediction(models, ens, genes):
    vec, out = predict(models, genes)
    canon = ens.predict(ix.rows_from_masks(np.ones((1, len(vec)), bool), np.array(sorted(vec))))[0]
    assert np.max(np.abs(canon - out["probabilities"])) < 1e-12
    assert int(np.argmax(canon)) == out["predicted_class_index"]


def test_rows_never_add_genes():
    genes = np.array(idx("TP53", "IDH1", "ATRX", "BRAF"))
    masks = np.array([[1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1]], bool)
    X = ix.rows_from_masks(masks, genes)
    for r in range(3):
        assert set(X[r].indices) == set(genes[masks[r]])


# ---------------------------------------------------------------- SHAP

def test_exact_shapley_matches_permutation_definition(ens):
    """For m = 4, compare with the textbook definition over all 24 orderings."""
    genes = np.array(sorted(idx("PTEN", "PIK3CA", "ARID1A", "KRAS")))
    res = ix.explain_shap(ens, genes, 9)
    assert res["method"] == "exact"
    m = len(genes)
    ref = np.zeros((m, 10))
    for order in permutations(range(m)):
        kept = np.zeros(m, bool)
        prev = ens.predict(ix.rows_from_masks(kept[None], genes))[0]
        for i in order:
            kept[i] = True
            cur = ens.predict(ix.rows_from_masks(kept[None], genes))[0]
            ref[i] += cur - prev
            prev = cur
    ref /= factorial(m)
    assert np.max(np.abs(res["phi"] - ref)) < 1e-12
    assert res["additivity_max_abs"] < 1e-12


def test_shap_idh1_tp53_atrx(models, ens):
    vec, out = predict(models, ["IDH1", "TP53", "ATRX"])
    res = ix.explain_shap(ens, vec, out["predicted_class_index"])
    assert out["predicted_class"] == "TCGA-LGG"
    assert abs(res["fx_c"] - out["probabilities"][out["predicted_class_index"]]) < 1e-12
    assert abs(res["phi_c"].sum() - (res["fx_c"] - res["baseline_c"])) < 1e-12
    names = [preprocessing.FEATURE_NAMES[g] for g in res["genes"]]
    assert set(names) == {"IDH1", "TP53", "ATRX"}
    assert names[int(np.argmax(res["phi_c"]))] == "IDH1"


def test_monte_carlo_agrees_with_exact(ens, monkeypatch):
    """Same 12 genes: Monte Carlo estimate vs exact values."""
    coef = pd.read_csv(LIME_DIR / "lime216B_20261121T192523Z_surrogate_coefficients_all_genes.csv")
    genes = sorted(coef[coef.sample_id == "TCGA-WY-A85A-01A"].gene_index)[:12]
    exact = ix.explain_shap(ens, genes, 2)
    monkeypatch.setattr(ix, "EXACT_MAX_M", 5)
    mc = ix.explain_shap(ens, genes, 2)
    assert mc["method"] == "monte_carlo" and mc["n_permutations"] == 2 * ix.SHAP_MAX_PAIRS
    err = np.abs(mc["phi_c"] - exact["phi_c"])
    assert np.all(err <= 5 * mc["se_c"] + 1e-6)
    assert mc["additivity_max_abs"] < 1e-9


def test_non_mutated_genes_get_nothing(ens):
    res = ix.explain_shap(ens, idx("BRAF", "NRAS"), 8)
    assert len(res["phi_c"]) == 2          # only the input's own genes are players


# ---------------------------------------------------------------- LIME

@pytest.mark.parametrize("sample_id", ["TCGA-WY-A85A-01A", "TCGA-17-Z005-01A", "TCGA-D7-6815-01A"])
def test_lime_reproduces_research_coefficients(ens, params, sample_id):
    """The app's LIME code, given the research seeds, reproduces the published run."""
    met = pd.read_csv(LIME_DIR / "lime216B_20261121T192523Z_per_sample_metrics.csv")
    coef = pd.read_csv(LIME_DIR / "lime216B_20261121T192523Z_surrogate_coefficients_all_genes.csv")
    row = met[met.sample_id == sample_id].iloc[0]
    c_rows = coef[coef.sample_id == sample_id].sort_values("gene_index")
    c = fx.load_class_names().index(row.explained_class)
    seeds = {r: int(row[f"seed_{r}"]) for r in ("rep0", "rep1", "rep2", "half", "heldout")}
    res = ix.explain_lime(ens, c_rows.gene_index.tolist(), c, params, seeds=seeds)
    assert res["mode"] == "standard" and res["N"] == row.N
    assert abs(res["fx_c"] - row.f_x) < 1e-12
    assert np.max(np.abs(res["beta"] - c_rows.coef_primary.to_numpy())) < 1e-12
    assert np.max(np.abs(res["beta_reps"]["rep1"] - c_rows.coef_rep1.to_numpy())) < 1e-12
    assert np.max(np.abs(res["beta_reps"]["half"] - c_rows.coef_half.to_numpy())) < 1e-12
    assert abs(res["heldout_R2"] - row.D7_heldout_R2) < 1e-10
    assert abs(res["insample_R2"] - row.D7_insample_R2) < 1e-10
    assert abs(res["D6_mean_jaccard"] - row.D6_mean_jaccard) < 1e-12
    assert abs(res["burden_R2"] - row.burden_heldout_R2_B) < 1e-10
    assert res["eligible"] == bool(row.strong_gene_level_evidence_eligible)


def test_ridge_matches_sklearn():
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(3)
    S = ix.standard_masks(25, 400, 12, 0.5, rng)
    f = rng.random(400)
    b0, beta, score, local = ix.ridge_surrogate(S, f, 0.25, 1.0)
    w = ix.kernel(ix.distances(S), 0.25)
    ref = Ridge(alpha=1.0).fit(S.astype(float), f, sample_weight=w)
    assert np.max(np.abs(beta - ref.coef_)) < 1e-10 and abs(b0 - ref.intercept_) < 1e-10
    assert abs(score - ref.score(S.astype(float), f, sample_weight=w)) < 1e-10


def test_lime_exhaustive_mode_small_input(models, ens, params):
    vec, out = predict(models, ["IDH1", "TP53", "ATRX"])
    res = ix.explain_lime(ens, vec, out["predicted_class_index"], params)
    assert res["mode"] == "exhaustive" and res["n_masks"] == 4 and not res["eligible"]
    assert res["flags"]


# ---------------------------------------------------------------- inputs

@pytest.mark.parametrize("genes,cls", [
    (["IDH1", "TP53", "ATRX"], "TCGA-LGG"), (["BRAF"], "TCGA-THCA"), (["SPOP"], "TCGA-PRAD"),
    (["GATA3", "PIK3CA", "CDH1"], "TCGA-BRCA"), (["KRAS", "STK11", "KEAP1"], "TCGA-LUAD"),
])
def test_explanations_follow_each_input(models, ens, params, genes, cls):
    vec, out = predict(models, genes)
    assert out["predicted_class"] == cls
    c = out["predicted_class_index"]
    s = ix.explain_shap(ens, vec, c)
    lime = ix.explain_lime(ens, vec, c, params)
    for r in (s, lime):
        assert r["predicted_index"] == c
        assert r["fingerprint"] == ix.input_fingerprint(vec)
        assert sorted(r["genes"].tolist()) == sorted(vec)


def test_repeated_input_is_identical(models, ens, params):
    coef = pd.read_csv(LIME_DIR / "lime216B_20261121T192523Z_surrogate_coefficients_all_genes.csv")
    genes = coef[coef.sample_id == "TCGA-17-Z005-01A"].gene_index.tolist()   # m = 62
    a, b = ix.explain_shap(ens, genes, 3), ix.explain_shap(ens, genes, 3)
    assert a["method"] == "monte_carlo" and np.array_equal(a["phi"], b["phi"])
    la, lb = ix.explain_lime(ens, genes, 3, params), ix.explain_lime(ens, genes, 3, params)
    assert np.array_equal(la["beta"], lb["beta"]) and la["seeds"] == lb["seeds"]


def test_uploaded_file_input(models, ens, params):
    df = pd.DataFrame({
        "Hugo_Symbol": ["IDH1", "TP53", "ATRX", "TTN", "TP53"],
        "Variant_Classification": ["Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del",
                                   "Silent", "Missense_Mutation"],
    })
    result = preprocessing.preprocess_mutation_dataframe(df)
    out = model_runtime.predict_frozen_ensemble(result, models)
    vec = np.flatnonzero(result["feature_vector"]).tolist()
    s = ix.explain_shap(ens, vec, out["predicted_class_index"])
    names = {preprocessing.FEATURE_NAMES[g] for g in s["genes"]}
    assert names == {"IDH1", "TP53", "ATRX"}       # silent TTN dropped by preprocessing


def test_limits_fail_closed(ens, params):
    with pytest.raises(ix.ExplanationUnavailable):
        ix.explain_shap(ens, [], 0)
    with pytest.raises(ix.ExplanationUnavailable):
        ix.explain_lime(ens, [], 0, params)
    big = list(range(ix.MAX_EXPLAINED_GENES + 1))
    with pytest.raises(ix.ExplanationUnavailable):
        ix.explain_shap(ens, big, 0)
    with pytest.raises(ix.ExplanationUnavailable):
        ix.explain_lime(ens, big, 0, params)


def test_shap_time_limit_reports_unavailable(ens, monkeypatch):
    monkeypatch.setattr(ix, "SHAP_TIME_LIMIT_S", 0.0)
    monkeypatch.setattr(ix, "SHAP_BLOCK_ROWS", 1)
    with pytest.raises(ix.ExplanationUnavailable):
        ix.explain_shap(ens, list(range(40)), 0)


# ---------------------------------------------------------------- app

def _app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=600)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _predict(at, text):
    at.radio[0].set_value("Manual Gene Input").run()
    at.text_area[0].input(text).run()
    [b for b in at.button if b.label.startswith("Validate")][0].click().run()
    [b for b in at.button if b.label == "Run Frozen Ensemble Prediction"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _explain(at):
    [b for b in at.button if b.label.startswith("Explain this prediction")][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _explained_header(at):
    return [m.value for m in at.markdown if "Prediction explained" in m.value]


def test_app_explains_current_prediction_only():
    at = _explain(_predict(_app(), "IDH1, TP53, ATRX"))
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Predicted Cancer Class"] == "TCGA-LGG"
    assert metrics["This input"] == metrics["Model Probability"] == "91.17%"
    assert "TCGA-LGG" in _explained_header(at)[0] and "91.17%" in _explained_header(at)[0]
    tabs = [t.label for t in at.tabs]
    assert tabs[:3] == ["SHAP for this input", "LIME for this input", "Methods and reliability"]
    shap_rows = at.tabs[0].dataframe[0].value
    assert set(shap_rows["Gene"]) <= {"IDH1", "TP53", "ATRX"}

    # New input -> the old explanation is discarded, never shown for the new prediction.
    at = _predict(at, "BRAF")
    assert {m.label: m.value for m in at.metric}["Predicted Cancer Class"] == "TCGA-THCA"
    assert "This input" not in {m.label for m in at.metric}
    assert any(b.label.startswith("Explain this prediction") for b in at.button)
    at = _explain(at)
    header = _explained_header(at)[0]
    assert "TCGA-THCA" in header and "TCGA-LGG" not in header
    assert set(at.tabs[0].dataframe[0].value["Gene"]) <= {"BRAF"}


def test_app_input_edited_after_prediction_blocks_explanation():
    at = _predict(_app(), "IDH1, TP53, ATRX")
    at.text_area[0].input("SPOP").run()
    [b for b in at.button if b.label.startswith("Validate")][0].click().run()
    assert not any(b.label.startswith("Explain this prediction") for b in at.button)
