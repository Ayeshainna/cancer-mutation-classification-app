"""Per-sample upload safeguards.

The frozen model classifies ONE tumour sample. These tests check that
an uploaded file is never merged across samples, that rows without a
sample ID are rejected, and that no earlier result survives a change
of file or sample.

Run from the repository root:  pytest -q tests
"""

from pathlib import Path
import ast
import hashlib
import re
import sys
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
APP_PATH = APP_DIR / "app.py"
sys.path.insert(0, str(APP_DIR))


# ------------------------------------------------------------------
# Load the helper functions from app.py itself (app.py runs the UI)
# ------------------------------------------------------------------

def _load_helpers():
    tree = ast.parse(APP_PATH.read_text())
    wanted_functions = {
        "read_uploaded_mutation_file", "normalize_sample_barcode",
        "_missing_id_mask", "identify_samples",
    }
    wanted_names = {
        "SAMPLE_ID_COLUMN", "BARCODE_COLUMN", "TCGA_SAMPLE_PATTERN",
        "MISSING_ID_TEXT",
    }
    nodes = [
        node for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in wanted_functions)
        or (isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", None) in wanted_names)
    ]
    namespace = {"pd": pd, "BytesIO": BytesIO, "re": re, "hashlib": hashlib}
    exec(compile(ast.Module(nodes, []), str(APP_PATH), "exec"), namespace)
    return namespace


H = _load_helpers()


def _frame(rows, columns):
    return pd.DataFrame(rows, columns=columns)


# ------------------------------------------------------------------
# Sample identification
# ------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("TCGA-3C-AAAU-01A", "TCGA-3C-AAAU-01A"),
    ("TCGA-3C-AAAU-01A-11D-A41F-09", "TCGA-3C-AAAU-01A"),
    ("  tcga-3c-aaau-01a-11d-a41f-09 ", "TCGA-3C-AAAU-01A"),
    ("TCGA-CS-4938-01B-11D-1891-08", "TCGA-CS-4938-01B"),
    ("TCGA-3C-AAAU-01", "TCGA-3C-AAAU-01"),
    ("MY_SAMPLE_7", "MY_SAMPLE_7"),
])
def test_tcga_barcode_normalization(raw, expected):
    assert H["normalize_sample_barcode"](raw) == expected


def test_vials_stay_separate_samples():
    df = _frame([("IDH1", "Missense_Mutation", "TCGA-CS-4938-01A-11D-1891-08"),
                 ("TP53", "Missense_Mutation", "TCGA-CS-4938-01B-11D-1891-08")],
                ["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"])
    ids, column = H["identify_samples"](df)
    assert column == "Tumor_Sample_Barcode"
    assert ids.tolist() == ["TCGA-CS-4938-01A", "TCGA-CS-4938-01B"]


def test_aliquots_of_one_sample_are_one_sample():
    df = _frame([("IDH1", "Missense_Mutation", "TCGA-CS-4938-01A-11D-1891-08"),
                 ("TP53", "Missense_Mutation", "TCGA-CS-4938-01A-21D-0000-08")],
                ["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"])
    ids, _ = H["identify_samples"](df)
    assert ids.nunique() == 1


def test_no_sample_column_returns_none():
    df = _frame([("IDH1", "Missense_Mutation")], ["Hugo_Symbol", "Variant_Classification"])
    assert H["identify_samples"](df) == (None, None)


@pytest.mark.parametrize("column", ["sample_id", "Tumor_Sample_Barcode"])
@pytest.mark.parametrize("bad", [None, np.nan, "", "   ", "nan", "NaN", "None", "NA"])
def test_missing_or_blank_ids_are_rejected(column, bad):
    df = _frame([("IDH1", "Missense_Mutation", "TCGA-CS-4938-01A"),
                 ("TP53", "Missense_Mutation", bad)],
                ["Hugo_Symbol", "Variant_Classification", column])
    with pytest.raises(ValueError, match="missing or blank"):
        H["identify_samples"](df)


def test_blank_ids_in_a_real_csv_are_rejected_not_read_as_nan():
    content = (
        "Hugo_Symbol,Variant_Classification,sample_id\n"
        "IDH1,Missense_Mutation,S1\n"
        "TP53,Missense_Mutation,\n"
        "ATRX,Frame_Shift_Del,nan\n"
    ).encode()

    class Upload:
        name = "x.csv"

        def getvalue(self):
            return content

    df = H["read_uploaded_mutation_file"](Upload())
    with pytest.raises(ValueError, match="2 of 3 mutation rows"):
        H["identify_samples"](df)


def test_sample_id_and_barcode_conflict_is_rejected():
    df = _frame([("IDH1", "Missense_Mutation", "TCGA-CS-4938-01A", "TCGA-3C-AAAU-01A-11D-A41F-09")],
                ["Hugo_Symbol", "Variant_Classification", "sample_id", "Tumor_Sample_Barcode"])
    with pytest.raises(ValueError, match="does not match"):
        H["identify_samples"](df)


def test_sample_id_column_takes_precedence_when_consistent():
    df = _frame([("IDH1", "Missense_Mutation", "TCGA-3C-AAAU-01A", "TCGA-3C-AAAU-01A-11D-A41F-09"),
                 ("TP53", "Missense_Mutation", "TCGA-CS-4938-01B", "TCGA-CS-4938-01B-11D-1891-08")],
                ["Hugo_Symbol", "Variant_Classification", "sample_id", "Tumor_Sample_Barcode"])
    ids, column = H["identify_samples"](df)
    assert column == "sample_id"
    assert ids.tolist() == ["TCGA-3C-AAAU-01A", "TCGA-CS-4938-01B"]


# ------------------------------------------------------------------
# Streamlit app behaviour
# ------------------------------------------------------------------

def _csv(rows, header=("Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode")):
    return "\n".join(",".join(r) for r in [header, *rows]).encode()


TWO_SAMPLES = _csv([
    ("IDH1", "Missense_Mutation", "TCGA-AA-0001-01A-11D-A000-01"),
    ("TP53", "Nonsense_Mutation", "TCGA-AA-0001-01A-11D-A000-01"),
    ("ATRX", "Frame_Shift_Del", "TCGA-AA-0001-01A-11D-A000-01"),
    ("BRAF", "Missense_Mutation", "TCGA-BB-0002-01A-11D-A000-01"),
])


def _app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP_PATH), default_timeout=600)
    at.run()
    at.radio[0].set_value("Upload Mutation File").run()
    return at


def _metrics(at):
    return {m.label: m.value for m in at.metric}


def _sample_selector(at):
    found = [s for s in at.selectbox if s.label == "Select sample to classify"]
    return found[0] if found else None


def _button(at, prefix):
    found = [b for b in at.button if b.label.startswith(prefix)]
    return found[0] if found else None


def _validate_and_predict(at):
    _button(at, "Validate").click().run()
    _button(at, "Run Frozen Ensemble Prediction").click().run()
    assert not at.exception, [e.value for e in at.exception]
    return _metrics(at)


def test_app_multi_sample_file_predicts_only_selected_sample():
    at = _app()
    at.file_uploader[0].set_value(("two.csv", TWO_SAMPLES, "text/csv")).run()

    assert any("2 different samples" in w.value for w in at.warning)
    selector = _sample_selector(at)
    assert selector.options == ["TCGA-AA-0001-01A  (3 mutation records)",
                                "TCGA-BB-0002-01A  (1 mutation records)"]

    first = _validate_and_predict(at)
    assert first["Nonzero features"] == "3"
    assert first["Predicted Cancer Class"] == "TCGA-LGG"
    assert first["Model Probability"] == "91.17%"
    assert "sample TCGA-AA-0001-01A" in " ".join(str(m.value) for m in at.markdown)

    # Changing the sample clears validation, prediction and explanation
    _sample_selector(at).select("TCGA-BB-0002-01A").run()
    assert "Predicted Cancer Class" not in _metrics(at)
    assert "Nonzero features" not in _metrics(at)
    assert "input_explanation" not in at.session_state

    second = _validate_and_predict(at)
    assert second["Nonzero features"] == "1"
    assert second["Known genes"] == "1"


def test_app_file_replacement_and_removal_clear_results():
    at = _app()
    at.file_uploader[0].set_value(("two.csv", TWO_SAMPLES, "text/csv")).run()
    assert _validate_and_predict(at)["Predicted Cancer Class"] == "TCGA-LGG"

    other = _csv([("BRAF", "Missense_Mutation", "TCGA-CC-0003-01A")])
    at.file_uploader[0].set_value(("one.csv", other, "text/csv")).run()
    assert "Predicted Cancer Class" not in _metrics(at)
    assert at.session_state["preprocessing_result"] is None
    assert at.session_state["prediction_result"] is None
    assert _button(at, "Run Frozen Ensemble Prediction") is None
    assert _sample_selector(at) is None                    # one sample: no selector

    assert _validate_and_predict(at)["Nonzero features"] == "1"

    at.file_uploader[0].set_value(None).run()
    assert "Predicted Cancer Class" not in _metrics(at)
    assert at.session_state["prediction_result"] is None


def test_app_blank_sample_ids_block_validation():
    at = _app()
    bad = _csv([("IDH1", "Missense_Mutation", "TCGA-AA-0001-01A"),
                ("TP53", "Missense_Mutation", "")])
    at.file_uploader[0].set_value(("bad.csv", bad, "text/csv")).run()
    assert any("missing or blank" in e.value for e in at.error)
    assert _button(at, "Validate").disabled
    assert _sample_selector(at) is None
    assert at.session_state["preprocessing_result"] is None


def test_app_file_without_sample_column_needs_confirmation():
    at = _app()
    plain = _csv([("IDH1", "Missense_Mutation"), ("TP53", "Nonsense_Mutation"),
                  ("ATRX", "Frame_Shift_Del")],
                 header=("Hugo_Symbol", "Variant_Classification"))
    at.file_uploader[0].set_value(("plain.csv", plain, "text/csv")).run()
    assert any("treated as ONE tumour sample" in w.value for w in at.warning)
    assert _button(at, "Validate").disabled

    at.checkbox[0].check().run()
    assert not _button(at, "Validate").disabled
    metrics = _validate_and_predict(at)
    assert metrics["Predicted Cancer Class"] == "TCGA-LGG"
