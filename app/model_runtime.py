
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "day6_step6M_final_ensemble"
)

FEATURE_ORDER_PATH = MODEL_DIR / "feature_order.csv"
CLASS_ORDER_PATH = MODEL_DIR / "class_order.json"

MODEL_PATHS = {
    "logistic_regression": (
        MODEL_DIR / "logistic_regression_final.joblib"
    ),
    "extra_trees": (
        MODEL_DIR / "extra_trees_final.joblib"
    ),
    "xgboost": (
        MODEL_DIR / "xgboost_final.joblib"
    )
}

EXPECTED_CLASSES = [
    "TCGA-BRCA",
    "TCGA-HNSC",
    "TCGA-LGG",
    "TCGA-LUAD",
    "TCGA-LUSC",
    "TCGA-PRAD",
    "TCGA-SKCM",
    "TCGA-STAD",
    "TCGA-THCA",
    "TCGA-UCEC"
]


def load_class_order():

    with open(
        CLASS_ORDER_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        class_data = json.load(file)

    if not isinstance(class_data, dict):
        raise TypeError(
            "Expected class order dictionary."
        )

    expected_keys = [str(i) for i in range(10)]

    if set(class_data.keys()) != set(expected_keys):
        raise ValueError(
            "Class order must contain keys 0 through 9."
        )

    class_order = [
        class_data[str(i)]
        for i in range(10)
    ]

    if class_order != EXPECTED_CLASSES:
        raise ValueError(
            "Unexpected cancer class order."
        )

    return class_order


def load_frozen_models():

    feature_df = pd.read_csv(
        FEATURE_ORDER_PATH
    )

    if len(feature_df) != 18506:
        raise ValueError(
            "Expected 18506 features."
        )

    if feature_df["gene_symbol"].isna().any():
        raise ValueError(
            "Missing feature names."
        )

    if feature_df["gene_symbol"].duplicated().any():
        raise ValueError(
            "Duplicate feature names."
        )

    if feature_df["column_index"].tolist() != list(range(18506)):
        raise ValueError(
            "Invalid feature index order."
        )

    class_order = load_class_order()

    models = {}

    for name, path in MODEL_PATHS.items():

        if not path.exists():
            raise FileNotFoundError(str(path))

        model = joblib.load(path)

        if not hasattr(model, "predict_proba"):
            raise TypeError(
                f"{name} lacks predict_proba."
            )

        if getattr(model, "n_features_in_", None) != 18506:
            raise ValueError(
                f"{name} feature mismatch."
            )

        if not np.array_equal(
            np.asarray(model.classes_),
            np.arange(10)
        ):
            raise ValueError(
                f"{name} class mismatch."
            )

        models[name] = model

    return models, class_order


def predict_frozen_ensemble(
    preprocessing_result,
    models
):

    unknown = preprocessing_result.get(
        "unknown_genes",
        []
    )

    if unknown:
        raise ValueError(
            "Unknown genes detected. Prediction is blocked."
        )

    if "feature_vector" not in preprocessing_result:
        raise KeyError(
            "Missing feature_vector."
        )

    vector = np.asarray(
        preprocessing_result["feature_vector"]
    )

    if vector.shape != (18506,):
        raise ValueError(
            "Expected a 18506-feature vector."
        )

    if vector.dtype != np.uint8:
        raise TypeError(
            "Expected uint8 input."
        )

    if not set(np.unique(vector)).issubset({0, 1}):
        raise ValueError(
            "Input must be binary."
        )

    if vector.sum() == 0:
        raise ValueError(
            "All-zero input cannot be predicted."
        )

    X = csr_matrix(
        vector.reshape(1, -1),
        dtype=np.uint8
    )

    probability_rows = []

    for name in [
        "logistic_regression",
        "extra_trees",
        "xgboost"
    ]:

        if name not in models:
            raise ValueError(
                f"Missing model: {name}"
            )

        probabilities = np.asarray(
            models[name].predict_proba(X),
            dtype=np.float64
        )

        if probabilities.shape != (1, 10):
            raise ValueError(
                f"{name} probability shape mismatch."
            )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                f"{name} returned invalid probabilities."
            )

        if np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ValueError(
                f"{name} returned invalid probability values."
            )

        if not np.isclose(
            probabilities.sum(),
            1.0,
            atol=1e-5
        ):
            raise ValueError(
                f"{name} probabilities do not sum to one."
            )

        probability_rows.append(
            probabilities[0]
        )

    ensemble = np.mean(
        np.vstack(probability_rows),
        axis=0
    )

    if not np.isclose(
        ensemble.sum(),
        1.0,
        atol=1e-5
    ):
        raise ValueError(
            "Ensemble probabilities do not sum to one."
        )

    class_order = load_class_order()

    predicted_index = int(
        np.argmax(ensemble)
    )

    probability_table = pd.DataFrame({
        "Cancer_Class": class_order,
        "Probability": ensemble
    }).sort_values(
        "Probability",
        ascending=False
    ).reset_index(drop=True)

    return {
        "predicted_class": class_order[predicted_index],
        "predicted_class_index": predicted_index,
        "probabilities": ensemble,
        "probability_table": probability_table,
        "ensemble_method": "Equal-weight soft voting"
    }
