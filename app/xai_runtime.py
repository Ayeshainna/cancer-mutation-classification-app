from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models/day6_step6M_final_ensemble"

APP_ROOT = PROJECT_ROOT

BACKGROUND_DIR = (
    APP_ROOT / "artifacts/xai_background_20261116_192105"
)

EXPECTED_FEATURES = 18506
EXPECTED_CLASSES = 10

MODEL_FILES = [
    "logistic_regression_final.joblib",
    "extra_trees_final.joblib",
    "xgboost_final.joblib"
]


def load_xai_base_resources():
    feature_table = pd.read_csv(
        MODEL_DIR / "feature_order.csv"
    )

    feature_names = feature_table["gene_symbol"].astype(str).tolist()

    if len(feature_names) != EXPECTED_FEATURES:
        raise ValueError("Unexpected feature count.")

    if len(set(feature_names)) != EXPECTED_FEATURES:
        raise ValueError("Feature names are not unique.")

    with open(
        MODEL_DIR / "class_order.json",
        "r",
        encoding="utf-8"
    ) as file:
        class_mapping = json.load(file)

    class_names = [
        class_mapping[str(i)]
        for i in range(EXPECTED_CLASSES)
    ]

    models = [
        joblib.load(MODEL_DIR / filename)
        for filename in MODEL_FILES
    ]

    for model in models:
        if int(model.n_features_in_) != EXPECTED_FEATURES:
            raise ValueError("Model feature count mismatch.")

        if not np.array_equal(
            np.asarray(model.classes_, dtype=int),
            np.arange(EXPECTED_CLASSES)
        ):
            raise ValueError("Model class order mismatch.")

    shap_background = sp.load_npz(
        BACKGROUND_DIR / "shap_background_row_110.npz"
    ).toarray().astype(np.float32)

    if shap_background.shape != (1, EXPECTED_FEATURES):
        raise ValueError("SHAP background shape mismatch.")

    if not np.isin(shap_background, [0, 1]).all():
        raise ValueError("SHAP background is not binary.")

    return {
        "models": models,
        "feature_names": feature_names,
        "class_names": class_names,
        "shap_background": shap_background
    }


def load_lime_training_background():
    background = sp.load_npz(
        BACKGROUND_DIR / "lime_training_background.npz"
    )

    if background.shape != (3555, EXPECTED_FEATURES):
        raise ValueError("LIME background shape mismatch.")

    if not np.isin(background.data, [0, 1]).all():
        raise ValueError("LIME background is not binary.")

    return background.toarray().astype(np.float32)


def ensemble_predict_proba(X, models):
    X = np.asarray(X, dtype=np.float32)

    if X.ndim == 1:
        X = X.reshape(1, -1)

    if X.shape[1] != EXPECTED_FEATURES:
        raise ValueError("Input feature count mismatch.")

    model_probabilities = []

    for model in models:
        probabilities = model.predict_proba(X)

        if probabilities.shape != (
            X.shape[0], EXPECTED_CLASSES
        ):
            raise ValueError("Unexpected probability shape.")

        if not np.isfinite(probabilities).all():
            raise ValueError("Non-finite model probabilities.")

        model_probabilities.append(probabilities)

    result = np.mean(
        np.stack(model_probabilities, axis=0),
        axis=0
    )

    if not np.isfinite(result).all():
        raise ValueError("Non-finite ensemble probabilities.")

    return result


def generate_shap_explanation(
    input_vector,
    resources,
    max_evals=37013
):
    import shap

    X = np.asarray(
        input_vector,
        dtype=np.float32
    ).reshape(1, -1)

    models = resources["models"]
    feature_names = resources["feature_names"]
    background = resources["shap_background"]

    def prediction_function(data):
        return ensemble_predict_proba(data, models)

    explainer = shap.PermutationExplainer(
        prediction_function,
        background,
        feature_names=feature_names
    )

    explanation = explainer(
        X,
        max_evals=max_evals
    )

    values = np.asarray(explanation.values)

    if values.ndim != 3:
        raise ValueError(
            f"Unexpected SHAP output shape: {values.shape}"
        )

    if values.shape[1] != EXPECTED_FEATURES:
        raise ValueError("SHAP feature dimension mismatch.")

    probabilities = ensemble_predict_proba(X, models)
    predicted_class = int(np.argmax(probabilities[0]))

    class_values = values[0, :, predicted_class]

    result = pd.DataFrame({
        "gene_symbol": feature_names,
        "shap_value": class_values,
        "absolute_shap_value": np.abs(class_values)
    })

    result = result.sort_values(
        "absolute_shap_value",
        ascending=False
    ).head(20).reset_index(drop=True)

    base_values = np.asarray(explanation.base_values)

    return {
        "table": result,
        "predicted_class_index": predicted_class,
        "predicted_probability": float(
            probabilities[0, predicted_class]
        ),
        "base_value": float(
            base_values.reshape(-1, EXPECTED_CLASSES)[
                0, predicted_class
            ]
        ),
        "evaluations": int(max_evals)
    }



def generate_approximate_shap_explanation(
    input_vector,
    resources,
    nsamples=1000,
    random_state=42
):
    """
    Generate a separate approximate SHAP explanation using SamplingExplainer.

    This function does not replace or modify the original
    PermutationExplainer-based SHAP methodology.
    """
    import shap

    X = np.asarray(
        input_vector,
        dtype=np.float32
    ).reshape(1, -1)

    if X.shape[1] != EXPECTED_FEATURES:
        raise ValueError("Input feature dimension mismatch.")

    if nsamples < 1:
        raise ValueError("nsamples must be positive.")

    models = resources["models"]
    feature_names = resources["feature_names"]
    background = resources["shap_background"]

    def prediction_function(data):
        return ensemble_predict_proba(data, models)

    explainer = shap.SamplingExplainer(
        prediction_function,
        background,
        feature_names=feature_names
    )

    # Preserve the application's global NumPy random state.
    previous_random_state = np.random.get_state()

    try:
        np.random.seed(random_state)

        raw_values = explainer.shap_values(
            X,
            nsamples=nsamples
        )

    finally:
        np.random.set_state(previous_random_state)

    if isinstance(raw_values, list):
        values = np.stack(
            [np.asarray(item) for item in raw_values],
            axis=-1
        )
    else:
        values = np.asarray(raw_values)

    if values.ndim != 3:
        raise ValueError(
            f"Unexpected approximate SHAP output shape: {values.shape}"
        )

    if values.shape[1] != EXPECTED_FEATURES:
        raise ValueError(
            "Approximate SHAP feature dimension mismatch."
        )

    probabilities = ensemble_predict_proba(X, models)
    predicted_class = int(np.argmax(probabilities[0]))

    if values.shape[2] != EXPECTED_CLASSES:
        raise ValueError(
            "Approximate SHAP class dimension mismatch."
        )

    class_values = values[0, :, predicted_class]

    result = pd.DataFrame({
        "gene_symbol": feature_names,
        "shap_value": class_values,
        "absolute_shap_value": np.abs(class_values)
    })

    result = result.sort_values(
        "absolute_shap_value",
        ascending=False
    ).head(20).reset_index(drop=True)

    base_values = np.asarray(explainer.expected_value).reshape(-1)

    if len(base_values) != EXPECTED_CLASSES:
        raise ValueError(
            "Approximate SHAP expected-value dimension mismatch."
        )

    return {
        "table": result,
        "predicted_class_index": predicted_class,
        "predicted_probability": float(
            probabilities[0, predicted_class]
        ),
        "base_value": float(base_values[predicted_class]),
        "nsamples": int(nsamples),
        "method": "SamplingExplainer"
    }


def generate_lime_explanation(
    input_vector,
    resources,
    training_background,
    num_samples=5000,
    num_features=20
):
    from lime.lime_tabular import LimeTabularExplainer

    X = np.asarray(
        input_vector,
        dtype=np.float32
    ).reshape(-1)

    models = resources["models"]
    feature_names = resources["feature_names"]
    class_names = resources["class_names"]

    probabilities = ensemble_predict_proba(
        X.reshape(1, -1),
        models
    )

    predicted_class = int(np.argmax(probabilities[0]))

    categorical_names = {
        index: ["No mutation", "Mutation"]
        for index in range(EXPECTED_FEATURES)
    }

    explainer = LimeTabularExplainer(
        training_data=training_background,
        feature_names=feature_names,
        class_names=class_names,
        categorical_features=list(range(EXPECTED_FEATURES)),
        categorical_names=categorical_names,
        discretize_continuous=False,
        mode="classification",
        random_state=20261109,
        kernel_width=50
    )

    explanation = explainer.explain_instance(
        X,
        predict_fn=lambda data: ensemble_predict_proba(
            data, models
        ),
        labels=(predicted_class,),
        num_features=num_features,
        num_samples=num_samples
    )

    local_weights = explanation.as_map()[predicted_class]

    result = pd.DataFrame([
        {
            "gene_symbol": feature_names[int(index)],
            "lime_weight": float(weight),
            "absolute_lime_weight": abs(float(weight))
        }
        for index, weight in local_weights
    ])

    result = result.sort_values(
        "absolute_lime_weight",
        ascending=False
    ).head(num_features).reset_index(drop=True)

    return {
        "table": result,
        "predicted_class_index": predicted_class,
        "predicted_probability": float(
            probabilities[0, predicted_class]
        ),
        "local_prediction": float(
            np.asarray(explanation.local_pred).reshape(-1)[0]
        ),
        "samples": int(num_samples),
        "features": int(num_features)
    }
