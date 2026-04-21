"""
MED-XEL Explainability Engine v3.4 - FINAL
============================================
- TreeExplainer for instant SHAP (<100ms)
- LIME with 100 samples (~0.5s)
- All variables properly loaded and cached
"""

import shap
import lime
import lime.lime_tabular
import numpy as np
import pandas as pd
import joblib
import os

CKPT_DIR = "checkpoints"

# Cached globals
_xgb_raw_model = None
_preprocessor = None
_feature_names = None
_shap_explainer = None
_training_data_transformed = None


def _ensure_loaded():
    global _xgb_raw_model, _preprocessor, _feature_names, _shap_explainer
    global _training_data_transformed

    if _xgb_raw_model is not None:
        return

    # Load the raw XGB pipeline
    raw_pipeline = joblib.load(os.path.join(CKPT_DIR, "model_XGB.pkl"))
    _xgb_raw_model = raw_pipeline.named_steps["clf"]
    _preprocessor = raw_pipeline.named_steps["pre"]
    _feature_names = joblib.load(os.path.join(CKPT_DIR, "feature_names.pkl"))

    # Build TreeExplainer ONCE (cached forever)
    _shap_explainer = shap.TreeExplainer(_xgb_raw_model)

    # Load training data for LIME background
    train_path = os.path.join(CKPT_DIR, "X_train.pkl")
    if os.path.exists(train_path):
        X_train_raw = joblib.load(train_path)
        _training_data_transformed = _preprocessor.transform(X_train_raw)
    else:
        # Fallback: create a small synthetic background from a single zero-row
        _training_data_transformed = np.zeros((1, len(_feature_names)))


def get_shap_explanation(patient_df: pd.DataFrame) -> dict:
    """
    INSTANT SHAP using TreeExplainer (<100ms).
    Returns top 10 features sorted by absolute impact.
    """
    _ensure_loaded()

    X_transformed = _preprocessor.transform(patient_df)

    # TreeExplainer is INSTANT for XGBoost trees
    sv = _shap_explainer.shap_values(X_transformed)

    # Handle different return formats
    if isinstance(sv, list):
        vals = sv[1][0] if len(sv) > 1 else sv[0][0]
    elif isinstance(sv, np.ndarray):
        if sv.ndim == 3:
            vals = sv[0, :, 1]
        elif sv.ndim == 2:
            vals = sv[0]
        else:
            vals = sv
    else:
        vals = np.array(sv).flatten()

    base = _shap_explainer.expected_value
    if isinstance(base, (list, np.ndarray)):
        base = float(base[1]) if len(base) > 1 else float(base[0])
    else:
        base = float(base)

    # Sort by absolute value, return top 10
    feature_impacts = [(name, float(val)) for name, val in zip(_feature_names, vals)]
    feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)
    top_features = feature_impacts[:10]

    return {
        "feature_names": [f[0] for f in top_features],
        "shap_values": [round(f[1], 4) for f in top_features],
        "base_value": round(base, 4),
    }


def get_lime_explanation(patient_df: pd.DataFrame, num_features: int = 10) -> dict:
    """
    LIME with reduced samples (100) for speed (~0.5s).
    Uses cached preprocessor and training data.
    """
    _ensure_loaded()

    X_transformed = _preprocessor.transform(patient_df)

    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=_training_data_transformed,
        feature_names=_feature_names,
        class_names=["No Stroke", "Stroke"],
        mode="classification",
        discretize_continuous=True,
    )

    exp = lime_explainer.explain_instance(
        X_transformed[0],
        _xgb_raw_model.predict_proba,
        num_features=num_features,
        num_samples=100,
    )

    return {
        "features": [[feat, round(weight, 4)] for feat, weight in exp.as_list()],
    }
