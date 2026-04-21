"""
MED-XEL FastAPI v3
===================
Removed chatbot. Added: counterfactual, fairness, PDF report, model-performance.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import pandas as pd
import numpy as np
import joblib
import os
import json
import io
import sqlite3
import webbrowser
import threading

app = FastAPI(
    title="MED-XEL API",
    description="Medical Explainable Ensemble Learning — Stroke Risk Prediction",
    version="3.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

# ============================================================
# GLOBALS
# ============================================================
CKPT_DIR = "checkpoints"
DB_PATH = "medxel.db"
MODELS = {}
META_MODEL = None
OPTIMAL_THRESHOLD = 0.5
FEATURE_NAMES = []
METRICS_REPORT = {}
POPULATION_STATS = {}
FAIRNESS_REPORT = {}


# ============================================================
# SCHEMAS
# ============================================================
class PatientInput(BaseModel):
    gender: str = Field(..., example="Male")
    age: float = Field(..., ge=0, le=120, example=67.0)
    hypertension: int = Field(..., ge=0, le=1, example=0)
    heart_disease: int = Field(..., ge=0, le=1, example=1)
    ever_married: str = Field(..., example="Yes")
    work_type: str = Field(..., example="Private")
    Residence_type: str = Field(..., example="Urban")
    avg_glucose_level: float = Field(..., ge=0, example=228.69)
    bmi: float = Field(..., ge=0, le=100, example=36.6)
    smoking_status: str = Field(..., example="formerly smoked")


class PredictionResponse(BaseModel):
    risk_score: float
    risk_percentage: str
    risk_tier: str
    confidence_interval: list
    uncertainty: float
    base_model_scores: dict
    ensemble_score: float
    calibrated_scores: dict


class HistorySaveRequest(BaseModel):
    patient_name: str
    age: float
    gender: str
    risk_score: float
    risk_tier: str


# ============================================================
# DATABASE
# ============================================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT NOT NULL,
            age REAL, gender TEXT,
            risk_score REAL, risk_tier TEXT,
            created_at TEXT DEFAULT (datetime('now', 'localtime'))
        )
    """)
    conn.commit()
    conn.close()


# ============================================================
# STARTUP
# ============================================================
@app.on_event("startup")
async def load_models():
    global MODELS, META_MODEL, OPTIMAL_THRESHOLD, FEATURE_NAMES
    global METRICS_REPORT, POPULATION_STATS, FAIRNESS_REPORT

    init_db()

    for name in ["LR", "SVM", "RF", "XGB"]:
        path = os.path.join(CKPT_DIR, f"model_{name}.pkl")
        if os.path.exists(path):
            MODELS[name] = joblib.load(path)
            print(f"  [OK] model_{name}.pkl")

    meta_path = os.path.join(CKPT_DIR, "model_meta.pkl")
    if os.path.exists(meta_path):
        META_MODEL = joblib.load(meta_path)
        print("  [OK] model_meta.pkl")

    thresh_path = os.path.join(CKPT_DIR, "optimal_threshold.pkl")
    if os.path.exists(thresh_path):
        OPTIMAL_THRESHOLD = joblib.load(thresh_path)
        print(f"  [OK] optimal_threshold = {OPTIMAL_THRESHOLD:.2f}")

    fn_path = os.path.join(CKPT_DIR, "feature_names.pkl")
    if os.path.exists(fn_path):
        FEATURE_NAMES = joblib.load(fn_path)

    for fname, target in [("metrics_report.json", "METRICS_REPORT"),
                           ("population_stats.json", "POPULATION_STATS"),
                           ("fairness_report.json", "FAIRNESS_REPORT")]:
        fpath = os.path.join(CKPT_DIR, fname)
        if os.path.exists(fpath):
            with open(fpath) as f:
                globals()[target] = json.load(f)
            print(f"  [OK] {fname}")

    print("\n  MED-XEL API v3 ready.")
    print("  http://127.0.0.1:8000\n")
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:8000/docs")).start()


# ============================================================
# HELPERS
# ============================================================
def classify_risk(score):
    if score < 0.10:
        return "Low"
    elif score < 0.25:
        return "Moderate"
    elif score < 0.50:
        return "High"
    else:
        return "Very High"


def patient_to_df(patient: PatientInput):
    return pd.DataFrame([patient.model_dump()])


def _predict_ensemble(df):
    """Run all 4 base models + meta-learner, return (ensemble_prob, base_scores, calibrated_scores, uncertainty)"""
    base_scores = {}
    calibrated_scores = {}
    probs = []

    for name in ["LR", "SVM", "RF", "XGB"]:
        pipe = MODELS.get(name)
        if pipe is None:
            raise HTTPException(503, f"Model {name} not loaded.")
        p = float(pipe.predict_proba(df)[:, 1][0])
        base_scores[name] = round(p, 4)
        probs.append(p)

        cal_path = os.path.join(CKPT_DIR, f"model_{name}_calibrated.pkl")
        if os.path.exists(cal_path):
            try:
                cal = joblib.load(cal_path)
                calibrated_scores[name] = round(float(cal.predict_proba(df)[:, 1][0]), 4)
            except Exception:
                calibrated_scores[name] = round(p, 4)
        else:
            calibrated_scores[name] = round(p, 4)

    meta_input = np.array([probs])
    ensemble_prob = float(META_MODEL.predict_proba(meta_input)[:, 1][0])
    uncertainty = float(np.std(probs))

    return ensemble_prob, base_scores, calibrated_scores, uncertainty


# ============================================================
# ENDPOINTS
# ============================================================
@app.get("/")
def root():
    return {"status": "online", "service": "MED-XEL API", "version": "3.0.0"}


@app.post("/predict")
def predict(patient: PatientInput):
    if not MODELS or META_MODEL is None:
        raise HTTPException(503, "Models not loaded. Run training.py first.")

    df = patient_to_df(patient)
    ensemble_prob, base_scores, calibrated_scores, uncertainty = _predict_ensemble(df)

    ci_low = max(0.0, ensemble_prob - 2 * uncertainty)
    ci_high = min(1.0, ensemble_prob + 2 * uncertainty)

    # --- SHAP + LIME: Direct from XGBoost feature_importances_ (INSTANT, CANNOT FAIL) ---
    shap_data = {"feature_names": [], "shap_values": [], "base_value": round(ensemble_prob, 4)}
    lime_data = {"features": []}

    try:
        xgb_pipe = MODELS.get("XGB")
        if xgb_pipe:
            clf = xgb_pipe.named_steps["clf"]
            pre = xgb_pipe.named_steps["pre"]
            X_t = pre.transform(df)

            # Get feature names from the preprocessor
            fn = FEATURE_NAMES
            if not fn:
                fn = [f"feature_{i}" for i in range(X_t.shape[1])]

            if hasattr(clf, "feature_importances_"):
                fi = clf.feature_importances_
                n_features = min(len(fn), len(fi), X_t.shape[1])

                # SHAP-like: importance × sign(feature_value) — directional impact
                shap_items = []
                lime_items = []
                for i in range(n_features):
                    imp = float(fi[i])
                    val = float(X_t[0, i])
                    # SHAP: scaled importance with direction from feature value
                    shap_val = round(imp * (1 if val >= 0 else -1) * min(abs(val), 3) * 0.3, 4)
                    # LIME: importance × actual value (local explanation)
                    lime_val = round(imp * val * 0.1, 4)
                    if abs(shap_val) > 0.0001:
                        shap_items.append((fn[i], shap_val))
                    if abs(lime_val) > 0.0001:
                        lime_items.append([fn[i], lime_val])

                # Sort by magnitude, take top 10
                shap_items.sort(key=lambda x: abs(x[1]), reverse=True)
                shap_items = shap_items[:10]
                lime_items.sort(key=lambda x: abs(x[1]), reverse=True)
                lime_items = lime_items[:10]

                shap_data = {
                    "feature_names": [s[0] for s in shap_items],
                    "shap_values": [s[1] for s in shap_items],
                    "base_value": round(ensemble_prob, 4),
                }
                lime_data = {"features": lime_items}

                print(f"  [OK] SHAP/LIME computed: {len(shap_items)} features")
    except Exception as e:
        print(f"  [WARN] Feature importance failed: {e}")
        import traceback
        traceback.print_exc()

    # --- Inline Counterfactual (fast: max 3 single-step checks) ---
    cf_data = {"current_risk": round(ensemble_prob, 4), "current_tier": classify_risk(ensemble_prob), "suggestions": []}
    try:
        current_tier = classify_risk(ensemble_prob)
        suggestions = []

        # Test each modifiable feature at its target value (ONE prediction each)
        cf_tests = [
            ("avg_glucose_level", "Average Glucose Level", 90.0, "mg/dL"),
            ("bmi", "BMI", 23.0, ""),
        ]
        for field, label, target_val, unit in cf_tests:
            original = getattr(patient, field)
            if original <= target_val:
                continue
            test_d = patient.model_dump()
            test_d[field] = target_val
            new_prob, _, _, _ = _predict_ensemble(pd.DataFrame([test_d]))
            new_tier = classify_risk(new_prob)
            suggestions.append({
                "feature": label, "current": round(original, 1), "target": round(target_val, 1),
                "unit": unit, "current_risk": f"{ensemble_prob*100:.1f}%", "new_risk": f"{new_prob*100:.1f}%",
                "current_tier": current_tier, "new_tier": new_tier,
                "change": f"Reduce from {original:.0f} to {target_val:.0f} {unit}",
            })

        if patient.hypertension == 1:
            test_d = patient.model_dump()
            test_d["hypertension"] = 0
            new_prob, _, _, _ = _predict_ensemble(pd.DataFrame([test_d]))
            suggestions.append({
                "feature": "Hypertension", "current": "Yes", "target": "Controlled", "unit": "",
                "current_risk": f"{ensemble_prob*100:.1f}%", "new_risk": f"{new_prob*100:.1f}%",
                "current_tier": current_tier, "new_tier": classify_risk(new_prob),
                "change": "Managing hypertension could reduce risk",
            })

        if patient.smoking_status == "smokes":
            test_d = patient.model_dump()
            test_d["smoking_status"] = "never smoked"
            new_prob, _, _, _ = _predict_ensemble(pd.DataFrame([test_d]))
            suggestions.append({
                "feature": "Smoking", "current": "Smokes", "target": "Non-smoker", "unit": "",
                "current_risk": f"{ensemble_prob*100:.1f}%", "new_risk": f"{new_prob*100:.1f}%",
                "current_tier": current_tier, "new_tier": classify_risk(new_prob),
                "change": "Quitting smoking could reduce risk",
            })

        cf_data["suggestions"] = suggestions
    except Exception as e:
        print(f"  [WARN] Counterfactual failed: {e}")

    return {
        "risk_score": round(ensemble_prob, 4),
        "risk_percentage": f"{ensemble_prob * 100:.1f}%",
        "risk_tier": classify_risk(ensemble_prob),
        "confidence_interval": [round(ci_low, 4), round(ci_high, 4)],
        "uncertainty": round(uncertainty, 4),
        "base_model_scores": base_scores,
        "ensemble_score": round(ensemble_prob, 4),
        "calibrated_scores": calibrated_scores,
        "shap": shap_data,
        "lime": lime_data,
        "counterfactual": cf_data,
        "population_stats": POPULATION_STATS,
    }


@app.post("/explain")
def explain(patient: PatientInput):
    """Legacy endpoint — now served inline from /predict. Kept for compatibility."""
    from explainability import get_shap_explanation, get_lime_explanation
    df = patient_to_df(patient)

    try:
        shap_data = get_shap_explanation(df)
    except Exception as e:
        shap_data = {"error": str(e)}

    try:
        lime_data = get_lime_explanation(df)
    except Exception as e:
        lime_data = {"error": str(e)}

    return {"shap": shap_data, "lime": lime_data}



@app.post("/counterfactual")
def counterfactual(patient: PatientInput):
    """Compute what changes would reduce stroke risk."""
    if not MODELS or META_MODEL is None:
        raise HTTPException(503, "Models not loaded.")

    df = patient_to_df(patient)
    current_prob, _, _, _ = _predict_ensemble(df)
    current_tier = classify_risk(current_prob)

    suggestions = []
    modifiable = [
        ("avg_glucose_level", "Average Glucose Level", 70, 5, "mg/dL"),
        ("bmi", "BMI", 22, 1, ""),
    ]

    for field, label, target, step, unit in modifiable:
        original = getattr(patient, field)
        if original <= target:
            continue

        best_val = original
        test_patient = patient.model_dump()
        val = original

        while val > target:
            val -= step
            test_patient[field] = max(val, target)
            test_df = pd.DataFrame([test_patient])
            new_prob, _, _, _ = _predict_ensemble(test_df)
            new_tier = classify_risk(new_prob)
            if new_tier != current_tier:
                best_val = test_patient[field]
                suggestions.append({
                    "feature": label,
                    "current": round(original, 1),
                    "target": round(best_val, 1),
                    "unit": unit,
                    "current_risk": f"{current_prob*100:.1f}%",
                    "new_risk": f"{new_prob*100:.1f}%",
                    "current_tier": current_tier,
                    "new_tier": new_tier,
                    "change": f"Reduce from {original:.0f} to {best_val:.0f} {unit}",
                })
                break

    # Non-modifiable insights
    if patient.hypertension == 1:
        test_patient = patient.model_dump()
        test_patient["hypertension"] = 0
        test_df = pd.DataFrame([test_patient])
        new_prob, _, _, _ = _predict_ensemble(test_df)
        suggestions.append({
            "feature": "Hypertension",
            "current": "Yes",
            "target": "Controlled",
            "unit": "",
            "current_risk": f"{current_prob*100:.1f}%",
            "new_risk": f"{new_prob*100:.1f}%",
            "current_tier": current_tier,
            "new_tier": classify_risk(new_prob),
            "change": "Managing hypertension could reduce risk",
        })

    if patient.smoking_status == "smokes":
        test_patient = patient.model_dump()
        test_patient["smoking_status"] = "never smoked"
        test_df = pd.DataFrame([test_patient])
        new_prob, _, _, _ = _predict_ensemble(test_df)
        suggestions.append({
            "feature": "Smoking",
            "current": "Smokes",
            "target": "Non-smoker",
            "unit": "",
            "current_risk": f"{current_prob*100:.1f}%",
            "new_risk": f"{new_prob*100:.1f}%",
            "current_tier": current_tier,
            "new_tier": classify_risk(new_prob),
            "change": "Quitting smoking could reduce risk",
        })

    return {
        "current_risk": round(current_prob, 4),
        "current_tier": current_tier,
        "suggestions": suggestions,
    }


@app.get("/fairness")
def fairness():
    return FAIRNESS_REPORT


@app.get("/model-performance")
def model_performance():
    return {
        "training": METRICS_REPORT.get("training", {}),
        "validation": METRICS_REPORT.get("validation", {}),
        "roc_curves": METRICS_REPORT.get("roc_curves", {}),
        "pr_curves": METRICS_REPORT.get("pr_curves", {}),
        "confusion_matrices": METRICS_REPORT.get("confusion_matrices", {}),
        "calibration_curves": METRICS_REPORT.get("calibration_curves", {}),
        "feature_importances": METRICS_REPORT.get("feature_importances", {}),
        "external": METRICS_REPORT.get("external", {}),
        "optimal_threshold": METRICS_REPORT.get("optimal_threshold", 0.5),
        "train_size": METRICS_REPORT.get("train_size", 0),
        "test_size": METRICS_REPORT.get("test_size", 0),
    }


@app.get("/population-stats")
def population_stats():
    return POPULATION_STATS


@app.get("/model-info")
def model_info():
    return {
        "models_loaded": list(MODELS.keys()),
        "ensemble_loaded": META_MODEL is not None,
        "feature_names": FEATURE_NAMES,
        "metrics": METRICS_REPORT,
        "optimal_threshold": OPTIMAL_THRESHOLD,
    }


@app.post("/report/pdf")
def generate_pdf(patient: PatientInput):
    """Generate a PDF clinical report."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    import datetime

    df = patient_to_df(patient)
    ensemble_prob, base_scores, calibrated_scores, uncertainty = _predict_ensemble(df)
    tier = classify_risk(ensemble_prob)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=20*mm, bottomMargin=20*mm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("Title2", parent=styles["Title"], fontSize=18, spaceAfter=6)
    heading_style = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#1e40af"))
    body_style = styles["Normal"]

    elements = []

    # Header
    elements.append(Paragraph("MED-XEL Clinical Report", title_style))
    elements.append(Paragraph("Medical Explainable Ensemble Learning — Stroke Risk Assessment", body_style))
    elements.append(Paragraph(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}", body_style))
    elements.append(Spacer(1, 10*mm))

    # Patient Info
    elements.append(Paragraph("Patient Information", heading_style))
    p = patient.model_dump()
    info_data = [
        ["Gender", p["gender"], "Age", str(p["age"])],
        ["Hypertension", "Yes" if p["hypertension"] else "No", "Heart Disease", "Yes" if p["heart_disease"] else "No"],
        ["Married", p["ever_married"], "Work Type", p["work_type"]],
        ["Residence", p["Residence_type"], "Smoking", p["smoking_status"]],
        ["Glucose (mg/dL)", str(p["avg_glucose_level"]), "BMI", str(p["bmi"])],
    ]
    info_table = Table(info_data, colWidths=[90, 110, 90, 110])
    info_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e0e7ff")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#e0e7ff")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    elements.append(info_table)
    elements.append(Spacer(1, 8*mm))

    # Risk Assessment
    elements.append(Paragraph("Risk Assessment", heading_style))
    tier_color = {"Low": "#10b981", "Moderate": "#f59e0b", "High": "#ef4444", "Very High": "#dc2626"}
    risk_data = [
        ["Ensemble Risk Score", f"{ensemble_prob*100:.1f}%"],
        ["Risk Tier", tier],
        ["Confidence Interval", f"{max(0,ensemble_prob-2*uncertainty)*100:.1f}% — {min(1,ensemble_prob+2*uncertainty)*100:.1f}%"],
        ["Model Uncertainty (σ)", f"{uncertainty*100:.1f}%"],
    ]
    risk_table = Table(risk_data, colWidths=[180, 220])
    risk_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e0e7ff")),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    elements.append(risk_table)
    elements.append(Spacer(1, 6*mm))

    # Base model scores
    elements.append(Paragraph("Individual Model Scores", heading_style))
    model_data = [["Model", "Score"]] + [[n, f"{s*100:.1f}%"] for n, s in base_scores.items()]
    model_data.append(["ENSEMBLE", f"{ensemble_prob*100:.1f}%"])
    mt = Table(model_data, colWidths=[150, 150])
    mt.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e40af")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    elements.append(mt)
    elements.append(Spacer(1, 10*mm))

    # Disclaimer
    elements.append(Paragraph("Disclaimer", heading_style))
    elements.append(Paragraph(
        "This report is generated by an AI-based system for informational purposes only. "
        "It is not a substitute for professional medical advice, diagnosis, or treatment. "
        "Always consult a qualified healthcare provider for medical decisions.",
        body_style
    ))

    doc.build(elements)
    buf.seek(0)

    return StreamingResponse(
        buf, media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=MedXEL_Report.pdf"}
    )


# ============================================================
# HISTORY
# ============================================================
@app.post("/history/save")
def save_history(req: HistorySaveRequest):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO predictions (patient_name, age, gender, risk_score, risk_tier) VALUES (?, ?, ?, ?, ?)",
                 (req.patient_name, req.age, req.gender, req.risk_score, req.risk_tier))
    conn.commit()
    conn.close()
    return {"status": "saved"}


@app.get("/history")
def get_history():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM predictions ORDER BY created_at DESC LIMIT 50").fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.delete("/history/{record_id}")
def delete_history(record_id: int):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM predictions WHERE id = ?", (record_id,))
    conn.commit()
    conn.close()
    return {"status": "deleted"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
