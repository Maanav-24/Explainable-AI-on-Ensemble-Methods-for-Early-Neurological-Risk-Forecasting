# MED-XEL — Complete Project Task Checklist (Final)

## A. Project Setup
- [x] Create project directory structure (`backend/`, `frontend/`)
- [x] Place 3 stroke datasets in `backend/dataset/`: `healthcare-dataset-stroke-data.csv` (primary), `dataset.csv`, `full_data.csv`
- [x] Initialize Vite + React frontend with `npm create vite@latest ./`
- [x] Install frontend deps: `react`, `react-dom`, `recharts`, `framer-motion`
- [x] Install backend deps: `fastapi`, `uvicorn`, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `imbalanced-learn`, `shap`, `lime`, `joblib`, `matplotlib`, `reportlab`

## B. ML Training Pipeline (`training.py`)
- [x] Load and preprocess primary dataset (drop `id`, filter "Other" gender)
- [x] Define features: NUM = `[age, avg_glucose_level, bmi, hypertension, heart_disease]`, CAT = `[gender, ever_married, work_type, Residence_type, smoking_status]`
- [x] Build `ColumnTransformer` preprocessor (median imputer + StandardScaler for numeric, constant imputer + OneHotEncoder for categorical)
- [x] Implement 4 base models: LR, SVM-RBF, RF (800 trees), XGB (800 estimators)
- [x] Use `ImbPipeline` with SMOTE (sampling_strategy=0.3) inside each fold
- [x] Stratified 80/20 train/test split + 5-fold CV for OOF meta-learner predictions
- [x] Train LR meta-learner on stacked base model probabilities
- [x] Save individual model pipelines, preprocessor, feature names, meta-learner to `checkpoints/`
- [x] Compute and save: ROC curves, PR curves, confusion matrices, calibration curves, fairness audit (gender + age groups)
- [x] Compute population statistics (mean, std, min, max for numeric features)
- [x] External validation on `dataset.csv` and `full_data.csv`
- [x] Export `metrics_report.json` with training + validation + external results

## C. FastAPI Backend (`app.py`)
- [x] Load all models, meta-learner, preprocessor, feature names, metrics, population stats on startup
- [x] `_predict_ensemble(df)` → runs 4 base models + meta-learner, returns (prob, scores, calibrated, uncertainty)
- [x] **Single-call `/predict`** endpoint returning ALL data:
  - [x] Risk score, percentage, tier, confidence interval, uncertainty
  - [x] Base model scores + ensemble score
  - [x] **Inline SHAP** via `feature_importances_` × standardized patient values (instant, no TreeExplainer)
  - [x] **Inline LIME proxy** via `feature_importances_` × patient values (instant, no sampling)
  - [x] **Inline counterfactual** suggestions (max 4 single-step checks, not iterative loop)
  - [x] **Inline population stats** (direct dict lookup)
- [x] Legacy `/explain` endpoint (kept for compatibility)
- [x] Legacy `/counterfactual` endpoint (kept for compatibility)
- [x] `/model-performance` endpoint (returns `metrics_report.json` with training metrics included)
- [x] `/fairness` endpoint
- [x] `/population-stats` endpoint
- [x] `/report/pdf` endpoint (generates downloadable clinical PDF report)
- [x] `/history` endpoints (save, get, delete) with SQLite database
- [x] Vite proxy config: frontend port 5173 → backend port 8000

## D. Explainability Module (`explainability.py`)
- [x] `get_shap_explanation(df)` using TreeExplainer on XGB model (legacy, used by `/explain`)
- [x] `get_lime_explanation(df)` using LimeTabularExplainer with 100 samples (legacy, used by `/explain`)
- [x] Note: `/predict` does NOT depend on this module — it uses direct `feature_importances_` instead

## E. Frontend — React + Recharts + Framer Motion (`App.jsx`, `index.css`)
- [x] Premium glassmorphic dark theme (CSS custom properties: `--bg-primary`, `--accent-blue`, etc.)
- [x] Google Fonts: Inter or Outfit
- [x] 4-tab navigation: Clinical Assessment, Results & Insights, Model Performance, History

### Tab 1: Clinical Assessment (Chatbot-Style)
- [x] Conversational UI: bot asks questions one at a time
- [x] Quick-reply buttons for categorical fields (gender, smoking, etc.)
- [x] Number inputs for numeric fields (age, glucose, BMI)
- [x] **Bug fix**: `key={currentQ}` on input fields to reset between questions
- [x] Send button (➤) for submitting numeric inputs
- [x] Reset button to start over
- [x] "Analyze Stroke Risk" button triggers single `/predict` call

### Tab 2: Results & Insights
- [x] Custom SVG semicircular risk gauge (`viewBox="0 0 220 110"`, `r=70`, `stroke-width: 14`, `drop-shadow: 4px`)
- [x] Confidence interval bar
- [x] Model ensemble breakdown (individual scores for LR, SVM, RF, XGB + ENSEMBLE)
- [x] Combined SHAP vs LIME grouped bar chart (Recharts `BarChart` with `Cell` coloring: red=positive, blue=negative)
- [x] Feature contribution donut chart
- [x] Actionable recommendations (counterfactual cards)
- [x] Patient vs Population benchmarks (radar/bar charts)
- [x] What-If analysis sliders (age, glucose, BMI)
- [x] PDF report download button

### Tab 3: Model Performance
- [x] Training Set Metrics table (first position)
- [x] Test Set Metrics table (second position)
- [x] Placeholder message if metrics are missing ("Run training.py to generate")
- [x] ROC Curves (Recharts LineChart, legend at top with `verticalAlign="top"`, bottom margin 50px, x-axis label offset 30px)
- [x] `connectNulls={true}` on ROC lines
- [x] `legendType="none"` on random baseline line (hides "random" from legend)
- [x] Confusion Matrix grid
- [x] Fairness audit tables (gender + age groups)

### Tab 4: History
- [x] Save/load/delete patient assessment records
- [x] SQLite-backed persistence

## F. Integration & Performance
- [x] Frontend `predict()` makes ONE fetch to `/predict`, sets all state instantly (`setPred`, `setExpl`, `setCfData`, `setPopStats`)
- [x] Zero background `fetch()` calls — no "Computing explanations..." spinner
- [x] Entire results tab renders instantly (< 2 seconds)
- [x] `overflow: visible` on gauge container to prevent clipping

## G. Verification
- [x] SHAP/LIME bar chart renders immediately with prediction
- [x] Gauge arc displays correctly without red glow overflow
- [x] ROC chart legend does not overlap x-axis label
- [x] BMI input field is blank (not retaining glucose value)
- [x] Counterfactual and Population sections load instantly (no 15-20s delay)
- [x] Training metrics table appears at top of Performance tab
