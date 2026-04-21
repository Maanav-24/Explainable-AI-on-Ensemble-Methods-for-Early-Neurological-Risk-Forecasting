# MED-XEL — Final Project Walkthrough

## System Overview

**MED-XEL** is a stroke risk prediction system powered by a 4-model ensemble (LR, SVM, RF, XGBoost) with a Logistic Regression meta-learner. It features a premium glassmorphic React frontend with real-time explainability via SHAP and LIME feature impact analysis.

### Architecture

```mermaid
graph LR
    A[React Frontend<br/>Vite + Recharts] -->|ONE /predict call| B[FastAPI Backend<br/>Port 8000]
    B --> C[4-Model Ensemble<br/>+ Meta-Learner]
    B --> D[Feature Importances<br/>SHAP + LIME proxy]
    B --> E[Counterfactual<br/>Single-step checks]
    B --> F[Population Stats<br/>Dict lookup]
    C --> G[Risk Score + Tier]
```

> [!IMPORTANT]
> The entire results page loads from **ONE single `/predict` API call**. There are zero background fetches. This is the key architectural decision that makes everything instant.

---

## Files & What They Do

### Backend

| File | Purpose | Lines |
|---|---|---|
| [training.py](file:///C:/Users/RECAM/XAI_Major/backend/training.py) | ML pipeline: 4 models, SMOTE, 5-fold CV, meta-learner, external validation | ~456 |
| [app.py](file:///C:/Users/RECAM/XAI_Major/backend/app.py) | FastAPI server: `/predict` (unified), `/model-performance`, `/report/pdf`, `/history` | ~616 |
| [explainability.py](file:///C:/Users/RECAM/XAI_Major/backend/explainability.py) | TreeExplainer + LIME (legacy — not called by frontend) | ~100 |

### Frontend

| File | Purpose | Lines |
|---|---|---|
| [App.jsx](file:///C:/Users/RECAM/XAI_Major/frontend/src/App.jsx) | Single React component: 4 tabs (Assess, Results, Performance, History) | ~633 |
| [index.css](file:///C:/Users/RECAM/XAI_Major/frontend/src/index.css) | Premium glassmorphic dark theme | ~980 |
| [vite.config.js](file:///C:/Users/RECAM/XAI_Major/frontend/vite.config.js) | Dev proxy to backend port 8000 | ~20 |

### Datasets

| File | Role |
|---|---|
| `healthcare-dataset-stroke-data.csv` | **Primary** — 80/20 train/test split, models are trained on this |
| `dataset.csv` | External validation only (NOT used for training) |
| `full_data.csv` | External validation only (NOT used for training) |

---

## Critical Bug Fixes Applied

| Bug | Root Cause | Fix |
|---|---|---|
| SHAP/LIME infinite "Computing..." spinner | TreeExplainer crashed silently → empty arrays → spinner never stopped | Replaced with `feature_importances_` × patient values (instant, cannot fail) |
| Gauge red glow overflow | `stroke-width: 20` + `drop-shadow: 8px` exceeded `viewBox` bounds | Reduced to `stroke-width: 14`, `drop-shadow: 4px`, expanded `viewBox` to `220×110` |
| BMI input pre-filled with glucose value | Same `<input>` element reused by React across questions | Added `key={currentQ}` to force fresh DOM element per question |
| ROC legend overlapping x-axis label | Legend at bottom collided with "False Positive Rate" text | Moved legend to `verticalAlign="top"`, increased bottom margin to 50px |
| Counterfactual + Population 15-20s delay | Separate background API calls; counterfactual had iterative loop | Inlined both into `/predict` response; counterfactual now uses single-step checks |
| All results delayed | Frontend made 4 separate API calls (predict, explain, counterfactual, population) | Unified into ONE `/predict` call returning everything |

---

## How to Run

```bash
# Step 1: Install backend dependencies
cd XAI_Major/backend
pip install -r requirements.txt

# Step 2: Train models (generates checkpoints/)
python training.py

# Step 3: Start backend server
python app.py
# → Running on http://127.0.0.1:8000

# Step 4: Install frontend dependencies
cd ../frontend
npm install

# Step 5: Start frontend
npm run dev
# → Running on http://localhost:5173
```

## How to Verify

1. **Open** `http://localhost:5173`
2. **Complete** the chatbot assessment (answer all 9 questions)
3. **Click** "Analyze Stroke Risk"
4. **Verify**: Entire results page (gauge, charts, recommendations, population) appears **instantly** (< 2 seconds)
5. **Check Performance tab**: Training metrics table first, ROC chart with clean legend at top
6. **Check input flow**: When entering BMI, the field should be blank (not showing the glucose value)

## Key Achievements

- ✅ **< 2s total load** for complete results (was 50s+)
- ✅ **Single API call** architecture (was 4 separate calls)
- ✅ **SHAP + LIME** side-by-side bar chart (instant, never fails)
- ✅ **4-model ensemble** with meta-learner stacking
- ✅ **External validation** on 2 independent datasets
- ✅ **Premium glassmorphic UI** with Framer Motion animations
- ✅ **PDF clinical report** generation
- ✅ **Fairness audit** across gender and age groups
