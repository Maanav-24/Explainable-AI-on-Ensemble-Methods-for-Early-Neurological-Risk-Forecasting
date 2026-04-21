# MED-XEL: Medical Explainable Ensemble Learning

Advanced Stroke Risk Prediction System using Stacked Ensemble ML + Explainable AI.

## Architecture

```
XAI_Major/
├── backend/
│   ├── dataset/                  # 3 CSV datasets
│   ├── checkpoints/              # Saved models (.pkl) after training
│   ├── requirements.txt          # Python dependencies
│   ├── training.py               # Training pipeline (4 models + ensemble)
│   ├── explainability.py         # SHAP + LIME engine
│   └── app.py                    # FastAPI server
├── frontend/
│   ├── src/
│   │   ├── App.jsx               # Main app (chatbot + dashboard)
│   │   ├── index.css             # Dark glassmorphism theme
│   │   └── main.jsx              # React entry
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
└── README.md
```

## Quick Start (all commands in CMD)

### 1. Activate conda env
```cmd
conda activate medxel
```

### 2. Install Python dependencies
```cmd
cd backend
pip install -r requirements.txt
```

### 3. Train models
```cmd
python training.py
```
This trains LR, SVM, RF, XGBoost + Stacked Ensemble and saves to `checkpoints/`.

### 4. Start API server
```cmd
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### 5. Install & start frontend (new CMD window)
```cmd
cd frontend
npm install
npm run dev
```

### 6. Open browser
Go to `http://localhost:3000`

## Models

| Model | Description |
|-------|------------|
| LR | Logistic Regression (balanced, C=0.1) |
| SVM | RBF kernel SVC (balanced, probability) |
| RF | Random Forest (200 trees, depth=12) |
| XGB | XGBoost (200 rounds, scale_pos_weight=19) |
| ENSEMBLE | Stacked LR meta-learner on base model probabilities |

## XAI Methods

- **SHAP** (TreeExplainer): Global + local feature importance
- **LIME** (TabularExplainer): Local interpretable model
