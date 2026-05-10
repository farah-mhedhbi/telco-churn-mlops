# ChurnIQ — Telco Customer Churn Detection

> End-to-end MLOps pipeline for real-time customer churn prediction using Gradient Boosting, FastAPI, and an interactive analytics dashboard.

---

# Overview

ChurnIQ is a production-ready machine learning system that predicts the probability of customer churn for a telecommunications company. It combines static feature engineering, ensemble learning, and a real-time REST API to deliver explainable risk scores through a modern web dashboard.

---

# Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    ChurnIQ Pipeline                     │
│                                                         │
│  Raw Data ──▶ Preprocessing ──▶ Feature Engineering    │
│                                        │                │
│                                    SMOTE (balance)      │
│                                        │                │
│                              Model Training & Eval      │
│                          (GB · RF · Logistic Reg.)      │
│                                        │                │
│                                   MLflow Tracking       │
│                                        │                │
│                              best_model.pkl             │
│                                        │                │
│                              FastAPI /predict           │
│                                        │                │
│                            dashboard.html (UI)          │
└─────────────────────────────────────────────────────────┘
```

---

# Tech Stack

| Layer | Tools |
|---|---|
| Data processing | Pandas, NumPy, Scikit-learn |
| Imbalanced data | SMOTE (imbalanced-learn) |
| Modeling | Gradient Boosting, Random Forest, Logistic Regression |
| Explainability | SHAP |
| Experiment tracking | MLflow |
| API | FastAPI, Uvicorn, Pydantic |
| Monitoring | Evidently AI |
| Streaming (research) | Apache Kafka, Spark Streaming |
| Frontend | Vanilla HTML/CSS/JS, Chart.js |
| Containerization | Docker |

---

# Project Structure

```
churn/
├── app.py                          # FastAPI service
├── dashboard.html                  # Analytics dashboard
├── MLOps_Pipeline_Telco_Customer_Churn.ipynb  # Full pipeline notebook
├── best_model.pkl                  # Trained Gradient Boosting model
├── scaler.pkl                      # StandardScaler fitted on train set
├── feature_columns.pkl             # Ordered feature column list
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Container definition
├── mlruns/                         # MLflow experiment runs
└── venv/                           # Local virtual environment (not committed)
```

---

# Results

| Model | ROC-AUC | F1-Score | Recall | Precision |
|---|---|---|---|---|
| **Gradient Boosting** | **0.8317** | **0.6043** | **0.7110** | **0.5249** |
| Random Forest | 0.8201 | 0.5912 | 0.6987 | 0.5124 |
| Logistic Regression | 0.7834 | 0.5601 | 0.6543 | 0.4901 |

**Best model:** Gradient Boosting · selected by validation ROC-AUC

---

# Quickstart

### 1. Clone and set up environment

```bash
git clone <your-repo-url>
cd churn
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
pip install -r requirements.txt
```

### 2. Run the notebook

Open `MLOps_Pipeline_Telco_Customer_Churn.ipynb` in VSCode or Jupyter and run all cells. This will:
- Download and preprocess the dataset
- Train and compare models
- Log runs to MLflow
- Save `best_model.pkl`, `scaler.pkl`, `feature_columns.pkl`

### 3. Launch the API

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open the dashboard

Double-click `dashboard.html` in your file explorer. The dashboard connects automatically to the API at `localhost:8000`.

---

# API Reference

### `POST /predict`

Predict churn probability for a single customer.

**Query parameter:** `customer_id` (string)

**Request body example:**
```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 2,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 95.50,
  "TotalCharges": 191.00
}
```

**Response:**
```json
{
  "customer_id": "CUST-001",
  "churn_prediction": 1,
  "churn_probability": 0.8741,
  "risk_level": "High",
  "prediction_interpretation": "Customer at high risk of churn - immediate action recommended"
}
```

### `GET /health`

Returns API status and model load confirmation.

### `GET /docs`

Auto-generated Swagger UI for API exploration.

---

## Docker Deployment

```bash
# Build image
docker build -t churniq .

# Run container
docker run -p 8000:8000 churniq
```

---

## MLflow

```bash
# Launch MLflow UI
mlflow ui

# Then open
http://localhost:5000
```

---

## Risk Levels

| Probability | Level | Recommended Action |
|---|---|---|
| 0.00 – 0.30 | 🟢 Low | No immediate action |
| 0.30 – 0.70 | 🟡 Medium | Proactive retention offer |
| 0.70 – 1.00 | 🔴 High | Immediate intervention |

---

## Author

**Farah Mhedhbi**
AI & Data Science Engineer — Research in Trustworthy AI, Cybersecurity & Graph Intelligence
[farah.mhedhbi01@gmail.com](mailto:farah.mhedhbi01@gmail.com)

---

## Dataset

[Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
7,043 customers · 21 features · 26.5% churn rate