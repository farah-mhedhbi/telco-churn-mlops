from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="Predict customer churn for telecommunications company",
    version="1.0.0"
)

model = None
scaler = None
feature_columns = None

@app.on_event("startup")
async def load_models():
    global model, scaler, feature_columns
    model = joblib.load('best_model.pkl')
    scaler = joblib.load('scaler.pkl')
    feature_columns = joblib.load('feature_columns.pkl')
    print("Models loaded successfully")

class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

class PredictionResponse(BaseModel):
    customer_id: str
    churn_prediction: int
    churn_probability: float
    risk_level: str
    prediction_interpretation: str

def preprocess_customer_data(data: CustomerData) -> pd.DataFrame:
    input_dict = {
        'gender': 1 if data.gender == 'Male' else 0,
        'SeniorCitizen': data.SeniorCitizen,
        'Partner': 1 if data.Partner == 'Yes' else 0,
        'Dependents': 1 if data.Dependents == 'Yes' else 0,
        'tenure': data.tenure,
        'PhoneService': 1 if data.PhoneService == 'Yes' else 0,
        'MultipleLines': 1 if data.MultipleLines == 'Yes' else 0,
        'OnlineSecurity': 1 if data.OnlineSecurity == 'Yes' else 0,
        'OnlineBackup': 1 if data.OnlineBackup == 'Yes' else 0,
        'DeviceProtection': 1 if data.DeviceProtection == 'Yes' else 0,
        'TechSupport': 1 if data.TechSupport == 'Yes' else 0,
        'StreamingTV': 1 if data.StreamingTV == 'Yes' else 0,
        'StreamingMovies': 1 if data.StreamingMovies == 'Yes' else 0,
        'PaperlessBilling': 1 if data.PaperlessBilling == 'Yes' else 0,
        'MonthlyCharges': data.MonthlyCharges,
        'TotalCharges': data.TotalCharges,
        'AvgMonthlyCharges': data.TotalCharges / (data.tenure + 1),
        'HasMultipleServices': 1 if data.MultipleLines == 'Yes' else 0,
        'HasMultipleLines': 1 if data.MultipleLines == 'Yes' else 0,
        'InternetService_DSL': 1 if data.InternetService == 'DSL' else 0,
        'InternetService_Fiber optic': 1 if data.InternetService == 'Fiber optic' else 0,
        'InternetService_No': 1 if data.InternetService == 'No' else 0,
        'Contract_Month-to-month': 1 if data.Contract == 'Month-to-month' else 0,
        'Contract_One year': 1 if data.Contract == 'One year' else 0,
        'Contract_Two year': 1 if data.Contract == 'Two year' else 0,
        'PaymentMethod_Bank transfer (automatic)': 1 if data.PaymentMethod == 'Bank transfer (automatic)' else 0,
        'PaymentMethod_Credit card (automatic)': 1 if data.PaymentMethod == 'Credit card (automatic)' else 0,
        'PaymentMethod_Electronic check': 1 if data.PaymentMethod == 'Electronic check' else 0,
        'PaymentMethod_Mailed check': 1 if data.PaymentMethod == 'Mailed check' else 0,
        'TenureCategory_0-1 year': 1 if data.tenure <= 12 else 0,
        'TenureCategory_1-2 years': 1 if 12 < data.tenure <= 24 else 0,
        'TenureCategory_2-4 years': 1 if 24 < data.tenure <= 48 else 0,
        'TenureCategory_4+ years': 1 if data.tenure > 48 else 0
    }
    df = pd.DataFrame([input_dict])
    df = df[feature_columns]
    numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'AvgMonthlyCharges']
    df[numerical_features] = scaler.transform(df[numerical_features])
    return df

@app.get("/")
async def root():
    return {"message": "Telco Customer Churn Prediction API", "status": "running"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict", response_model=PredictionResponse)
async def predict_churn(customer: CustomerData, customer_id: str = "Unknown"):
    try:
        input_df = preprocess_customer_data(customer)
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]
        if probability < 0.3:
            risk_level = "Low"
            interpretation = "Customer likely to stay"
        elif probability < 0.7:
            risk_level = "Medium"
            interpretation = "Customer at moderate risk of churn"
        else:
            risk_level = "High"
            interpretation = "Customer at high risk of churn - immediate action recommended"
        return PredictionResponse(
            customer_id=customer_id,
            churn_prediction=int(prediction),
            churn_probability=round(probability, 4),
            risk_level=risk_level,
            prediction_interpretation=interpretation
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
