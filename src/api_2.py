# ========================= [0] Basic Imports =========================
import uvicorn, os, sys
from joblib import load
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from enum import Enum

sys.dont_write_bytecode = True  # Prevent .pyc files

# ========================= [1] Enumerations =========================
class GenderEnum(str, Enum):
    Male = "Male"
    Female = "Female"

class CountryEnum(str, Enum):
    USA = "USA"
    Canada = "Canada"
    UK = "UK"
    Australia = "Australia"
    Germany = "Germany"
    France = "France"
    India = "India"
    China = "China"
    Japan = "Japan"
    Brazil = "Brazil"

# ========================= [2] Request Schema =========================
class CancerPatient(BaseModel):
    Age                 : int = Field(..., ge=10, le=100, description="Patient age (10-100)")
    Gender              : GenderEnum
    Country             : CountryEnum
    Year                : int = Field(..., ge=2015, le=2024, description="Year (2015-2024)")
    Genetic_Risk        : float = Field(..., ge=0, le=10, description="Genetic risk score (0-10)")
    Air_Pollution       : float = Field(..., ge=0, le=10, description="Air pollution level (0-10)")
    Alcohol_Use         : float = Field(..., ge=0, le=10, description="Alcohol use level (0-10)")
    Smoking             : float = Field(..., ge=0, le=10, description="Smoking level (0-10)")
    Obesity_Level       : float = Field(..., ge=0, le=10, description="Obesity level (0-10)")
    Survival_Years      : float = Field(..., ge=0.5, le=15, description="Survival years (0.5-15)")
    Treatment_Cost_USD  : float = Field(..., ge=5000, le=150000, description="Treatment cost in USD (5K-150K)")
    Cancer_Stage        : int = Field(..., ge=0, le=4, description="Cancer stage (0-4)")

# ========================= [3] FastAPI Application =========================
app = FastAPI(
    title="Cancer Type & Severity Prediction API",
    description="Predicts cancer type (classification) and severity score (regression) with strict data validation.",
    version="1.0.0"
)

# ========================= [CORS Middleware] =========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========================= [4] Load Models & Encoders =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "output")

# Model paths
CLASSIFIER_PATH = os.path.join(OUTPUT_DIR, "best_model_C2.pkl")
REGRESSOR_PATH = os.path.join(OUTPUT_DIR, "best_model_R2.pkl")
GENDER_ENCODER_PATH = os.path.join(OUTPUT_DIR, "gender_encoder.pkl")
COUNTRY_ENCODER_PATH = os.path.join(OUTPUT_DIR, "country_encoder.pkl")
CLASS_ENCODER_PATH = os.path.join(OUTPUT_DIR, "class_encoder.pkl")
SCALER_PATH = os.path.join(OUTPUT_DIR, "scaler.pkl")

# Load models and encoders
clf_model = load(CLASSIFIER_PATH)
reg_model = load(REGRESSOR_PATH)
gender_encoder = load(GENDER_ENCODER_PATH)
country_encoder = load(COUNTRY_ENCODER_PATH)
class_encoder = load(CLASS_ENCODER_PATH)
scaler = load(SCALER_PATH)

# ========================= [5] Feature Engineering Functions =========================
def create_advanced_features(df):
    """Create highly discriminative features - matches training preprocessing."""
    df = df.copy()

    # -------- Core Interactions --------
    df["age_genetic"] = df["Age"] * df["Genetic_Risk"]
    df["age_stage"] = df["Age"] * df["Cancer_Stage"]
    df["smoking_pollution"] = df["Smoking"] * df["Air_Pollution"]
    df["genetic_stage"] = df["Genetic_Risk"] * df["Cancer_Stage"]

    # -------- Lifestyle Composites --------
    df["environmental_burden"] = 0.60 * df["Air_Pollution"] + 0.40 * df["Smoking"]
    df["lifestyle_risk"] = (
        0.40 * df["Smoking"]
        + 0.30 * df["Obesity_Level"]
        + 0.20 * df["Alcohol_Use"]
        + 0.10 * df["Air_Pollution"]
    )

    # -------- Cancer-specific Risk Profiles --------
    df["hormonal_risk"] = df["Obesity_Level"] * df["Genetic_Risk"]
    df["metabolic_risk"] = df["Obesity_Level"] * df["Alcohol_Use"]
    df["respiratory_risk"] = df["Smoking"] * df["Air_Pollution"]

    # -------- Age Brackets --------
    df["age_bracket"] = pd.cut(
        df["Age"], bins=[0, 30, 50, 70, 100], labels=[0, 1, 2, 3]
    ).astype(int)
    df["age_young"] = (df["Age"] < 40).astype(int)
    df["age_old"] = (df["Age"] > 65).astype(int)

    # -------- Stage-based Features --------
    df["early_stage"] = (df["Cancer_Stage"] <= 1).astype(int)
    df["late_stage"] = (df["Cancer_Stage"] >= 3).astype(int)
    df["severity_stage_ratio"] = df["Target_Severity_Score"] / (df["Cancer_Stage"] + 1)

    # -------- Treatment Intensity --------
    df["cost_per_survival"] = df["Treatment_Cost_USD"] / (df["Survival_Years"] + 1)
    df["cost_severity"] = df["Treatment_Cost_USD"] * df["Target_Severity_Score"]

    # -------- Polynomial Features --------
    df["genetic_squared"] = df["Genetic_Risk"] ** 2
    df["smoking_squared"] = df["Smoking"] ** 2
    df["obesity_squared"] = df["Obesity_Level"] ** 2

    # -------- Ratios --------
    df["genetic_vs_lifestyle"] = df["Genetic_Risk"] / (df["lifestyle_risk"] + 1)
    df["smoking_vs_alcohol"] = df["Smoking"] / (df["Alcohol_Use"] + 1)

    return df


# ========================= [6] Routes =========================
@app.get("/")
def root():
    return {"message": "Cancer Prediction API is running.. Visit /docs for API documentation."}

@app.get("/healthcheck")
def healthcheck():
    return {
        "status": "OK",
        "classifier_loaded": clf_model is not None,
        "regressor_loaded": reg_model is not None,
    }

@app.post("/predict")
def predict_cancer(patient: CancerPatient):
    # Convert JSON → pandas DataFrame
    data = pd.DataFrame([patient.dict()])

    # Add placeholder Target_Severity_Score for feature engineering (required by severity_stage_ratio & cost_severity)
    data["Target_Severity_Score"] = 5.0  # Temporary placeholder

    # Apply feature engineering (SAME AS TRAINING)
    data = create_advanced_features(data)

    # Drop Target_Severity_Score (not used for prediction, only for feature engineering)
    data = data.drop(columns=["Target_Severity_Score"], errors="ignore")

    # Encode categorical variables (SAME ORDER AS TRAINING)
    data["Gender"] = gender_encoder.transform(data["Gender"])
    data["Country"] = country_encoder.transform(data["Country"])

    # Scale features (SAME AS TRAINING)
    X_scaled = scaler.transform(data)

    # Predict cancer type (Classification)
    cancer_prediction = clf_model.predict(X_scaled)
    cancer_label = class_encoder.inverse_transform(cancer_prediction)[0]

    # Predict severity score (Regression)
    severity_prediction = reg_model.predict(X_scaled)
    severity_score = round(float(severity_prediction[0]), 2)

    return {
        "predicted_cancer_type": cancer_label,
        "predicted_severity_score": severity_score,
        "validated_input": patient.dict()
    }

# ========================= [7] Application Entry Point =========================
if __name__ == "__main__":
    uvicorn.run("api_2:app", host="127.0.0.1", port=7002, reload=True)
