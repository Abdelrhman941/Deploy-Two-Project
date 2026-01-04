# **⇒ Cancer Type & Severity Prediction System**

[![Python Version](https://img.shields.io/badge/python-3.9.23-blue.svg)](https://www.python.org/downloads/) [![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/) [![MLflow](https://img.shields.io/badge/MLflow-2.22.0-blue.svg)](https://mlflow.org/) [![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](Dockerfile)

A production-ready machine learning system that predicts cancer type (classification) and severity score (regression) using ensemble methods (Random Forest, XGBoost, LightGBM) with MLflow experiment tracking, FastAPI backend, and an interactive web interface.

<body>
    <div style = "
        width: 100%;
        height: 20px;
        background: linear-gradient(to right,rgb(212, 238, 235),rgb(212, 238, 235));">
    </div>
</body>

## **⇒ Quick Start**

### **- Automated Setup (Recommended)**

Run the automated setup script that handles environment creation, dependencies, MLflow, and API:

```bash
bash run.sh
```

This interactive script will:
1. ✅ Create/activate conda environment
2. ✅ Install dependencies from `requirements.txt`
3. ✅ Start MLflow UI (http://localhost:5001)
4. ✅ Optionally run model training
5. ✅ Start FastAPI server (http://localhost:7002)

<body>
    <div style = "
        width: 100%;
        height: 20px;
        background: linear-gradient(to right,rgb(212, 238, 235),rgb(212, 238, 235));">
    </div>
</body>

## **⇒ Installation**

### **- Method 1️⃣: Local Setup**

#### **Step 1: Create Conda Environment**

```bash
conda create -n deploy python=3.9.23
conda activate deploy
```

#### **Step 3: Install Dependencies**

```bash
pip install -r requirements.txt
```

#### **Step 4: Start MLflow UI**

Open a terminal and run:

```bash
mlflow ui --port 5001
```

> 🔗 Access MLflow at: [http://127.0.0.1:5001](http://127.0.0.1:5001)

#### **Step 5: Train Model (Optional)**

```bash
python src/test_2.py
```

**With custom parameters:**

```bash
python src/test_2.py -n 300 -d 15 -xlr 0.05 -llr 0.07
```

#### **Step 6: Start FastAPI Server**

In a new terminal:

```bash
conda activate deploy
python src/api_2.py
```

> 🔗 API : [http://127.0.0.1:7002](http://127.0.0.1:7002)
> 🔗 API Doc: [http://127.0.0.1:7002/docs](http://127.0.0.1:7002/docs)

#### **Step 7: Open Frontend**

Simply open `frontend/index.html` in your browser.

---

### **- Method 2️⃣: Docker**

#### **Step 1: Build Docker Image**

```bash
docker build -t cancer_app .
```

#### **Step 2: Run Container**

```bash
docker run -p 7002:7002 -p 5001:5001 cancer_app
```

> **Exposed Ports:**
> - `7002`: FastAPI server
> - `5001`: MLflow UI (optional)

#### **Step 3: Access Services**

- **API Docs**: [http://127.0.0.1:7002/docs](http://127.0.0.1:7002/docs)
- **Frontend**: Open `frontend/index.html` in your browser

#### **Stop & Remove Container**

```bash
# List running containers
docker ps

# Stop container
docker stop <container_id>

# Remove container
docker rm <container_id>
```

<body>
    <div style = "
        width: 100%;
        height: 20px;
        background: linear-gradient(to right,rgb(212, 238, 235),rgb(212, 238, 235));">
    </div>
</body>

## **🗂️ Project Structure**

```
Cancer_Prediction_System/
├── data/                                      # Dataset directory
│   └── global_cancer_patients_2015_2024.csv
├── frontend/                                  # Web interface
│   └── cancer_predictor.html                  # Main HTML page
├── notebook/                                  # Exploratory analysis
│   └── test2.ipynb                            # EDA & model experimentation
├── output/                                    # Generated artifacts   'I removed them to upload on Drive'
│   ├── best_model_C2.pkl                      # Classification model
│   ├── best_model_R2.pkl                      # Regression model
│   ├── gender_encoder.pkl                     # Gender label encoder
│   ├── country_encoder.pkl                    # Country label encoder
│   ├── class_encoder.pkl                      # Cancer type encoder
│   ├── scaler.pkl                             # Standard scaler
│   ├── classification_results_cancer.csv      # Classification results
│   └── regression_results_cancer.csv          # Regression results
├── src/                                       # Source code
│   ├── api_2.py                               # FastAPI application
│   └── test_2.py                              # Model training script
├── Dockerfile                                 # Docker configuration
├── helperFunction.py                          # Utility functions
├── README.md                                  # Project documentation
├── requirements.txt                           # Python dependencies
└── run.sh                                     # Automated setup script
```

<body>
    <div style = "
        width: 100%;
        height: 20px;
        background: linear-gradient(to right,rgb(212, 238, 235),rgb(212, 238, 235));">
    </div>
</body>

## **⇒ Model Training**

### **Custom Training Parameters**

```bash
python src/test_2.py -n <n_estimators> -d <max_depth> -xlr <xgb_learning_rate> -llr <lgbm_learning_rate>
```

**Example:**
```bash
python src/test_2.py -n 300 -d 15 -xlr 0.05 -llr 0.07
```

### **Tracked Metrics**

#### **Classification (Cancer Type Prediction)**
- Accuracy (Train & Test)
- Balanced Accuracy
- F1 Score (Macro & Micro)
- ROC-AUC Score (Macro & Micro)
- Accuracy Gap (overfitting indicator)
- Cross-Validation Scores
- Confusion Matrix
- Training Time

#### **Regression (Severity Score Prediction)**
- R² Score (Train & Test)
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Gap (overfitting indicator)
- Training Time
- Predicted vs Actual Scatter Plot

<body>
    <div style = "
        width: 100%;
        height: 20px;
        background: linear-gradient(to right,rgb(212, 238, 235),rgb(212, 238, 235));">
    </div>
</body>

## **⇒ API Endpoints**

### **Base URL**
```
http://127.0.0.1:7002
```

### **Available Endpoints**

#### **1. Health Check**
```http
GET /
```
Returns API status message.

#### **2. Health Check (Detailed)**
```http
GET /healthcheck
```
Returns detailed status of loaded models.

**Response:**
```json
{
  "status": "OK",
  "classifier_loaded": true,
  "regressor_loaded": true
}
```

#### **3. Predict Cancer Type & Severity**
```http
POST /predict
```

**Request Body:**
```json
{
  "Age": 71,
  "Gender": "Male",
  "Country": "UK",
  "Year": 2021,
  "Genetic_Risk": 6.4,
  "Air_Pollution": 2.8,
  "Alcohol_Use": 9.5,
  "Smoking": 0.9,
  "Obesity_Level": 8.7,
  "Survival_Years": 5.9,
  "Treatment_Cost_USD": 62913.44,
  "Cancer_Stage": 3
}
```

**Response:**
```json
{
  "predicted_cancer_type": "Colon",
  "predicted_severity_score": 6.4,
  "validated_input": {
    "Age": 71,
    "Gender": "Male",
    "Country": "UK",
    "Year": 2021,
    "Genetic_Risk": 6.4,
    "Air_Pollution": 2.8,
    "Alcohol_Use": 9.5,
    "Smoking": 0.9,
    "Obesity_Level": 8.7,
    "Survival_Years": 5.9,
    "Treatment_Cost_USD": 62913.44,
    "Cancer_Stage": 3
  }
}
```

<body>
    <div style = "
        width: 100%;
        height: 20px;
        background: linear-gradient(to right,rgb(212, 238, 235),rgb(212, 238, 235));">
    </div>
</body>

## **⇒ Input Field Validations**

| Field | Type | Range/Values | Description |
|-------|------|--------------|-------------|
| **Age** | Integer | 10-100 | Patient's age in years |
| **Gender** | String | Male, Female | Patient's gender |
| **Country** | String | USA, Canada, UK, Australia, Germany, France, India, China, Japan, Brazil | Patient's country |
| **Year** | Integer | 2015-2024 | Diagnosis year |
| **Genetic_Risk** | Float | 0-10 | Hereditary risk score |
| **Air_Pollution** | Float | 0-10 | Environmental exposure level |
| **Alcohol_Use** | Float | 0-10 | Alcohol consumption level |
| **Smoking** | Float | 0-10 | Smoking level |
| **Obesity_Level** | Float | 0-10 | Body mass index indicator |
| **Survival_Years** | Float | 0.5-15 | Expected survival in years |
| **Treatment_Cost_USD** | Float | 5000-150000 | Treatment cost in USD |
| **Cancer_Stage** | Integer | 0-4 | Current cancer stage |

<body>
    <div style = "
        width: 100%;
        height: 20px;
        background: linear-gradient(to right,rgb(212, 238, 235),rgb(212, 238, 235));">
    </div>
</body>

## **⇒ Test Cases**

### **Test Case 1: High-Risk Lung Cancer**
```json
{
  "Age": 65,
  "Gender": "Male",
  "Country": "USA",
  "Year": 2023,
  "Genetic_Risk": 5.0,
  "Air_Pollution": 9.0,
  "Alcohol_Use": 3.0,
  "Smoking": 9.5,
  "Obesity_Level": 4.0,
  "Survival_Years": 3.0,
  "Treatment_Cost_USD": 80000,
  "Cancer_Stage": 3
}
```
**Expected Output:** Lung Cancer with high severity score

### **Test Case 2: Medium-Risk Colon Cancer**
```json
{
  "Age": 71,
  "Gender": "Male",
  "Country": "UK",
  "Year": 2021,
  "Genetic_Risk": 6.4,
  "Air_Pollution": 2.8,
  "Alcohol_Use": 9.5,
  "Smoking": 0.9,
  "Obesity_Level": 8.7,
  "Survival_Years": 5.9,
  "Treatment_Cost_USD": 62913.44,
  "Cancer_Stage": 3
}
```
**Expected Output:** Colon Cancer with medium-high severity

### **Test Case 3: Lower-Risk Breast Cancer**
```json
{
  "Age": 45,
  "Gender": "Female",
  "Country": "Canada",
  "Year": 2022,
  "Genetic_Risk": 8.5,
  "Air_Pollution": 3.0,
  "Alcohol_Use": 2.0,
  "Smoking": 1.0,
  "Obesity_Level": 8.0,
  "Survival_Years": 7.0,
  "Treatment_Cost_USD": 55000,
  "Cancer_Stage": 1
}
```
**Expected Output:** Breast Cancer with lower severity

<body>
    <div style = "
        width: 100%;
        height: 20px;
        background: linear-gradient(to right,rgb(212, 238, 235),rgb(212, 238, 235));">
    </div>
</body>

## **⇒ Troubleshooting**

### **Issue: "uvicorn not found"**
**Solution:**
```bash
pip install uvicorn fastapi
```

### **Issue: MLflow won't start**
**Solution:**
```bash
pip install mlflow
mlflow ui --host 127.0.0.1 --port 5000
```

### **Issue: Port already in use**
**Solution:**
```bash
# Kill process using port 8000
# Windows:
netstat -ano | findstr :8000
taskkill /PID <PID> /F

# Linux/Mac:
lsof -ti:8000 | xargs kill -9
```

### **Issue: Models not found**
**Solution:**
- Run training first: `python src/test_2.py`
- Models will be saved in `output/` directory

<body>
    <div style = "
        width: 100%;
        height: 20px;
        background: linear-gradient(to right,rgb(212, 238, 235),rgb(212, 238, 235));">
    </div>
</body>



## **⇒ Model Performance**

### **Classification Models**
The system trains and compares multiple models:
- Random Forest Classifier
- XGBoost Classifier
- LightGBM Classifier

**Best Model Selection:**
- Automatically selects model with highest test accuracy
- Saves to `output/best_model_C2.pkl`

### **Regression Models**
The system trains and compares multiple models:
- Linear Regression
- Ridge CV
- Lasso CV
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor
- LightGBM Regressor

**Best Model Selection:**
- Automatically selects model with highest R² score
- Saves to `output/best_model_R2.pkl`

<body>
    <div style = "
        width: 100%;
        height: 20px;
        background: linear-gradient(to right,rgb(212, 238, 235),rgb(212, 238, 235));">
    </div>
</body>

<div align="center" , style="font-size: 30px; font-weight: bold; font-family: 'Times New Roman';">
.. This is for DEPI Deployment task ..
</div>

<div align="center" , style="font-size: 20px; font-weight: bold; font-family: 'Times New Roman';">
THANK YOU FOR VISITING!
</div>
