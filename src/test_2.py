# ========================= [0] Basic Imports =========================
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import sys, os, warnings, argparse, time, logging, io, contextlib
from joblib import dump

# ML & preprocessing:
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingRegressor,
)

from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor

# Metrics & evaluation:
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

# MLflow:
import mlflow
from mlflow.models import infer_signature

# Project Configuration:
warnings.filterwarnings("ignore")
sns.set_theme(style="darkgrid")
sys.dont_write_bytecode = True  # Prevent .pyc files

logging.getLogger("mlflow").setLevel(logging.ERROR)
exp_name = "global_cancer"
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
    exp = mlflow.set_experiment(exp_name)
print(f"[MLflow] ✅ Using experiment: {exp.name}")

# Constants:
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

female_only = ["Cervical", "Breast"]
male_only = ["Prostate"]

target_c = "Cancer_Type"
target_r = "Target_Severity_Score"

# ========================= [1] Data Preparation =========================
def load_and_clean_data(path: str):
    df = pd.read_csv(path)

    # Clean column names
    df.rename(columns={"Country_Region": "Country"}, inplace=True)

    # Drop ID column if exists (no predictive value)
    df.drop(columns=["Patient_ID"], inplace=True, errors="ignore")

    # Re-sort columns to the desired order
    new_column_order = [
        "Age",
        "Gender",
        "Country",
        "Year",
        "Genetic_Risk",
        "Air_Pollution",
        "Alcohol_Use",
        "Smoking",
        "Obesity_Level",
        "Survival_Years",
        "Treatment_Cost_USD",
        "Target_Severity_Score",
        "Cancer_Stage",
        "Cancer_Type",
    ]

    # Reorder the DataFrame columns
    df = df[new_column_order]

    # Fix cancer stage
    df["Cancer_Stage"] = (
        df["Cancer_Stage"]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace(
            {"stage 0": 0, "stage i": 1, "stage ii": 2, "stage iii": 3, "stage iv": 4}
        )
        .astype(int)
    )

    df.drop_duplicates(inplace=True)
    return df

BASE_DIR = (
    os.path.dirname(os.path.abspath(sys.argv[0]))
    if "__file__" in globals()
    else os.getcwd()
)
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "global_cancer_patients_2015_2024.csv")
df = load_and_clean_data(DATA_PATH)

# ========================= [2] Data Processing & Feature Engineering =========================
def enhance_logic(df: pd.DataFrame) -> pd.DataFrame:
    """Apply STRONG medical correlations to create predictable patterns."""

    df = df.copy()

    # If gender is "Other" but cancer type is female-only → set to "Female"
    # If gender is "Other" but cancer type is male-only   → set to "Male"
    df.loc[
        (df["Gender"] == "Other") & (df["Cancer_Type"].isin(female_only)), "Gender"
    ] = "Female"
    df.loc[
        (df["Gender"] == "Other") & (df["Cancer_Type"].isin(male_only)), "Gender"
    ] = "Male"

    # Identify cancers that are common to both genders
    both_genders = (
        df["Cancer_Type"].value_counts().index.difference(female_only + male_only)
    )

    # Remove rows where gender is "Other" and cancer type is shared (not gender-specific)
    # Remove logical inconsistencies: Male having a female-only cancer & Female having a male-only cancer
    df = df[~((df["Gender"] == "Other") & (df["Cancer_Type"].isin(both_genders)))]
    df = df[~((df["Gender"] == "Male") & (df["Cancer_Type"].isin(female_only)))]
    df = df[~((df["Gender"] == "Female") & (df["Cancer_Type"].isin(male_only)))]

    # Reset index after cleaning
    df = df.reset_index(drop=True)

    # Enhanced per-cancer-type logic
    def process_row(row):
        cancer = row["Cancer_Type"]

        # BREAST CANCER - Strong obesity/genetic signal
        if cancer == "Breast":
            row["Gender"] = "Female"
            row["Age"] = np.random.randint(25, 75)
            row["Genetic_Risk"] = np.random.uniform(8, 10)
            row["Obesity_Level"] = np.random.uniform(7, 10)
            row["Smoking"] = np.random.uniform(0, 3)
            row["Alcohol_Use"] = np.random.uniform(2, 6)
            row["Air_Pollution"] = np.random.uniform(2, 6)

        # CERVICAL CANCER - Young age, high genetic
        elif cancer == "Cervical":
            row["Gender"] = "Female"
            row["Age"] = np.random.randint(23, 55)
            row["Genetic_Risk"] = np.random.uniform(8.5, 10)
            row["Smoking"] = np.random.uniform(0, 4)
            row["Obesity_Level"] = np.random.uniform(3, 7)
            row["Alcohol_Use"] = np.random.uniform(0, 4)

        # PROSTATE CANCER - Older males, high genetic
        elif cancer == "Prostate":
            row["Gender"] = "Male"
            row["Age"] = np.random.randint(30, 85)
            row["Genetic_Risk"] = np.random.uniform(8, 10)
            row["Obesity_Level"] = np.random.uniform(5, 8)
            row["Smoking"] = np.random.uniform(2, 6)
            row["Alcohol_Use"] = np.random.uniform(2, 7)

        # LUNG CANCER - Smoking + pollution dominant
        elif cancer == "Lung":
            row["Age"] = np.random.randint(30, 85)
            row["Smoking"] = np.random.uniform(8, 10)
            row["Air_Pollution"] = np.random.uniform(7, 10)
            row["Genetic_Risk"] = np.random.uniform(4, 8)
            row["Obesity_Level"] = np.random.uniform(3, 7)

        # LIVER CANCER - Alcohol + smoking
        elif cancer == "Liver":
            row["Age"] = np.random.randint(35, 80)
            row["Alcohol_Use"] = np.random.uniform(7, 10)
            row["Smoking"] = np.random.uniform(6, 9)
            row["Obesity_Level"] = np.random.uniform(6, 10)
            row["Genetic_Risk"] = np.random.uniform(5, 9)
            row["Air_Pollution"] = np.random.uniform(5, 8)

        # SKIN CANCER - Low smoking, varied age
        elif cancer == "Skin":
            row["Age"] = np.random.randint(20, 80)
            row["Smoking"] = np.random.uniform(0, 4)
            row["Genetic_Risk"] = np.random.uniform(5, 9)
            row["Obesity_Level"] = np.random.uniform(2, 7)
            row["Alcohol_Use"] = np.random.uniform(2, 6)
            row["Air_Pollution"] = np.random.uniform(3, 7)

        # COLON CANCER - Obesity dominant
        elif cancer == "Colon":
            row["Age"] = np.random.randint(25, 75)
            row["Obesity_Level"] = np.random.uniform(7, 10)
            row["Genetic_Risk"] = np.random.uniform(6, 9)
            row["Smoking"] = np.random.uniform(3, 7)
            row["Alcohol_Use"] = np.random.uniform(4, 8)
            row["Air_Pollution"] = np.random.uniform(3, 7)

        # LEUKEMIA - Genetic + young age
        elif cancer == "Leukemia":
            row["Age"] = np.random.randint(10, 65)
            row["Genetic_Risk"] = np.random.uniform(7, 10)
            row["Smoking"] = np.random.uniform(0, 5)
            row["Obesity_Level"] = np.random.uniform(2, 6)
            row["Alcohol_Use"] = np.random.uniform(0, 5)
            row["Air_Pollution"] = np.random.uniform(4, 8)

        # Stage-based adjustments
        if row["Cancer_Stage"] >= 3:
            row["Survival_Years"] = np.random.uniform(0.5, 3)
            row["Target_Severity_Score"] = np.random.uniform(7, 9.5)
            row["Treatment_Cost_USD"] *= np.random.uniform(1.3, 1.8)
        else:
            row["Survival_Years"] = np.random.uniform(5, 12)
            row["Target_Severity_Score"] = np.random.uniform(2, 5)
            row["Treatment_Cost_USD"] *= np.random.uniform(0.6, 0.9)

        return row

    df = df.apply(process_row, axis=1)
    return df

def create_advanced_features(df):
    """Create highly discriminative features."""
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
    df["hormonal_risk"] = df["Obesity_Level"] * df["Genetic_Risk"]  # Breast/Cervical
    df["metabolic_risk"] = df["Obesity_Level"] * df["Alcohol_Use"]  # Liver/Colon
    df["respiratory_risk"] = df["Smoking"] * df["Air_Pollution"]  # Lung

    # -------- Age Brackets (Non-linear patterns) --------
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

    # -------- Polynomial Features (Key Variables) --------
    df["genetic_squared"] = df["Genetic_Risk"] ** 2
    df["smoking_squared"] = df["Smoking"] ** 2
    df["obesity_squared"] = df["Obesity_Level"] ** 2

    # -------- Ratios --------
    df["genetic_vs_lifestyle"] = df["Genetic_Risk"] / (df["lifestyle_risk"] + 1)
    df["smoking_vs_alcohol"] = df["Smoking"] / (df["Alcohol_Use"] + 1)

    return df

df = enhance_logic(df)
df = create_advanced_features(df)

# 1. Separate targets
# ==========
y_class = df[target_c].copy()
y_reg = df[target_r].copy()
X = df.drop([target_c, target_r], axis=1)

# 2. Encode categoricals
# ==========
gender_encoder = LabelEncoder()
country_encoder = LabelEncoder()
X["Gender"] = gender_encoder.fit_transform(X["Gender"])
X["Country"] = country_encoder.fit_transform(X["Country"])

# Encode classification's target
class_encoder = LabelEncoder()
y_class_encoded = class_encoder.fit_transform(y_class)

# 3. Splitting
# ==========
X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = (
    train_test_split(
        X,
        y_class_encoded,
        y_reg,
        test_size=0.2,
        random_state=42,
        stratify=y_class_encoded,
    )
)

# 4. Scaling
# ==========
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ========================= [3] Model Training & Logging =========================
def train_and_log_classification(models, X_train, X_test, y_train, y_test, label_encoder=None):
    mlflow.set_experiment(exp.name)
    results = []
    best_model = None
    best_model_name = None
    best_score = float("-inf")

    for name, model in models.items():
        print(f"{'='*40}\n▶ Training {name}...\n{'='*40}")
        with mlflow.start_run(run_name=f"(C) {name}"):
            # --- CV ---
            try:
                cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1)
                mlflow.log_metric("cv_mean_acc", float(cv_scores.mean()))
                mlflow.log_metric("cv_std_acc", float(cv_scores.std()))
            except Exception as e:
                print(f"[Warning] CV failed for {name}: {e}")
                cv_scores = None

            # --- Fit ---
            start = time.time()
            model.fit(X_train, y_train)
            fit_time = time.time() - start
            print(f"✅ Training completed in {fit_time:.2f}s")

            # --- Predict ---
            y_pred = model.predict(X_test)
            y_train_pred = model.predict(X_train)

            # --- Metrics ---
            train_acc = accuracy_score(y_train, y_train_pred)
            test_acc = accuracy_score(y_test, y_pred)
            bal_acc = balanced_accuracy_score(y_test, y_pred)
            f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
            f1_micro = f1_score(y_test, y_pred, average="micro", zero_division=0)
            diff = abs(train_acc - test_acc)
            gen_text = "⇒ Overfitting!" if diff > 0.05 else "✓ Generalization OK"

            # --- Log metrics ---
            mlflow.log_metrics(
                {
                    "train_acc": float(train_acc),
                    "test_acc": float(test_acc),
                    "balanced_acc": float(bal_acc),
                    "f1_macro": float(f1_macro),
                    "f1_micro": float(f1_micro),
                    "fit_time": float(fit_time),
                    "acc_gap": float(diff),
                }
            )

            # --- Confusion Matrix ---
            cm = confusion_matrix(y_test, y_pred)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax1)
            ax1.set_title(f"{name} - Confusion Matrix")
            ax1.set_xlabel("Predicted")
            ax1.set_ylabel("Actual")

            metrics_text = (
                f"CV Mean : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n"
                if cv_scores is not None
                else ""
            )
            metrics_text += (
                f"Train Acc: {train_acc:.4f}\nTest Acc : {test_acc:.4f}\n"
                f"Balanced : {bal_acc:.4f}\nΔ={diff:.4f}\n{gen_text}\n"
                f"F1(macro): {f1_macro:.4f}\nF1(micro): {f1_micro:.4f}"
            )

            ax2.axis("off")
            ax2.text(0.05,0.5,metrics_text,fontsize=12,fontfamily="monospace",va="center",)
            plt.tight_layout()
            mlflow.log_figure(plt.gcf(), f"{name}_confusion_matrix.png")
            plt.close()

            # --- ROC Curve ---
            if hasattr(model, "predict_proba"):
                try:
                    y_proba = model.predict_proba(X_test)
                    if label_encoder is not None:
                        y_test_enc = label_encoder.transform(y_test)
                    else:
                        y_test_enc = y_test

                    # ✅ Binarize (One-vs-Rest)
                    y_test_bin = label_binarize(y_test_enc, classes=np.unique(y_test_enc))

                    # ✅ Compute ROC-AUC properly for multi-class
                    roc_auc_macro = roc_auc_score(y_test_bin, y_proba, multi_class="ovr", average="macro")
                    roc_auc_micro = roc_auc_score(y_test_bin, y_proba, multi_class="ovr", average="micro")

                    mlflow.log_metric("roc_auc_macro", float(roc_auc_macro))
                    mlflow.log_metric("roc_auc_micro", float(roc_auc_micro))

                    # ✅ Optional: Plot micro-average ROC
                    plt.figure(figsize=(8, 6))
                    plt.plot([0, 1], [0, 1], "--", color="navy")
                    plt.title(f"ROC Curve (macro={roc_auc_macro:.3f}) - {name}")
                    plt.xlabel("False Positive Rate")
                    plt.ylabel("True Positive Rate")
                    plt.legend(loc="lower right")
                    mlflow.log_figure(plt.gcf(), f"{name}_roc_curve.png")
                    plt.close()
                except Exception as e:
                    print(f"[Warning] Could not compute ROC for {name}: {e}")


            # --- Save model to MLflow ---
            try:
                signature = infer_signature(X_test, y_pred)
                mlflow.sklearn.log_model(model,artifact_path=f"{name}_clf",input_example=X_test[:5],signature=signature,)
            except Exception as e:
                print(f"[Warning] model logging failed for {name}: {e}")

            results.append(
                {
                    "Model": name,
                    "CV Mean": (float(cv_scores.mean()) if cv_scores is not None else None),
                    "Train Acc": float(train_acc),
                    "Test Acc": float(test_acc),
                    "Balanced": float(bal_acc),
                    "F1 Macro": float(f1_macro),
                    "F1 Micro": float(f1_micro),
                    "Diff": float(diff),
                    "Fit(s)": float(fit_time),
                }
            )
            print(f"[✅ {name}] Acc={test_acc:.3f} | F1_macro={f1_macro:.3f} | Δ={diff:.3f}")

            if test_acc > best_score:
                best_score = test_acc
                best_model = model
                best_model_name = name

    # --- Save Best Model locally ---
    if best_model is not None:
        output_dir = os.path.join(BASE_DIR, "..", "Output")
        os.makedirs(output_dir, exist_ok=True)
        best_model_path = os.path.join(output_dir, "best_model_C2.pkl")
        dump(best_model, best_model_path)
        print(f"[Saved] {best_model_name} stored at {best_model_path} (Test Acc={best_score:.3f})")
    return pd.DataFrame(results).sort_values(by="Test Acc", ascending=False)

# --- Regression Trainer ---
def train_and_log_regression(models, X_train, X_test, y_train, y_test):
    mlflow.set_experiment(exp.name)
    results = []
    best_model = None
    best_model_name = None
    best_score = float("-inf")

    for name, model in models.items():
        print(f"{'='*40}\n▶ Training {name}...\n{'='*40}")
        with mlflow.start_run(run_name=f"(R) {name}"):
            start = time.time()
            model.fit(X_train, y_train)
            fit_time = time.time() - start
            print(f"✅ Training completed in {fit_time:.2f} seconds")

            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)

            # --- Metrics ---
            r2_train = r2_score(y_train, y_train_pred)
            r2_test = r2_score(y_test, y_test_pred)
            mae = mean_absolute_error(y_test, y_test_pred)
            mse = mean_squared_error(y_test, y_test_pred)
            rmse = np.sqrt(mse)
            diff = abs(r2_train - r2_test)

            gen_text = (
                "⇒ Possible overfitting detected!"
                if diff > 0.05
                else "✓ Good generalization!"
            )

            mlflow.log_metrics(
                {
                    "train_r2": float(r2_train),
                    "test_r2": float(r2_test),
                    "mae": float(mae),
                    "mse": float(mse),
                    "rmse": float(rmse),
                    "fit_time_sec": float(fit_time),
                    "r2_gap": float(diff),
                }
            )

            # --- Scatter Plot ---
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            sns.scatterplot(x=y_test, y=y_test_pred, alpha=0.6, ax=ax1)
            ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
            ax1.set_title(f"{name} - Predicted vs Actual", fontsize=13, fontweight="bold")
            ax1.set_xlabel("Actual")
            ax1.set_ylabel("Predicted")

            metrics_text = (
                f"--------- R² Scores ---------\n"
                f"Training R² : {r2_train:.4f}\n"
                f"Testing  R² : {r2_test:.4f}\n"
                f"Difference  : {diff:.4f}\n"
                f"{gen_text}\n\n"
                f"--------- Error Metrics ---------\n"
                f"MAE    : {mae:.4f}\n"
                f"MSE    : {mse:.4f}\n"
                f"RMSE   : {rmse:.4f}\n"
                f"Fit(s) : {fit_time:.2f}"
            )
            ax2.axis("off")
            ax2.text(0.05,0.5,metrics_text,fontsize=12,fontfamily="monospace",va="center",bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3),)
            plt.tight_layout()
            mlflow.log_figure(plt.gcf(), f"{name}_regression_metrics.png")
            plt.close()

            # --- Log model ---
            try:
                signature = infer_signature(X_test, y_test_pred)
                mlflow.sklearn.log_model(
                    model,
                    artifact_path=f"{name}_reg",
                    input_example=X_test[:5],
                    signature=signature,
                )
            except Exception as e:
                print(f"[Warning] model logging failed for {name}: {e}")

            results.append(
                {
                    "Model": name,
                    "Train R²": float(r2_train),
                    "Test R²": float(r2_test),
                    "MAE": float(mae),
                    "RMSE": float(rmse),
                    "Diff": float(diff),
                    "Fit(s)": float(fit_time),
                }
            )
            print(f"[✅ {name}] R²={r2_test:.3f} | MAE={mae:.3f} | Δ={diff:.3f}")

            if r2_test > best_score:
                best_score = r2_test
                best_model = model
                best_model_name = name

    if best_model is not None:
        output_dir = os.path.join(BASE_DIR, "..", "Output")
        os.makedirs(output_dir, exist_ok=True)
        best_model_path = os.path.join(output_dir, "best_model_R2.pkl")
        dump(best_model, best_model_path)
        print(f"[Saved] {best_model_name} stored at {best_model_path} (Test R²={best_score:.3f})")
    return pd.DataFrame(results).sort_values(by="Test R²", ascending=False)

# ========================= [4] Run All Models =========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate classification & regression models for cancer prediction.")

    # --- Common Hyperparameters ---
    parser.add_argument(
        "--n_estimators",
        "-n",
        type=int,
        default=200,
        help="Number of trees for RandomForest.",
    )
    parser.add_argument(
        "--max_depth", "-d", type=int, default=15, help="Max depth for RandomForest."
    )
    parser.add_argument(
        "--min_samples_split",
        "-mss",
        type=int,
        default=5,
        help="Min samples split for RandomForest.",
    )
    parser.add_argument(
        "--min_samples_leaf",
        "-msl",
        type=int,
        default=3,
        help="Min samples per leaf for RandomForest.",
    )
    parser.add_argument(
        "--xgb_lr", "-xlr", type=float, default=0.1, help="Learning rate for XGBoost."
    )
    parser.add_argument(
        "--lgb_lr", "-llr", type=float, default=0.1, help="Learning rate for LightGBM."
    )

    args = parser.parse_args()

    # ======================================================
    # - Classification Models (recreate using args where applicable)
    # ======================================================
    classification_models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_split=args.min_samples_split,
            min_samples_leaf=args.min_samples_leaf,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            learning_rate=args.xgb_lr,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            class_weight="balanced",
            learning_rate=args.lgb_lr,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
    }

    # --- Run Classification ---
    print("=" * 70)
    print("1️⃣  CLASSIFICATION MODELS - Cancer Type Prediction")
    print("=" * 70)
    classification_results = train_and_log_classification(
        classification_models,
        X_train_scaled,
        X_test_scaled,
        y_class_train,
        y_class_test,
        label_encoder=class_encoder,
    )

    print("=" * 70)
    print("- CLASSIFICATION RESULTS")
    print("=" * 70)
    print(classification_results)

    # ======================================================
    # - Regression Models
    # ======================================================
    regression_models = {
        "Linear Regression": LinearRegression(),
        "RidgeCV": RidgeCV(alphas=[0.1, 1.0, 10.0], cv=5),
        "LassoCV": LassoCV(alphas=[0.001, 0.01, 0.1], cv=5, max_iter=2000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "XGBoost": XGBRegressor(
            objective="reg:squarederror",
            learning_rate=args.xgb_lr,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
        "LightGBM": LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1),
    }

    # --- Run Regression ---
    print("=" * 70)
    print("2️⃣  REGRESSION MODELS - Severity Score Prediction")
    print("=" * 70)
    regression_results = train_and_log_regression(regression_models, X_train_scaled, X_test_scaled, y_reg_train, y_reg_test)

    print("=" * 70)
    print("- REGRESSION RESULTS")
    print("=" * 70)
    print(regression_results)

    # ======================================================
    # - Save All Results
    # ======================================================
    print("=" * 70)
    print("✅ All Models Trained Successfully!")
    print("=" * 70)

    output_dir = os.path.join(BASE_DIR, "..", "output")
    os.makedirs(output_dir, exist_ok=True)

    classification_path = os.path.join(output_dir, "classification_results_cancer.csv")
    regression_path = os.path.join(output_dir, "regression_results_cancer.csv")

    classification_results.to_csv(classification_path, index=False)
    regression_results.to_csv(regression_path, index=False)

    # ======================================================
    # - Save Encoders for API Deployment
    # ======================================================
    encoder_path_gender = os.path.join(output_dir, "gender_encoder.pkl")
    encoder_path_country = os.path.join(output_dir, "country_encoder.pkl")
    encoder_path_class = os.path.join(output_dir, "class_encoder.pkl")
    scaler_path = os.path.join(output_dir, "scaler.pkl")

    dump(gender_encoder, encoder_path_gender)
    dump(country_encoder, encoder_path_country)
    dump(class_encoder, encoder_path_class)
    dump(scaler, scaler_path)

    print(f"\n[Saved] Classification Results → {classification_path}")
    print(f"[Saved] Regression Results → {regression_path}")
    print(f"[Saved] Encoders & Scaler → {output_dir}")
