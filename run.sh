#!/usr/bin/env bash
set -euo pipefail

PROJECT_NAME="deploy"
PYTHON_VERSION="3.9.23"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo " Cancer Prediction API — Run Helper (run.sh)"
echo " Follow README order: env -> deps -> mlflow -> train -> api"
echo "═══════════════════════════════════════════════════════════"
echo

# Try to make `conda` available in this shell by sourcing common conda init scripts
try_source_conda() {
    # common locations (adjust if your Anaconda is in a different path)
    local possible=(
        "$HOME/anaconda3/etc/profile.d/conda.sh"
        "$HOME/miniconda3/etc/profile.d/conda.sh"
        "/c/Users/abdal/anaconda3/etc/profile.d/conda.sh"
        "$(conda info --base 2>/dev/null || true)/etc/profile.d/conda.sh"
    )
    for p in "${possible[@]}"; do
        if [[ -f "$p" ]]; then
            # shellcheck disable=SC1090
            source "$p"
            return 0
        fi
    done
    return 1
}

# Check conda
if ! command -v conda >/dev/null 2>&1; then
    echo "⚠️  'conda' not found in PATH. Trying to source common conda init locations..."
    if try_source_conda; then
        echo "✅ Sourced conda initialization."
    else
        echo "❌ Could not find conda init script."
        echo "   Run this script from Anaconda Prompt / or ensure conda is available in your shell."
        exit 1
    fi
fi

# Ensure conda is available now
if ! command -v conda >/dev/null 2>&1; then
    echo "❌ 'conda' is still not available. Aborting."
    exit 1
fi

# Step 1: Create environment if missing
if conda env list | awk '{print $1}' | grep -qx "$PROJECT_NAME"; then
    echo "✅ Conda environment '$PROJECT_NAME' already exists."
else
    read -r -p "⚙️  Create environment '$PROJECT_NAME' with Python $PYTHON_VERSION? (y/n): " resp
    if [[ "${resp,,}" == "y" ]]; then
        echo "Creating conda env..."
        conda create -y -n "$PROJECT_NAME" python="$PYTHON_VERSION"
        echo "✅ Environment created."
    else
        echo "⏭️  Skipped environment creation."
        echo "   Note: You must activate an env with required packages later."
    fi
fi

# Step 2: Activate environment
echo
echo "➡️  Activating environment '$PROJECT_NAME'..."
# ensure conda activate works in this shell
if ! conda activate "$PROJECT_NAME" 2>/dev/null; then
    # try to source conda.sh then activate
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$PROJECT_NAME"
fi
echo "✅ Activated: $(conda info --envs | grep '^\*' || echo "$PROJECT_NAME")"

# Step 3: Install requirements (optional, with error handling)
echo
read -r -p "📦 Install dependencies from requirements.txt? (y/n): " install_reqs
if [[ "${install_reqs,,}" == "y" ]]; then
    if [[ -f "${ROOT_DIR}/requirements.txt" ]]; then
        echo "Installing requirements..."
        echo "If any package fails, the script will continue..."
        # Try installing all at once first
        if pip install -r "${ROOT_DIR}/requirements.txt"; then
            echo "✅ All dependencies installed successfully."
        else
            echo "⚠️  Bulk install failed. Trying individual package installation..."
            # Install packages one by one, continue on error
            while IFS= read -r line; do
                # Skip empty lines and comments
                [[ -z "$line" || "$line" =~ ^[[:space:]]*# ]] && continue

                echo "  📦 Installing: $line"
                if pip install "$line"; then
                    echo "  ✅ Installed: $line"
                else
                    echo "  ⚠️  Failed to install: $line (continuing anyway...)"
                fi
            done < "${ROOT_DIR}/requirements.txt"
            echo "✅ Finished installing dependencies (some may have failed)."
        fi
    else
        echo "❌ requirements.txt not found in project root (${ROOT_DIR}). Skipping."
    fi
else
    echo "⏭️  Skipped installing requirements."
fi

# Step 4: Start MLflow UI in background
echo
read -r -p "📈 Start MLflow UI on http://127.0.0.1:5001 now? (y/n): " start_mlflow
MLFLOW_PID=""
if [[ "${start_mlflow,,}" == "y" ]]; then
    if command -v mlflow >/dev/null 2>&1; then
        echo "Starting MLflow UI..."
        # redirect logs to a file for later inspection
        mlflow ui --host 127.0.0.1 --port 5001 > "${ROOT_DIR}/mlflow.log" 2>&1 &
        MLFLOW_PID=$!
        echo "✅ MLflow UI started (pid: $MLFLOW_PID)"
        echo "   📊 Access at: http://127.0.0.1:5001"
        echo "   📄 Logs: ${ROOT_DIR}/mlflow.log"
    else
        echo "❌ 'mlflow' not found in this environment."
        echo "   Install it: pip install mlflow"
    fi
else
    echo "⏭️  Skipped starting MLflow UI."
    echo "    You can start it later: mlflow ui --host 127.0.0.1 --port 5001"
fi

# Step 5: Optionally run training / test script
echo
read -r -p "🏋️  Run training script src/test_2.py now? (y/n): " run_train
if [[ "${run_train,,}" == "y" ]]; then
    if [[ -f "${ROOT_DIR}/src/test_2.py" ]]; then
        echo "Running training script (this may take several minutes)..."
        python "${ROOT_DIR}/src/test_2.py"
        echo "✅ Training script finished."
    else
        echo "❌ src/test_2.py not found. Skipping."
    fi
else
    echo "⏭️  Skipped running training script."
    echo "   You can run it later: python src/test_2.py"
fi

# Step 6: Start FastAPI (foreground)
echo
read -r -p "🚀 Start FastAPI server (uvicorn src.api_2:app --reload)? (y/n): " start_api
if [[ "${start_api,,}" == "y" ]]; then
    if command -v uvicorn >/dev/null 2>&1; then
        echo "Starting FastAPI Cancer Prediction API..."
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "🌐 API will be available at:"
        echo "   📍 http://127.0.0.1:7002"
        echo "   - API Docs : http://127.0.0.1:7002/docs"
        echo "   - ReDoc    : http://127.0.0.1:7002/redoc"
        echo ""
        echo "💡 Open frontend/index.html to use the web interface"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "Press Ctrl+C to stop the server..."
        echo ""
        # trap to cleanup MLflow when user exits uvicorn
        trap 'echo; echo "🛑 Shutting down..."; [[ -n "${MLFLOW_PID}" ]] && kill "${MLFLOW_PID}" 2>/dev/null || true; conda deactivate || true; exit' INT TERM EXIT
        uvicorn src.api_2:app --reload --host 127.0.0.1 --port 7002
    else
        echo "❌ 'uvicorn' not installed in this environment."
        echo "   Install it: pip install uvicorn fastapi"
    fi
else
    echo "⏭️  Skipped starting FastAPI."
    echo "   You can run it later: uvicorn src.api_2:app --reload"
fi

# Cleanup (if we somehow reach end)
if [[ -n "${MLFLOW_PID}" ]]; then
    echo ""
    echo "🛑 Stopping MLflow (pid: ${MLFLOW_PID})..."
    kill "${MLFLOW_PID}" 2>/dev/null || true
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✅ Done. Thank you!"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━"
