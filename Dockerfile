# 1. Base Image
FROM python:3.9-slim

# Prevent Python from writing .pyc files & enable unbuffered logs
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# 2. Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 3. Copy project files
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY output/ ./output/
COPY helperFunction.py ./
COPY frontend/ ./frontend/

# 4. Expose ports & run services
EXPOSE 7002 5001

CMD ["bash", "-c", "mlflow ui --backend-store-uri ./mlruns --host 0.0.0.0 --port 5001 & uvicorn src.api_2:app --host 0.0.0.0 --port 7002"]
