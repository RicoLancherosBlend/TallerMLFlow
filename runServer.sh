#!/bin/bash
# Start MLflow tracking server with SQLite backend and local artifact storage
# Server binds to all interfaces (0.0.0.0) on port 5000

mlflow server \
    --backend-store-uri sqlite:///mlflow.db \
    --default-artifact-root ./mlflow-artifact-root \
    --host 0.0.0.0 \
    --port 5000 \
    --allowed-hosts "*"
