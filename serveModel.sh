#!/bin/bash
# Serve an MLflow model via REST API on port 1234
# Usage: ./serveModel.sh <model_path>
# Example: ./serveModel.sh clf-model
# Example: ./serveModel.sh models:/clf-model@Staging

MODEL_PATH=${1:-clf-model}

echo "Starting model server for: $MODEL_PATH"
echo "Serving on http://0.0.0.0:1234"

mlflow models serve \
    --model-uri "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 1234 \
    --env-manager local
