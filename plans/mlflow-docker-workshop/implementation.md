# MLflow + Docker Workshop - Implementation Guide

## Goal
Create a fully reproducible, Dockerized tutorial for training a sklearn classifier and serving it via MLflow, demonstrating the complete ML lifecycle from data to deployment.

## Prerequisites
Make sure you are currently on the `feature/mlflow-docker-workshop` branch before beginning implementation.
If not, create and switch to the correct branch:
```bash
git checkout -b feature/mlflow-docker-workshop
```

---

## Step 1: Project Foundation - Dependencies and Dockerfile

### Step 1.1: Create requirements.txt
- [x] Create the file `requirements.txt` in the project root
- [x] Copy and paste the code below into `requirements.txt`:

```txt
mlflow>=2.16.0
numpy>=2.0.0
pandas>=2.0.0
scikit-learn>=1.5.0
scipy>=1.14.0
cloudpickle>=3.0.0
```

### Step 1.2: Create Dockerfile
- [x] Create the file `Dockerfile` in the project root
- [x] Copy and paste the code below into `Dockerfile`:

```dockerfile
# Base image with Python 3.11
FROM python:3.11

# Set working directory inside container
WORKDIR /usr/src/app

# Copy requirements file first for better layer caching
COPY requirements.txt ./

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files to the container
COPY . .

# Expose ports for MLflow server and model serving
EXPOSE 5000 1234
```

### Step 1 Verification Checklist
- [ ] Build Docker image: `docker build -t mlflow-workshop .`
- [ ] Verify build completes without errors
- [ ] Verify image exists: `docker images | grep mlflow-workshop`

### Step 1 STOP & COMMIT
**STOP & COMMIT:** Stop here and wait for the user to test, stage, and commit:
```bash
git add requirements.txt Dockerfile
git commit -m "Add project foundation: requirements.txt and Dockerfile"
```

---

## Step 2: MLflow Server Infrastructure

### Step 2.1: Create runServer.sh
- [x] Create the file `runServer.sh` in the project root
- [x] Copy and paste the code below into `runServer.sh`:

```bash
#!/bin/bash
# Start MLflow tracking server with SQLite backend and local artifact storage
# Server binds to all interfaces (0.0.0.0) on port 5000

mlflow server \
    --backend-store-uri sqlite:///mlflow.db \
    --default-artifact-root ./mlflow-artifact-root \
    --host 0.0.0.0 \
    --port 5000
```

- [x] Make the script executable: `chmod +x runServer.sh`

### Step 2.2: Create compose-server.yml
- [x] Create the file `compose-server.yml` in the project root
- [x] Copy and paste the code below into `compose-server.yml`:

```yaml
services:
  server:
    build: .
    ports:
      - "8000:5000"
    volumes:
      - .:/usr/src/app
    command: bash runServer.sh
```

### Step 2 Verification Checklist
- [ ] Run: `docker compose -f compose-server.yml up --build`
- [ ] Access MLflow UI at http://localhost:8000
- [ ] Verify the experiments page loads correctly
- [ ] Stop the server with Ctrl+C

### Step 2 STOP & COMMIT
**STOP & COMMIT:** Stop here and wait for the user to test, stage, and commit:
```bash
git add runServer.sh compose-server.yml
git commit -m "Add MLflow server infrastructure with compose-server.yml"
```

---

## Step 3: Basic Training Script (No Registry)

### Step 3.1: Create clf-train.py
- [x] Create the file `clf-train.py` in the project root
- [x] Copy and paste the code below into `clf-train.py`:

```python
#!/usr/bin/env python3
"""
Training script for breast cancer classification model.
Trains a RandomForest classifier and saves it locally using MLflow.
Does not use MLflow registry - suitable for local development.
"""

import argparse
import mlflow
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a breast cancer classification model"
    )
    parser.add_argument(
        "--outputTestData",
        action="store_true",
        help="Export test data to test.csv for prediction testing"
    )
    return parser.parse_args()


class ProbabilityWrapper(mlflow.pyfunc.PythonModel):
    """
    Wrapper class to return probabilities instead of class predictions.
    Returns probability of malignant class (class 1), rounded to 4 decimals.
    """

    def __init__(self, pipeline):
        """Initialize with trained sklearn pipeline."""
        self.pipeline = pipeline

    def predict(self, context, model_input):
        """
        Return probabilities for the positive class.

        Args:
            context: MLflow context (unused but required by interface)
            model_input: Input features as DataFrame or array

        Returns:
            Array of probabilities rounded to 4 decimal places
        """
        probabilities = self.pipeline.predict_proba(model_input)[:, 1]
        return np.round(probabilities, 4)


def compute_metrics(y_true, y_pred):
    """
    Compute classification metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels

    Returns:
        Dictionary with accuracy, precision, recall, and f1 scores
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0)
    }


def main():
    """Main training function."""
    args = parse_args()

    # Load breast cancer dataset
    print("Loading breast cancer dataset...")
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target

    # Split data with stratification to maintain class balance
    print("Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Create sklearn pipeline with preprocessing and classifier
    print("Creating training pipeline...")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Train the model
    print("Training model...")
    pipeline.fit(X_train, y_train)

    # Compute predictions and metrics
    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    train_metrics = compute_metrics(y_train, y_train_pred)
    test_metrics = compute_metrics(y_test, y_test_pred)

    # Print metrics to console
    print("\n--- Training Metrics ---")
    for metric, value in train_metrics.items():
        print(f"  {metric}: {value:.4f}")

    print("\n--- Test Metrics ---")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")

    # Wrap model to return probabilities
    wrapped_model = ProbabilityWrapper(pipeline)

    # Define model signature for MLflow
    signature = mlflow.models.infer_signature(
        X_test,
        wrapped_model.predict(None, X_test)
    )

    # Save model locally using MLflow
    print("\nSaving model to ./clf-model ...")
    mlflow.pyfunc.save_model(
        path="clf-model",
        python_model=wrapped_model,
        signature=signature
    )
    print("Model saved successfully!")

    # Export test data if requested
    if args.outputTestData:
        print("\nExporting test data to test.csv...")
        X_test.to_csv("test.csv", index=False)
        print(f"Exported {len(X_test)} samples to test.csv")


if __name__ == "__main__":
    main()
```

### Step 3 Verification Checklist
- [ ] Run in container: `docker run --rm -v $(pwd):/usr/src/app mlflow-workshop python clf-train.py --outputTestData`
- [ ] Verify `clf-model/` directory is created with `MLmodel` file inside
- [ ] Verify `test.csv` is generated with proper headers
- [ ] Check that metrics are printed to console

### Step 3 STOP & COMMIT
**STOP & COMMIT:** Stop here and wait for the user to test, stage, and commit:
```bash
git add clf-train.py
git commit -m "Add basic training script without registry integration"
```

---

## Step 4: Model Serving Infrastructure

### Step 4.1: Create serveModel.sh
- [x] Create the file `serveModel.sh` in the project root
- [x] Copy and paste the code below into `serveModel.sh`:

```bash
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
```

- [x] Make the script executable: `chmod +x serveModel.sh`

### Step 4.2: Create predict.sh
- [x] Create the file `predict.sh` in the project root
- [x] Copy and paste the code below into `predict.sh`:

```bash
#!/bin/bash
# Make predictions via the model serving REST API
# Usage: ./predict.sh <csv_file>
# Example: ./predict.sh test.csv

CSV_FILE=${1:-test.csv}

if [ ! -f "$CSV_FILE" ]; then
    echo "Error: File '$CSV_FILE' not found"
    exit 1
fi

echo "Sending predictions request for: $CSV_FILE"
echo "---"

curl -s -X POST http://localhost:1234/invocations \
    -H "Content-Type: text/csv" \
    --data-binary @"$CSV_FILE"

echo ""
```

- [x] Make the script executable: `chmod +x predict.sh`

### Step 4 Verification Checklist
- [ ] Verify scripts have execution permissions: `ls -la *.sh`
- [ ] Scripts are ready for use in docker-compose

### Step 4 STOP & COMMIT
**STOP & COMMIT:** Stop here and wait for the user to test, stage, and commit:
```bash
git add serveModel.sh predict.sh
git commit -m "Add model serving and prediction scripts"
```

---

## Step 5: Simple Docker Compose (No Registry)

### Step 5.1: Create docker-compose-no-registry.yml
- [x] Create the file `docker-compose-no-registry.yml` in the project root
- [x] Copy and paste the code below into `docker-compose-no-registry.yml`:

```yaml
services:
  trainmodel:
    build: .
    volumes:
      - .:/usr/src/app
    working_dir: /usr/src/app
    command: python clf-train.py --outputTestData

  servemodel:
    build: .
    ports:
      - "1234:1234"
    volumes:
      - .:/usr/src/app
    working_dir: /usr/src/app
    depends_on:
      trainmodel:
        condition: service_completed_successfully
    command: bash serveModel.sh clf-model
```

### Step 5 Verification Checklist
- [ ] Run: `docker compose -f docker-compose-no-registry.yml up --build`
- [ ] Wait for training to complete and server to start (look for "Listening at: http://0.0.0.0:1234")
- [ ] In a new terminal, run: `./predict.sh test.csv`
- [ ] Verify JSON array of probabilities is returned (e.g., `{"predictions": [0.98, 0.02, ...]}`)
- [ ] Stop with Ctrl+C

### Step 5 STOP & COMMIT
**STOP & COMMIT:** Stop here and wait for the user to test, stage, and commit:
```bash
git add docker-compose-no-registry.yml
git commit -m "Add simple docker-compose without registry"
```

---

## Step 6: Training Script with Registry

### Step 6.1: Create clf-train-registry.py
- [x] Create the file `clf-train-registry.py` in the project root
- [x] Copy and paste the code below into `clf-train-registry.py`:

```python
#!/usr/bin/env python3
"""
Training script for breast cancer classification model with MLflow registry.
Trains a RandomForest classifier, logs metrics, registers model, and assigns alias.
Designed to work with MLflow tracking server in Docker environment.
"""

import argparse
import time
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a breast cancer classification model with registry"
    )
    parser.add_argument(
        "tracking_uri",
        type=str,
        help="MLflow tracking server URI (e.g., http://server:5000)"
    )
    parser.add_argument(
        "--outputTestData",
        action="store_true",
        help="Export test data to test.csv for prediction testing"
    )
    return parser.parse_args()


class ProbabilityWrapper(mlflow.pyfunc.PythonModel):
    """
    Wrapper class to return probabilities instead of class predictions.
    Returns probability of malignant class (class 1), rounded to 4 decimals.
    """

    def __init__(self, pipeline):
        """Initialize with trained sklearn pipeline."""
        self.pipeline = pipeline

    def predict(self, context, model_input):
        """
        Return probabilities for the positive class.

        Args:
            context: MLflow context (unused but required by interface)
            model_input: Input features as DataFrame or array

        Returns:
            Array of probabilities rounded to 4 decimal places
        """
        probabilities = self.pipeline.predict_proba(model_input)[:, 1]
        return np.round(probabilities, 4)


def compute_metrics(y_true, y_pred):
    """
    Compute classification metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels

    Returns:
        Dictionary with accuracy, precision, recall, and f1 scores
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0)
    }


def wait_for_model_ready(client, model_name, version, max_retries=30, delay=2):
    """
    Wait for model version to reach READY status.

    Args:
        client: MLflow client instance
        model_name: Name of the registered model
        version: Version number to check
        max_retries: Maximum number of retries
        delay: Seconds to wait between retries

    Returns:
        True if model is ready, raises exception otherwise
    """
    print(f"Waiting for model version {version} to be ready...")

    for attempt in range(max_retries):
        model_version = client.get_model_version(model_name, version)
        status = model_version.status

        if status == "READY":
            print(f"Model version {version} is READY!")
            return True

        print(f"  Attempt {attempt + 1}/{max_retries}: Status is {status}")
        time.sleep(delay)

    raise TimeoutError(f"Model version {version} did not reach READY status")


def main():
    """Main training function with registry integration."""
    args = parse_args()

    # Configure MLflow tracking
    print(f"Connecting to MLflow server: {args.tracking_uri}")
    mlflow.set_tracking_uri(args.tracking_uri)

    # Create MLflow client for registry operations
    client = MlflowClient()

    # Set experiment name
    experiment_name = "breast-cancer-classification"
    mlflow.set_experiment(experiment_name)
    print(f"Using experiment: {experiment_name}")

    # Load breast cancer dataset
    print("\nLoading breast cancer dataset...")
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target

    # Split data with stratification to maintain class balance
    print("Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Start MLflow run
    with mlflow.start_run() as run:
        print(f"\nStarted MLflow run: {run.info.run_id}")

        # Log parameters
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("class_weight", "balanced")
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)

        # Create sklearn pipeline with preprocessing and classifier
        print("Creating training pipeline...")
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ))
        ])

        # Train the model
        print("Training model...")
        pipeline.fit(X_train, y_train)

        # Compute predictions and metrics
        y_train_pred = pipeline.predict(X_train)
        y_test_pred = pipeline.predict(X_test)

        train_metrics = compute_metrics(y_train, y_train_pred)
        test_metrics = compute_metrics(y_test, y_test_pred)

        # Log training metrics
        print("\n--- Training Metrics ---")
        for metric, value in train_metrics.items():
            mlflow.log_metric(f"train_{metric}", value)
            print(f"  train_{metric}: {value:.4f}")

        # Log test metrics
        print("\n--- Test Metrics ---")
        for metric, value in test_metrics.items():
            mlflow.log_metric(f"test_{metric}", value)
            print(f"  test_{metric}: {value:.4f}")

        # Wrap model to return probabilities
        wrapped_model = ProbabilityWrapper(pipeline)

        # Define model signature for MLflow
        signature = mlflow.models.infer_signature(
            X_test,
            wrapped_model.predict(None, X_test)
        )

        # Log and register model
        model_name = "clf-model"
        print(f"\nRegistering model as '{model_name}'...")

        model_info = mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=wrapped_model,
            signature=signature,
            registered_model_name=model_name
        )

        print(f"Model logged: {model_info.model_uri}")

    # Get the latest version of the registered model
    versions = client.search_model_versions(f"name='{model_name}'")
    latest_version = max(versions, key=lambda v: int(v.version))
    version_number = latest_version.version

    print(f"\nLatest model version: {version_number}")

    # Wait for model to be ready
    wait_for_model_ready(client, model_name, version_number)

    # Assign "Staging" alias to the model version
    alias_name = "Staging"
    print(f"\nAssigning alias '{alias_name}' to version {version_number}...")
    client.set_registered_model_alias(model_name, alias_name, version_number)

    # Verify alias assignment
    model_by_alias = client.get_model_version_by_alias(model_name, alias_name)
    print(f"Verified: Alias '{alias_name}' points to version {model_by_alias.version}")

    # Export test data if requested
    if args.outputTestData:
        print("\nExporting test data to test.csv...")
        X_test.to_csv("test.csv", index=False)
        print(f"Exported {len(X_test)} samples to test.csv")

    print("\n=== Training Complete ===")
    print(f"Model: {model_name}")
    print(f"Version: {version_number}")
    print(f"Alias: {alias_name}")
    print(f"URI: models:/{model_name}@{alias_name}")


if __name__ == "__main__":
    main()
```

### Step 6 Verification Checklist
- [ ] Script syntax is valid: `python -m py_compile clf-train-registry.py`
- [ ] Script will be tested with the full docker-compose in Step 7

### Step 6 STOP & COMMIT
**STOP & COMMIT:** Stop here and wait for the user to test, stage, and commit:
```bash
git add clf-train-registry.py
git commit -m "Add training script with MLflow registry integration"
```

---

## Step 7: Full Docker Compose Stack

### Step 7.1: Create docker-compose.yml
- [x] Create the file `docker-compose.yml` in the project root
- [x] Copy and paste the code below into `docker-compose.yml`:

```yaml
services:
  server:
    build: .
    ports:
      - "8000:5000"
    volumes:
      - .:/usr/src/app
    working_dir: /usr/src/app
    command: bash runServer.sh
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:5000/health"]
      interval: 10s
      timeout: 5s
      retries: 5
      start_period: 30s

  trainmodel:
    build: .
    volumes:
      - .:/usr/src/app
    working_dir: /usr/src/app
    depends_on:
      server:
        condition: service_healthy
    command: python clf-train-registry.py http://server:5000 --outputTestData
    environment:
      - MLFLOW_TRACKING_URI=http://server:5000

  servemodel:
    build: .
    ports:
      - "1234:1234"
    volumes:
      - .:/usr/src/app
    working_dir: /usr/src/app
    depends_on:
      trainmodel:
        condition: service_completed_successfully
      server:
        condition: service_healthy
    command: bash serveModel.sh models:/clf-model@Staging
    environment:
      - MLFLOW_TRACKING_URI=http://server:5000
```

### Step 7 Verification Checklist
- [ ] Run: `docker compose -f docker-compose.yml up --build`
- [ ] Verify server starts and becomes healthy (check for healthcheck passes)
- [ ] Verify training completes and model is registered
- [ ] Verify servemodel starts successfully
- [ ] Access MLflow UI at http://localhost:8000
- [ ] Verify model appears in Models tab with "Staging" alias
- [ ] In a new terminal, run: `./predict.sh test.csv`
- [ ] Verify JSON array of probabilities is returned
- [ ] Stop with Ctrl+C

### Step 7 STOP & COMMIT
**STOP & COMMIT:** Stop here and wait for the user to test, stage, and commit:
```bash
git add docker-compose.yml
git commit -m "Add full docker-compose stack with registry and health checks"
```

---

## Step 8: Documentation and Sample Data

### Step 8.1: Create test.csv
- [x] Create the file `test.csv` in the project root
- [x] Copy and paste the code below into `test.csv`:

```csv
mean radius,mean texture,mean perimeter,mean area,mean smoothness,mean compactness,mean concavity,mean concave points,mean symmetry,mean fractal dimension,radius error,texture error,perimeter error,area error,smoothness error,compactness error,concavity error,concave points error,symmetry error,fractal dimension error,worst radius,worst texture,worst perimeter,worst area,worst smoothness,worst compactness,worst concavity,worst concave points,worst symmetry,worst fractal dimension
17.99,10.38,122.8,1001.0,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019.0,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189
20.57,17.77,132.9,1326.0,0.08474,0.07864,0.0869,0.07017,0.1812,0.05667,0.5435,0.7339,3.398,74.08,0.005225,0.01308,0.0186,0.0134,0.01389,0.003532,24.99,23.41,158.8,1956.0,0.1238,0.1866,0.2416,0.186,0.275,0.08902
19.69,21.25,130.0,1203.0,0.1096,0.1599,0.1974,0.1279,0.2069,0.05999,0.7456,0.7869,4.585,94.03,0.00615,0.04006,0.03832,0.02058,0.0225,0.004571,23.57,25.53,152.5,1709.0,0.1444,0.4245,0.4504,0.243,0.3613,0.08758
11.42,20.38,77.58,386.1,0.1425,0.2839,0.2414,0.1052,0.2597,0.09744,0.4956,1.156,3.445,27.23,0.00911,0.07458,0.05661,0.01867,0.05963,0.009208,14.91,26.5,98.87,567.7,0.2098,0.8663,0.6869,0.2575,0.6638,0.173
12.45,15.7,82.57,477.1,0.1278,0.17,0.1578,0.08089,0.2087,0.07613,0.3345,0.8902,2.217,27.19,0.00751,0.03345,0.03672,0.01137,0.02165,0.005082,15.47,23.75,103.4,741.6,0.1791,0.5249,0.5355,0.1741,0.3985,0.1244
```

### Step 8.2: Create README.md
- [x] Create the file `README.md` in the project root
- [x] Copy and paste the code below into `README.md`:

```markdown
# Taller MLflow + Docker

Un proyecto completo para aprender el ciclo de vida del Machine Learning utilizando MLflow y Docker en un taller practico de 2 horas.

## Descripcion General

Este proyecto demuestra como transformar datos en modelos desplegados, cubriendo:
- Entrenamiento de modelos con scikit-learn
- Seguimiento de experimentos con MLflow
- Registro y versionado de modelos
- Servicio de modelos via API REST
- Orquestacion con Docker Compose

## Conceptos de MLflow

### MLflow Tracking

MLflow Tracking es el componente para registrar y consultar experimentos de Machine Learning. Permite:

- **Parametros**: Registrar hiperparametros del modelo (ej: `n_estimators=100`)
- **Metricas**: Guardar metricas de rendimiento (ej: `accuracy`, `f1`, `precision`, `recall`)
- **Artefactos**: Almacenar archivos generados (modelos, graficas, datos)
- **Metadatos**: Capturar informacion del entorno de ejecucion

El servidor de tracking provee una interfaz web para visualizar y comparar experimentos.

### MLflow Model Registry

El Model Registry es un almacen centralizado para gestionar el ciclo de vida de modelos:

- **Registro**: Guardar modelos entrenados con nombre y version
- **Versionado**: Mantener historial de versiones del modelo
- **Alias**: Asignar etiquetas como "Staging" o "Production" a versiones especificas
- **Linaje**: Rastrear que experimento produjo cada modelo

En este proyecto, usamos el alias "Staging" para marcar modelos listos para pruebas.

### MLflow Model Serving

MLflow puede servir modelos como APIs REST:

- **Endpoint**: Expone `/invocations` para recibir predicciones
- **Formatos**: Acepta JSON o CSV como entrada
- **Estandarizacion**: Interfaz consistente independiente del framework de ML
- **Despliegue**: Facilita la transicion de experimento a produccion

## Prerequisitos

- Docker (version 20.10 o superior)
- Docker Compose (version 2.0 o superior)
- Git

Verificar instalacion:
```bash
docker --version
docker compose version
```

## Inicio Rapido

### Opcion 1: Stack Completo (Recomendado)

Ejecuta el servidor MLflow, entrena el modelo con registro, y sirve el modelo:

```bash
# Construir e iniciar todos los servicios
docker compose up --build

# En otra terminal, hacer predicciones
./predict.sh test.csv
```

Acceder a la interfaz MLflow: http://localhost:8000

### Opcion 2: Sin Registro (Simplificado)

Entrena y sirve el modelo sin usar el registro de MLflow:

```bash
# Construir e iniciar servicios
docker compose -f docker-compose-no-registry.yml up --build

# En otra terminal, hacer predicciones
./predict.sh test.csv
```

### Opcion 3: Solo Servidor MLflow

Inicia unicamente el servidor de tracking:

```bash
docker compose -f compose-server.yml up --build
```

Acceder a la interfaz: http://localhost:8000

## Estructura del Proyecto

```
TallerMLFlow/
├── Dockerfile                     # Imagen Docker con Python 3.11 + MLflow
├── docker-compose.yml             # Stack completo: server + train + serve
├── docker-compose-no-registry.yml # Simplificado: train + serve
├── compose-server.yml             # Solo servidor MLflow
├── requirements.txt               # Dependencias Python
├── clf-train.py                   # Entrenamiento sin registro
├── clf-train-registry.py          # Entrenamiento con registro y alias
├── runServer.sh                   # Inicia servidor MLflow
├── serveModel.sh                  # Sirve modelo via API REST
├── predict.sh                     # Realiza predicciones via curl
├── test.csv                       # Datos de prueba
└── README.md                      # Esta documentacion
```

## Uso Detallado

### Entrenamiento Manual

```bash
# Entrenar sin registro (guarda modelo localmente)
docker run --rm -v $(pwd):/usr/src/app mlflow-workshop \
    python clf-train.py --outputTestData

# Entrenar con registro (requiere servidor activo)
docker run --rm -v $(pwd):/usr/src/app --network host mlflow-workshop \
    python clf-train-registry.py http://localhost:8000
```

### Servir Modelo Manualmente

```bash
# Servir modelo local
./serveModel.sh clf-model

# Servir modelo desde registro
./serveModel.sh models:/clf-model@Staging
```

### Hacer Predicciones

```bash
# Usando el script
./predict.sh test.csv

# Usando curl directamente
curl -X POST http://localhost:1234/invocations \
    -H "Content-Type: text/csv" \
    --data-binary @test.csv
```

## Dataset

Este proyecto utiliza el dataset Wisconsin Breast Cancer de scikit-learn:
- **Muestras**: 569
- **Caracteristicas**: 30 (medidas de nucleos celulares)
- **Clases**: Maligno (1) vs Benigno (0)
- **Division**: 80% entrenamiento, 20% prueba

## Metricas del Modelo

El modelo registra las siguientes metricas:
- **Accuracy**: Proporcion de predicciones correctas
- **Precision**: Proporcion de positivos predichos que son correctos
- **Recall**: Proporcion de positivos reales detectados
- **F1-Score**: Media armonica de precision y recall

## Puertos

| Servicio | Puerto Externo | Puerto Interno | Descripcion |
|----------|----------------|----------------|-------------|
| MLflow Server | 8000 | 5000 | Interfaz web y API de tracking |
| Model Serving | 1234 | 1234 | API REST para predicciones |

## Solucion de Problemas

### El servidor no inicia
```bash
# Verificar si el puerto esta en uso
lsof -i :8000
lsof -i :1234

# Detener contenedores existentes
docker compose down
```

### Error de healthcheck
```bash
# Ver logs del servidor
docker compose logs server

# Reiniciar con build limpio
docker compose down
docker compose up --build
```

### Predicciones fallan
```bash
# Verificar que el modelo esta sirviendo
curl http://localhost:1234/health

# Ver logs del servicio
docker compose logs servemodel
```

### Limpiar todo
```bash
# Detener y eliminar contenedores, volumenes, e imagenes
docker compose down -v --rmi all

# Eliminar artefactos locales
rm -rf mlflow-artifact-root mlflow.db clf-model
```

## Referencias

- [Documentacion MLflow](https://mlflow.org/docs/latest/)
- [MLflow Docker](https://mlflow.org/docs/latest/ml/docker)
- [scikit-learn](https://scikit-learn.org/)
- [Tutorial Base](https://github.com/mtpatter/mlflow-tutorial)
```

### Step 8 Verification Checklist
- [ ] README.md is readable and in Spanish
- [ ] test.csv has proper headers matching sklearn breast cancer feature names
- [ ] All documented commands work as expected
- [ ] Run end-to-end test: `docker compose up --build` then `./predict.sh test.csv`

### Step 8 STOP & COMMIT
**STOP & COMMIT:** Stop here and wait for the user to test, stage, and commit:
```bash
git add test.csv README.md
git commit -m "Add documentation in Spanish and sample test data"
```

---

## Final PR Checklist

- [ ] All 8 steps completed and committed
- [ ] `docker compose up --build` works end-to-end
- [ ] `./predict.sh test.csv` returns probability predictions
- [ ] MLflow UI accessible at http://localhost:8000
- [ ] Model appears in registry with "Staging" alias
- [ ] All tests passing
- [ ] Ready for PR review

## Create Pull Request

When all steps are complete:
```bash
git push -u origin feature/mlflow-docker-workshop

gh pr create --title "Add MLflow + Docker workshop project" --body "$(cat <<'EOF'
## Summary
- Complete MLflow + Docker workshop implementation
- Training scripts with and without registry integration
- Docker Compose configurations for different use cases
- Model serving via REST API
- Comprehensive documentation in Spanish

## Test Plan
- [ ] Run `docker compose up --build` and verify all services start
- [ ] Access MLflow UI at http://localhost:8000
- [ ] Run `./predict.sh test.csv` and verify predictions
- [ ] Check model appears in registry with "Staging" alias

Generated with Claude Code
EOF
)"
```
