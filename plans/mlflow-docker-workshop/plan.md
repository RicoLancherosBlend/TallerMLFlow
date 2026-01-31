# MLflow + Docker Workshop Project

**Branch:** `feature/mlflow-docker-workshop`
**Description:** Complete MLflow + Docker project for a 2-hour hands-on ML lifecycle workshop

## Goal
Create a fully reproducible, Dockerized tutorial for training a sklearn classifier and serving it via MLflow. The project demonstrates data-to-model transformation, versioning, and deployment concepts using the breast cancer dataset as a pedagogical vehicle. Running `docker compose up --build` should work end-to-end, and `./predict.sh test.csv` should return probability predictions.

## Architecture Overview

```
TallerMLFlow/
├── Dockerfile                    # Python 3.11 + MLflow environment
├── docker-compose.yml            # Full stack: server + train + serve
├── docker-compose-no-registry.yml # Simplified: train + serve (no registry)
├── compose-server.yml            # MLflow server only
├── requirements.txt              # Python dependencies
├── clf-train.py                  # Training script (no registry)
├── clf-train-registry.py         # Training script (with registry + alias)
├── runServer.sh                  # Starts MLflow tracking server
├── serveModel.sh                 # Serves model via REST API
├── predict.sh                    # Makes predictions via curl
├── test.csv                      # Sample test data (generated)
└── README.md                     # Documentation in Spanish
```

## Implementation Steps

### Step 1: Project Foundation - Dependencies and Dockerfile
**Files:** `requirements.txt`, `Dockerfile`
**What:** Create the Python dependencies file with mlflow>=2.16.0, scikit-learn, pandas, numpy, and supporting libraries. Build a Dockerfile based on Python 3.11 that installs dependencies and exposes ports 5000 (MLflow server) and 1234 (model serving).
**Testing:**
- Run `docker build -t mlflow-workshop .` successfully
- Verify image contains all required packages

### Step 2: MLflow Server Infrastructure
**Files:** `runServer.sh`, `compose-server.yml`
**What:** Create the shell script to start MLflow server with SQLite backend (`sqlite:///mlflow.db`) and local artifact storage (`./mlflow-artifact-root`). Create a standalone docker-compose file for running only the MLflow server on port 8000.
**Testing:**
- Run `docker compose -f compose-server.yml up --build`
- Access MLflow UI at http://localhost:8000
- Verify experiments page loads correctly

### Step 3: Basic Training Script (No Registry)
**Files:** `clf-train.py`
**What:** Create the training script that:
- Loads breast cancer dataset from sklearn
- Splits data 80/20 with stratification
- Creates a Pipeline with StandardScaler + RandomForestClassifier (100 trees, balanced weights)
- Wraps predict method to return probabilities (rounded to 4 decimals)
- Saves model locally using MLflow
- Optionally exports test data to CSV via `--outputTestData` flag
**Testing:**
- Run script locally or in container
- Verify `clf-model/` directory is created with MLmodel file
- Verify test.csv is generated when flag is used

### Step 4: Model Serving Infrastructure
**Files:** `serveModel.sh`, `predict.sh`
**What:** Create shell scripts for:
- `serveModel.sh`: Serves model via `mlflow models serve` on port 1234, accepting model path as argument
- `predict.sh`: Makes POST request to `/invocations` endpoint with CSV data
Both scripts must have execution permissions.
**Testing:**
- Manually serve the model and call predict.sh with test.csv
- Verify JSON array of probabilities is returned

### Step 5: Simple Docker Compose (No Registry)
**Files:** `docker-compose-no-registry.yml`
**What:** Create docker-compose configuration with two services:
- `trainmodel`: Builds image, runs clf-train.py to train and save model locally, generates test.csv
- `servemodel`: Depends on trainmodel completion, serves the local model on port 1234
Both services share volume mount and working directory.
**Testing:**
- Run `docker compose -f docker-compose-no-registry.yml up --build`
- Wait for model to train and server to start
- Run `./predict.sh test.csv` and verify probability predictions

### Step 6: Training Script with Registry
**Files:** `clf-train-registry.py`
**What:** Create the enhanced training script that:
- Accepts tracking URI as argument (http://server:5000)
- Connects to MLflow tracking server
- Logs metrics: accuracy, precision, recall (train and test)
- Registers model in MLflow registry
- Waits for model to reach READY status (polling with retries)
- Assigns "Staging" alias to the new model version
- Validates alias assignment
**Testing:**
- Run with MLflow server active
- Verify model appears in registry with "Staging" alias
- Verify metrics are logged and visible in MLflow UI

### Step 7: Full Docker Compose Stack
**Files:** `docker-compose.yml`
**What:** Create the complete docker-compose configuration with three services:
- `server`: MLflow tracking server with health checks (curl-based), port 8000:5000
- `trainmodel`: Depends on server health, runs clf-train-registry.py
- `servemodel`: Depends on trainmodel completion and server health, serves model from registry using `models:/clf-model@Staging` on port 1234
Configure proper service dependencies, health checks with start_period, and environment variables.
**Testing:**
- Run `docker compose -f docker-compose.yml up --build`
- Verify all three services start in correct order
- Access MLflow UI at http://localhost:8000
- Run `./predict.sh test.csv` and verify predictions

### Step 8: Documentation and Sample Data
**Files:** `README.md`, `test.csv`
**What:** Create comprehensive README in Spanish covering:
- Project overview and workshop objectives
- Prerequisites (Docker, Docker Compose)
- Quick start instructions for each compose variant
- Explanation of data lifecycle concepts applied to ML
- MLflow concepts (tracking, registry, model serving)
- File structure explanation
- Troubleshooting section
Create a pre-generated test.csv with sample breast cancer features for testing predictions.
**Testing:**
- Follow README instructions on a clean environment
- Verify all documented commands work as expected
- Verify test.csv works with prediction endpoint

## Technical Specifications

### Docker Configuration
| Setting | Value |
|---------|-------|
| Base Image | python:3.11 |
| Working Directory | /usr/src/app |
| Exposed Ports | 5000 (MLflow), 1234 (Model Serve) |
| Volume Mount | .:/usr/src/app |

### MLflow Configuration
| Setting | Value |
|---------|-------|
| Backend Store | sqlite:///mlflow.db |
| Artifact Root | ./mlflow-artifact-root |
| Server Host | 0.0.0.0 |
| Server Port | 5000 (internal), 8000 (external) |
| Model Serve Port | 1234 |

### Model Specifications
| Setting | Value |
|---------|-------|
| Algorithm | RandomForestClassifier |
| Dataset | sklearn.datasets.load_breast_cancer() |
| Train/Test Split | 80/20 with stratification |
| Preprocessing | StandardScaler |
| Output | Probabilities (class 1), rounded to 4 decimals |
| Metrics Logged | accuracy, precision, recall |

### Dependencies (requirements.txt)
```
mlflow>=2.16.0
numpy>=2.0.0
pandas>=2.0.0
scikit-learn>=1.5.0
scipy>=1.14.0
cloudpickle>=3.0.0
```

## Service Dependencies Diagram

```
                    ┌─────────────┐
                    │   server    │
                    │ (MLflow UI) │
                    │  port 8000  │
                    └──────┬──────┘
                           │ healthcheck
                           ▼
                    ┌─────────────┐
                    │ trainmodel  │
                    │ (training)  │
                    └──────┬──────┘
                           │ depends_on
                           ▼
                    ┌─────────────┐
                    │ servemodel  │
                    │ (REST API)  │
                    │  port 1234  │
                    └─────────────┘
```

## Notes

- All shell scripts must have `chmod +x` execution permissions
- The MLflow server uses SQLite for simplicity (suitable for workshop, not production)
- Health checks use curl to verify server readiness before dependent services start
- The `--env-manager local` flag avoids conda/virtualenv creation in containers
- Model alias "Staging" is used instead of deprecated stage-based transitions

## References

- Base tutorial: https://github.com/mtpatter/mlflow-tutorial
- MLflow Documentation: https://mlflow.org/docs/latest/
- MLflow Docker: https://mlflow.org/docs/latest/ml/docker
