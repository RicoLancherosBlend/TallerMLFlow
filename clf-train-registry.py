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
