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
