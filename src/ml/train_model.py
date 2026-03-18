"""
ML Model Training — Isolation Forest Anomaly Detection

This script:
1. Loads the feature table we just built
2. Trains an Isolation Forest model
3. Logs everything to MLflow (parameters, metrics, model)
4. Saves predictions back to Delta Lake

Why Isolation Forest?
- Unsupervised: doesn't need labeled "normal" vs "abnormal" examples
- Fast: trains in seconds even on large datasets
- Interpretable: gives an anomaly score we can threshold
- Industry standard for anomaly detection on tabular health data

Key parameter — contamination:
This tells the model "what percentage of data do you expect to be
anomalous?" We set it to 0.05 (5%). This doesn't mean exactly 5%
will be flagged — it's a hint that helps the model calibrate its
threshold. In our synthetic data, we injected 2% anomalies, so
5% gives us a safety margin to catch borderline cases too.
"""

import os
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score
import mlflow
import mlflow.sklearn

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ── Project paths ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FEATURES_DIR = PROJECT_ROOT / "data" / "delta" / "features"
PREDICTIONS_DIR = PROJECT_ROOT / "data" / "delta" / "predictions"
MLFLOW_DIR = PROJECT_ROOT / "mlruns"

# Tell MLflow to store experiments locally in our project folder
mlflow.set_tracking_uri(f"file://{MLFLOW_DIR}")


def get_spark() -> SparkSession:
    """Create SparkSession with Delta Lake support."""
    return (
        SparkSession.builder
        .appName("WearableHealth-MLTraining")
        .config(
            "spark.jars.packages",
            "io.delta:delta-spark_2.12:3.1.0"
        )
        .config(
            "spark.sql.extensions",
            "io.delta.sql.DeltaSparkSessionExtension"
        )
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog"
        )
        .master("local[*]")
        .getOrCreate()
    )


def load_features(spark: SparkSession) -> pd.DataFrame:
    """
    Load feature table from Delta Lake and convert to pandas.

    Why convert to pandas here?
    - scikit-learn (which Isolation Forest comes from) works with pandas/numpy
    - PySpark is great for large-scale processing, but ML training on
      779 rows doesn't need distributed computing
    - This is a common pattern: use Spark for data prep, pandas for ML

    .toPandas() collects all the Spark data into a single pandas DataFrame.
    Only do this when the data fits in memory (our 779 rows easily do).
    """
    print("  Loading features from Delta Lake...")
    df = spark.read.format("delta").load(str(FEATURES_DIR / "daily_features"))

    # Convert to pandas for scikit-learn
    pdf = df.toPandas()
    print(f"  Loaded {len(pdf):,} rows, {len(pdf.columns)} columns")

    return pdf


def train_isolation_forest(
    pdf: pd.DataFrame,
    contamination: float = 0.05,
    n_estimators: int = 100,
    random_state: int = 42,
) -> dict:
    """
    Train Isolation Forest and return results.

    Parameters explained:
    - contamination: expected proportion of anomalies (0.05 = 5%)
    - n_estimators: number of isolation trees to build (more = more accurate
      but slower). 100 is the standard default.
    - random_state: seed for reproducibility. Same seed = same results every time.

    Steps:
    1. Select feature columns (exclude identifiers like user_id, date)
    2. Scale features (StandardScaler)
    3. Train Isolation Forest
    4. Get predictions and scores
    5. Evaluate against our synthetic anomaly labels
    """

    # ── Step 1: Select features ────────────────────────────────
    # These are the columns the model will learn from.
    # We EXCLUDE user_id and date — those are identifiers, not features.
    # We also EXCLUDE anomaly_count — that's what we're trying to detect,
    # so including it would be cheating (data leakage).
    feature_cols = [
        "avg_hr", "min_hr", "max_hr", "stddev_hr",
        "total_steps", "total_calories",
        "sleep_score", "sleep_minutes", "deep_sleep_pct",
        "hr_range", "rest_to_active_ratio", "is_weekend",
        "hr_zscore", "steps_zscore", "hr_rolling_3d_avg",
    ]

    X = pdf[feature_cols].copy()

    # Fill any remaining NaN values with 0
    # NaN = "Not a Number" — happens when data is missing.
    # ML models crash on NaN, so we replace with 0.
    X = X.fillna(0)

    # ── Step 2: Scale features ─────────────────────────────────
    # StandardScaler transforms each column to have mean=0 and stddev=1.
    #
    # Why? Because features have very different scales:
    # - avg_hr: 60-100 (small numbers)
    # - total_steps: 0-20000 (huge numbers)
    # - hr_zscore: -3 to 3 (tiny numbers)
    #
    # Without scaling, the model would think steps are "more important"
    # just because the numbers are bigger. Scaling puts everything on
    # the same playing field.
    print("  Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Step 3: Train the model ────────────────────────────────
    print(f"  Training Isolation Forest (contamination={contamination}, "
          f"n_estimators={n_estimators})...")

    model = IsolationForest(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,  # Use all CPU cores for faster training
    )

    # fit_predict() does two things at once:
    # 1. fit: learn what "normal" looks like from the data
    # 2. predict: label each row as normal (1) or anomaly (-1)
    predictions = model.fit_predict(X_scaled)

    # decision_function() returns the anomaly SCORE for each row.
    # More negative = more anomalous.
    # This is more useful than just -1/1 because it tells you
    # HOW anomalous something is, not just yes/no.
    scores = model.decision_function(X_scaled)

    # Convert predictions: sklearn uses 1=normal, -1=anomaly
    # We convert to 1=anomaly, 0=normal (more intuitive)
    predicted_anomaly = (predictions == -1).astype(int)

    # ── Step 4: Evaluate ───────────────────────────────────────
    # We have "ground truth" from our synthetic data: anomaly_count > 0
    # means that day had injected anomalies.
    # This only works for synthetic users — Fitbit users have no labels.
    actual_anomaly = (pdf["anomaly_count"] > 0).astype(int)

    # Only evaluate on rows where we have labels (synthetic users)
    # Fitbit users have anomaly_count = 0 always, which would
    # artificially inflate our "true negative" count
    synthetic_mask = pdf["user_id"].str.startswith("user_")
    if synthetic_mask.sum() > 0:
        y_true = actual_anomaly[synthetic_mask]
        y_pred = predicted_anomaly[synthetic_mask]

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        print(f"\n  Evaluation on synthetic data (labeled ground truth):")
        print(f"    Precision: {precision:.3f}")
        print(f"    Recall:    {recall:.3f}")
        print(f"    F1 Score:  {f1:.3f}")
        print(f"    Anomalies found: {predicted_anomaly[synthetic_mask].sum()} "
              f"/ {len(y_pred)} days")
    else:
        precision, recall, f1 = 0.0, 0.0, 0.0

    total_anomalies = predicted_anomaly.sum()
    print(f"\n  Total anomalies flagged (all users): {total_anomalies} / {len(pdf)} days")

    return {
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "predictions": predicted_anomaly,
        "scores": scores,
        "metrics": {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "total_anomalies_flagged": int(total_anomalies),
            "total_rows": len(pdf),
        },
        "params": {
            "contamination": contamination,
            "n_estimators": n_estimators,
            "random_state": random_state,
            "n_features": len(feature_cols),
        },
    }


def log_to_mlflow(results: dict) -> str:
    """
    Log the training run to MLflow.

    MLflow records:
    - Parameters: what settings you used (contamination, n_estimators)
    - Metrics: how well the model performed (precision, recall, f1)
    - Model artifact: the actual trained model file (so you can reload it)

    Each call to mlflow.start_run() creates a new "run" — like a git commit
    for your ML experiment. You can compare runs in the MLflow web UI.
    """
    print("\n  Logging to MLflow...")

    # Create or get the experiment
    # An "experiment" groups related runs together
    mlflow.set_experiment("wearable-anomaly-detection")

    with mlflow.start_run(run_name="isolation_forest_v1"):
        # Log parameters (inputs to the model)
        for param_name, param_value in results["params"].items():
            mlflow.log_param(param_name, param_value)

        # Log metrics (outputs / performance)
        for metric_name, metric_value in results["metrics"].items():
            mlflow.log_metric(metric_name, metric_value)

        # Log the trained model (saves the actual model file)
        # This lets you reload the model later without retraining
        mlflow.sklearn.log_model(
            results["model"],
            "isolation_forest_model",
        )

        run_id = mlflow.active_run().info.run_id
        print(f"    MLflow run ID: {run_id}")

    return run_id


def save_predictions(spark: SparkSession, pdf: pd.DataFrame, results: dict):
    """
    Save predictions back to Delta Lake.

    We add two columns to the feature table:
    - predicted_anomaly: 1 = flagged as anomaly, 0 = normal
    - anomaly_score: continuous score (more negative = more anomalous)

    This table is what the dashboard will read to show anomaly highlights.
    """
    print("\n  Saving predictions to Delta Lake...")

    pdf = pdf.copy()
    pdf["predicted_anomaly"] = results["predictions"]
    pdf["anomaly_score"] = results["scores"]

    # Convert back to Spark DataFrame and save as Delta
    sdf = spark.createDataFrame(pdf)

    output_path = str(PREDICTIONS_DIR / "daily_anomalies")
    sdf.write.format("delta").mode("overwrite").save(output_path)

    anomaly_count = int(results["predictions"].sum())
    print(f"    → {len(pdf):,} rows saved ({anomaly_count} anomalies flagged)")
    print(f"    → {output_path}")


def main():
    """Full ML training pipeline."""
    print("=" * 60)
    print("ML ANOMALY DETECTION — ISOLATION FOREST")
    print("=" * 60)

    spark = get_spark()

    # Step 1: Load features
    pdf = load_features(spark)

    # Step 2: Train model
    results = train_isolation_forest(pdf)

    # Step 3: Log to MLflow
    run_id = log_to_mlflow(results)

    # Step 4: Save predictions
    save_predictions(spark, pdf, results)

    print("\n" + "=" * 60)
    print("ML TRAINING COMPLETE")
    print("=" * 60)
    print(f"  MLflow run: {run_id}")
    print(f"  Precision: {results['metrics']['precision']:.3f}")
    print(f"  Recall:    {results['metrics']['recall']:.3f}")
    print(f"  F1 Score:  {results['metrics']['f1_score']:.3f}")

    spark.stop()


if __name__ == "__main__":
    main()
