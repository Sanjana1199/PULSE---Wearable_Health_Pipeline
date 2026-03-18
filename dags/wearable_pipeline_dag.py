"""
Airflow DAG — Wearable Health Pipeline Orchestration

This DAG orchestrates the entire batch pipeline:
  ingest_bronze → transform_silver → transform_gold → feature_engineering → train_model

Schedule: Runs daily at 6am UTC
Retries: Each task retries up to 2 times with 5-minute delay
Model training: Only runs on Mondays (weekly, not daily)

How Airflow DAGs work:
1. Airflow reads this Python file and finds the DAG object
2. The DAG defines tasks and their dependencies
3. Airflow's scheduler triggers the DAG based on the schedule
4. Tasks run in order, respecting dependencies
5. If a task fails, downstream tasks are skipped (no point running
   Gold if Silver failed)
6. You can monitor everything in the Airflow web UI at localhost:8080
"""

from datetime import datetime, timedelta
from pathlib import Path
import sys

from airflow import DAG
from airflow.operators.python import PythonOperator, ShortCircuitOperator

# Add our project's src directory to Python's path so we can
# import our modules. Airflow runs from its own directory,
# so it won't find our code unless we tell it where to look.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ── Default arguments applied to ALL tasks ─────────────────────
# These are like "settings" that every task inherits unless overridden.
default_args = {
    "owner": "sanjana",                      # Who owns this pipeline
    "depends_on_past": False,                # Don't wait for yesterday's run
    "email_on_failure": False,               # Set True + add email in production
    "email_on_retry": False,
    "retries": 2,                            # Retry failed tasks up to 2 times
    "retry_delay": timedelta(minutes=5),     # Wait 5 min between retries
}


# ── Task functions ─────────────────────────────────────────────
# Each function wraps one of our pipeline scripts.
# PythonOperator calls these functions as tasks.
#
# Why wrap them instead of importing main() directly?
# Because we want to add logging, error handling, and
# Airflow-specific context (like the execution date).

def run_bronze_ingestion(**context):
    """
    Task 1: Ingest raw CSVs into Bronze Delta Lake.

    **context captures Airflow metadata like execution_date,
    dag_run info, etc. We don't use it here but it's available
    if needed (e.g., for processing only today's data).
    """
    from src.batch.ingest_fitbit import get_spark, ingest_synthetic, ingest_fitbit

    print(f"Execution date: {context['ds']}")

    spark = get_spark()
    try:
        ingest_synthetic(spark)
        ingest_fitbit(spark)
        print("Bronze ingestion complete.")
    finally:
        spark.stop()


def run_silver_transforms(**context):
    """
    Task 2: Clean and standardize Bronze → Silver.
    """
    from src.batch.transform_silver import (
        get_spark, transform_heart_rate, transform_sleep,
        transform_steps, transform_calories,
    )

    print(f"Execution date: {context['ds']}")

    spark = get_spark()
    try:
        transform_heart_rate(spark)
        transform_sleep(spark)
        transform_steps(spark)
        transform_calories(spark)
        print("Silver transforms complete.")
    finally:
        spark.stop()


def run_gold_transforms(**context):
    """
    Task 3: Aggregate Silver → Gold.
    """
    from src.batch.transform_gold import (
        get_spark, build_hourly_hr_stats, build_daily_user_summary,
    )

    print(f"Execution date: {context['ds']}")

    spark = get_spark()
    try:
        build_hourly_hr_stats(spark)
        build_daily_user_summary(spark)
        print("Gold transforms complete.")
    finally:
        spark.stop()


def run_feature_engineering(**context):
    """
    Task 4: Create ML-ready features from Gold data.
    """
    from src.batch.feature_engineering import get_spark, build_features
    from pathlib import Path

    print(f"Execution date: {context['ds']}")

    spark = get_spark()
    try:
        features = build_features(spark)
        output_path = str(
            Path(__file__).resolve().parent.parent
            / "data" / "delta" / "features" / "daily_features"
        )
        features.write.format("delta").mode("overwrite").save(output_path)
        print(f"Feature engineering complete: {features.count()} rows")
    finally:
        spark.stop()


def check_if_training_day(**context):
    """
    Gate task: Only allow model training on Mondays.

    ShortCircuitOperator runs this function. If it returns True,
    downstream tasks run. If False, they're skipped.

    Why not train every day?
    - Training takes time and resources
    - The model doesn't change much day to day
    - Weekly retraining is standard for anomaly detection
    - Monday = start of the week, fresh model for the week ahead
    """
    execution_date = context["execution_date"]
    is_monday = execution_date.weekday() == 0  # 0 = Monday
    print(f"Is Monday? {is_monday} (day={execution_date.strftime('%A')})")
    return is_monday


def run_model_training(**context):
    """
    Task 5: Train Isolation Forest and log to MLflow.
    """
    from src.ml.train_model import (
        get_spark, load_features, train_isolation_forest,
        log_to_mlflow, save_predictions,
    )

    print(f"Execution date: {context['ds']}")

    spark = get_spark()
    try:
        pdf = load_features(spark)
        results = train_isolation_forest(pdf)
        run_id = log_to_mlflow(results)
        save_predictions(spark, pdf, results)
        print(f"Model training complete. MLflow run: {run_id}")
    finally:
        spark.stop()


# ── DAG Definition ─────────────────────────────────────────────
# This is where we wire everything together.
#
# dag_id: unique name for this DAG (shows in Airflow web UI)
# schedule_interval: when to run ("0 6 * * *" = daily at 6am UTC)
#   Cron format: minute hour day_of_month month day_of_week
#   0 6 * * * means: minute=0, hour=6, every day, every month, every weekday
# start_date: when the DAG "starts" (Airflow won't schedule runs before this)
# catchup: if True, Airflow runs the DAG for every missed day since start_date
#   We set False to avoid running hundreds of backfill jobs on first deploy

with DAG(
    dag_id="wearable_health_pipeline",
    default_args=default_args,
    description="Daily batch pipeline: Bronze → Silver → Gold → Features → ML",
    schedule_interval="0 6 * * *",   # Daily at 6am UTC
    start_date=datetime(2024, 3, 1),
    catchup=False,                    # Don't backfill on first deploy
    tags=["wearable", "health", "batch", "ml"],
) as dag:

    # ── Define tasks ───────────────────────────────────────────
    # Each task = one step of the pipeline
    # PythonOperator: "run this Python function as a task"
    # provide_context=True: pass Airflow metadata to the function

    t1_ingest = PythonOperator(
        task_id="ingest_bronze",
        python_callable=run_bronze_ingestion,
    )

    t2_silver = PythonOperator(
        task_id="transform_silver",
        python_callable=run_silver_transforms,
    )

    t3_gold = PythonOperator(
        task_id="transform_gold",
        python_callable=run_gold_transforms,
    )

    t4_features = PythonOperator(
        task_id="feature_engineering",
        python_callable=run_feature_engineering,
    )

    # ShortCircuitOperator: if the function returns False, all
    # downstream tasks are SKIPPED (not failed — just skipped).
    # This is how we make model training weekly instead of daily.
    t5_check_training = ShortCircuitOperator(
        task_id="check_if_training_day",
        python_callable=check_if_training_day,
    )

    t6_train = PythonOperator(
        task_id="train_model",
        python_callable=run_model_training,
    )

    # ── Define dependencies ────────────────────────────────────
    # >> means "runs before" (sets upstream dependency)
    # This reads as: ingest THEN silver THEN gold THEN features
    # THEN check if Monday THEN train model
    #
    # In the Airflow web UI, this shows as a left-to-right graph
    # with arrows connecting each task.

    t1_ingest >> t2_silver >> t3_gold >> t4_features >> t5_check_training >> t6_train
