"""
Spark Structured Streaming Consumer — Real-time anomaly detection

This script continuously reads heart rate messages from Kafka,
computes features over sliding windows, and flags anomalies.

What is Spark Structured Streaming?
- Same API as batch Spark, but runs CONTINUOUSLY
- Instead of spark.read → process → write (runs once, stops)
  it's spark.readStream → process → writeStream (runs forever)
- New data is processed as it arrives, in micro-batches

What is a Sliding Window?
- We can't detect anomalies from a single HR reading (one number
  tells you nothing — is 95 bpm high? Depends on context)
- Instead, we look at a WINDOW of readings: the last 5 minutes
- We compute stats over that window: avg, min, max, stddev
- As time moves forward, the window "slides" — dropping old readings,
  adding new ones
- A 5-minute window with a 1-minute slide means:
  Window 1: 10:00-10:05
  Window 2: 10:01-10:06
  Window 3: 10:02-10:07  ... and so on

How this script works:
1. Connect to Kafka topic "raw.heartrate"
2. Parse incoming JSON messages into structured columns
3. Apply a 5-minute sliding window grouped by user
4. Compute window features (avg_hr, stddev_hr, min_hr, max_hr)
5. Flag anomalies using simple threshold rules
6. Write results to console (and could write to Delta Lake or alerts)
"""

from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType, IntegerType, TimestampType
)

# ── Config ─────────────────────────────────────────────────────
KAFKA_BROKER = "localhost:9092"
TOPIC_NAME = "raw.heartrate"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "checkpoints" / "streaming"


def get_spark() -> SparkSession:
    """
    Create SparkSession with Kafka + Delta Lake support.

    The extra package "spark-sql-kafka" lets Spark read from Kafka.
    Without it, Spark only knows files (CSV, Parquet, Delta).
    """
    return (
        SparkSession.builder
        .appName("WearableHealth-StreamingAnomalyDetection")
        .config(
            "spark.jars.packages",
            "io.delta:delta-spark_2.12:3.1.0,"
            "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1"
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


# Define the schema of our Kafka messages
# This tells Spark what columns to expect when parsing the JSON
MESSAGE_SCHEMA = StructType([
    StructField("user_id", StringType(), True),
    StructField("timestamp", StringType(), True),
    StructField("heart_rate", DoubleType(), True),
    StructField("is_anomaly", IntegerType(), True),
    StructField("produced_at", StringType(), True),
])


def start_streaming():
    """
    Start the streaming pipeline.

    The pipeline has 4 stages:
    1. READ from Kafka (readStream)
    2. PARSE JSON messages into columns
    3. WINDOW aggregation (5-min sliding windows)
    4. DETECT anomalies and WRITE results
    """
    print("=" * 60)
    print("SPARK STRUCTURED STREAMING — Anomaly Detection")
    print("=" * 60)

    spark = get_spark()
    spark.sparkContext.setLogLevel("WARN")

    # ── Stage 1: Read from Kafka ───────────────────────────────
    # readStream (not read) = continuous reading
    # Kafka sends raw bytes, which we'll parse in Stage 2
    print("\n  Connecting to Kafka...")
    raw_stream = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BROKER)
        .option("subscribe", TOPIC_NAME)
        .option("startingOffsets", "latest")  # Only read NEW messages
        .load()
    )

    # ── Stage 2: Parse JSON messages ──────────────────────────
    # Kafka gives us columns: key, value, topic, partition, offset, timestamp
    # The actual message is in "value" as raw bytes
    # We cast to string, then parse JSON using our schema
    parsed = (
        raw_stream
        # Cast bytes to string
        .selectExpr("CAST(value AS STRING) as json_str")

        # from_json() parses a JSON string into structured columns
        # using our MESSAGE_SCHEMA definition
        .select(
            F.from_json(F.col("json_str"), MESSAGE_SCHEMA).alias("data")
        )

        # "data.*" unpacks the struct into individual columns
        .select("data.*")

        # Parse timestamp string into real timestamp type
        .withColumn("event_time", F.to_timestamp("timestamp"))

        # Add processing timestamp (when Spark processed this message)
        .withColumn("processing_time", F.current_timestamp())
    )

    # ── Stage 3: Sliding window aggregation ────────────────────
    # window() creates time-based groups:
    # - "5 minutes" = window size (look at 5 min of data)
    # - "1 minute" = slide interval (create a new window every 1 min)
    #
    # So we get overlapping windows:
    #   Window 1: 10:00 - 10:05 → avg, min, max, stddev
    #   Window 2: 10:01 - 10:06 → avg, min, max, stddev
    #   Window 3: 10:02 - 10:07 → avg, min, max, stddev
    #
    # withWatermark() tells Spark: "data can arrive up to 2 minutes
    # late. After that, drop it." This prevents Spark from holding
    # onto old windows forever, which would eat all your memory.
    windowed = (
        parsed
        .withWatermark("event_time", "2 minutes")
        .groupBy(
            F.col("user_id"),
            F.window("event_time", "5 minutes", "1 minute")
        )
        .agg(
            F.avg("heart_rate").alias("avg_hr"),
            F.min("heart_rate").alias("min_hr"),
            F.max("heart_rate").alias("max_hr"),
            F.stddev("heart_rate").alias("stddev_hr"),
            F.count("heart_rate").alias("reading_count"),
            F.sum("is_anomaly").alias("anomaly_count"),
        )
    )

    # ── Stage 4: Anomaly detection + output ────────────────────
    # Simple threshold-based rules for streaming:
    # - avg HR above 120 at rest (possible tachycardia)
    # - avg HR below 45 (possible bradycardia)
    # - stddev above 30 (extremely volatile — sensor issue or arrhythmia)
    # - Multiple anomalies in one window (anomaly burst)
    #
    # In production, you'd load the trained Isolation Forest model
    # and score each window. For streaming demo, thresholds are
    # simpler and more transparent.
    alerts = (
        windowed
        .withColumn(
            "alert_type",
            F.when(F.col("avg_hr") > 120, "HIGH_HR")
            .when(F.col("avg_hr") < 45, "LOW_HR")
            .when(F.col("stddev_hr") > 30, "VOLATILE_HR")
            .when(F.col("anomaly_count") >= 3, "ANOMALY_BURST")
            .otherwise("NORMAL")
        )
        # Extract window start/end as readable columns
        .withColumn("window_start", F.col("window.start"))
        .withColumn("window_end", F.col("window.end"))
        .drop("window")
    )

    # ── Write results to console ───────────────────────────────
    # writeStream (not write) = continuous output
    # "update" mode: only output rows that changed since last batch
    # "complete" mode: output ALL rows every batch (slower)
    #
    # checkpointLocation: Spark saves progress here so if it crashes,
    # it can resume from where it left off (fault tolerance)
    print("  Starting streaming query...\n")

    query = (
        alerts
        .writeStream
        .outputMode("update")
        .format("console")
        .option("truncate", "false")
        .option(
            "checkpointLocation",
            str(CHECKPOINT_DIR / "anomaly_detection")
        )
        .trigger(processingTime="30 seconds")  # Process every 30 seconds
        .start()
    )

    # awaitTermination() keeps the script running forever
    # until you press Ctrl+C
    print("  Streaming is running! Press Ctrl+C to stop.\n")
    query.awaitTermination()


if __name__ == "__main__":
    start_streaming()
