"""
Silver Layer Transforms — Clean, standardize, and validate Bronze data

Bronze = raw data, exactly as it arrived (messy)
Silver = cleaned, standardized, trustworthy data

What this script does:
1. Reads Bronze Delta tables
2. Renames columns to a consistent schema
3. Parses timestamps into proper format
4. Removes duplicates
5. Filters out invalid/impossible values
6. Combines synthetic + Fitbit into unified tables
7. Writes clean data as Silver Delta tables
"""

from pathlib import Path

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, DoubleType

# ── Project paths ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BRONZE_DIR = PROJECT_ROOT / "data" / "delta" / "bronze"
SILVER_DIR = PROJECT_ROOT / "data" / "delta" / "silver"


def get_spark() -> SparkSession:
    """Create SparkSession with Delta Lake support."""
    return (
        SparkSession.builder
        .appName("WearableHealth-SilverTransforms")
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


# ──────────────────────────────────────────────────────────────
# HEART RATE — the most important table for anomaly detection
# ──────────────────────────────────────────────────────────────

def clean_synthetic_heart_rate(spark: SparkSession) -> DataFrame:
    """
    Clean synthetic heart rate from Bronze.

    Our synthetic data is already well-structured because we
    generated it ourselves. But we still:
    - Cast columns to proper types (Spark read them as strings)
    - Validate the heart rate range
    - Parse the timestamp string into a real timestamp type
    """
    df = spark.read.format("delta").load(
        str(BRONZE_DIR / "synthetic_heart_rate")
    )

    df = (
        df
        # to_timestamp() converts a string like "2024-03-01 00:00:00"
        # into a Spark TimestampType. This lets us do date math later
        # (like "give me all readings from March 5th")
        .withColumn("timestamp", F.to_timestamp("timestamp"))

        # cast() converts string → number. Bronze loaded everything
        # as strings because we used inferSchema which sometimes
        # guesses wrong. Explicit casting is safer.
        .withColumn("heart_rate", F.col("heart_rate").cast(DoubleType()))
        .withColumn("is_anomaly", F.col("is_anomaly").cast(IntegerType()))

        # Keep only readings in the physiological range.
        # A human heart rate below 30 or above 220 is either a
        # sensor error or the person needs an ambulance, not analytics.
        .filter(F.col("heart_rate").between(30, 220))

        # Drop exact duplicate rows. If the same user has the same
        # timestamp with the same HR value twice, keep only one.
        .dropDuplicates(["user_id", "timestamp"])

        # Add a column to track which source this came from
        .withColumn("source", F.lit("synthetic"))
    )

    return df


def clean_fitbit_heart_rate(spark: SparkSession) -> DataFrame:
    """
    Clean Fitbit Kaggle heart rate from Bronze.

    This is where the real cleaning happens because Fitbit data
    has different column names and date formats:
    - "Id" → "user_id"
    - "Value" → "heart_rate"
    - "Time" → "timestamp" (format: "4/1/2016 7:54:00 AM")

    withColumnRenamed() changes a column's name without touching the data.
    It's like renaming a spreadsheet column header.
    """
    df = spark.read.format("delta").load(
        str(BRONZE_DIR / "fitbit_heartrate")
    )

    df = (
        df
        # Rename columns to match our standard schema
        .withColumnRenamed("Id", "user_id")
        .withColumnRenamed("Value", "heart_rate")

        # Cast user_id to string (Fitbit uses numeric IDs like 2022484408)
        .withColumn("user_id", F.col("user_id").cast("string"))

        # Parse the Fitbit timestamp format.
        # "M/d/yyyy h:mm:ss a" means:
        #   M = month (no leading zero), d = day (no leading zero)
        #   yyyy = 4-digit year, h = hour (12-hour clock)
        #   mm = minutes, ss = seconds, a = AM/PM
        .withColumn(
            "timestamp",
            F.to_timestamp("Time", "M/d/yyyy h:mm:ss a")
        )

        .withColumn("heart_rate", F.col("heart_rate").cast(DoubleType()))

        # Fitbit data has no anomaly labels — that's only in our
        # synthetic data. We set is_anomaly = 0 (unknown/not labeled).
        .withColumn("is_anomaly", F.lit(0).cast(IntegerType()))

        .filter(F.col("heart_rate").between(30, 220))
        .filter(F.col("timestamp").isNotNull())
        .dropDuplicates(["user_id", "timestamp"])

        # Keep only the columns we need (drop "Time", "_source", etc.)
        .select("user_id", "timestamp", "heart_rate", "is_anomaly")
        .withColumn("source", F.lit("fitbit"))
    )

    return df


def transform_heart_rate(spark: SparkSession) -> int:
    """
    Combine both sources into one unified Silver heart rate table.

    unionByName() stacks two DataFrames vertically, matching by
    column name. It's like pandas pd.concat() but for Spark.
    """
    print("  Transforming heart rate...")

    synthetic = clean_synthetic_heart_rate(spark)
    fitbit = clean_fitbit_heart_rate(spark)

    # Select same columns in same order before union
    columns = ["user_id", "timestamp", "heart_rate", "is_anomaly", "source"]
    combined = synthetic.select(columns).unionByName(fitbit.select(columns))

    output_path = str(SILVER_DIR / "heart_rate")
    combined.write.format("delta").mode("overwrite").save(output_path)

    count = combined.count()
    print(f"    → {count:,} rows → {output_path}")
    return count


# ──────────────────────────────────────────────────────────────
# SLEEP
# ──────────────────────────────────────────────────────────────

def transform_sleep(spark: SparkSession) -> int:
    """
    Clean and write Silver sleep table.

    We only use our synthetic sleep data here because the Fitbit
    sleep data (minuteSleep_merged.csv) is minute-level sleep state
    tracking (value 1/2/3 = asleep/restless/awake), which is a
    different format from our nightly summary records.

    In a real production system, you'd write a separate transform
    to aggregate the Fitbit minute-level data into nightly summaries.
    For this project, our synthetic sleep data is more complete.
    """
    print("  Transforming sleep...")

    df = spark.read.format("delta").load(
        str(BRONZE_DIR / "synthetic_sleep")
    )

    df = (
        df
        .withColumn("date", F.to_date("date"))
        .withColumn("total_minutes", F.col("total_minutes").cast(IntegerType()))
        .withColumn("deep_minutes", F.col("deep_minutes").cast(IntegerType()))
        .withColumn("light_minutes", F.col("light_minutes").cast(IntegerType()))
        .withColumn("rem_minutes", F.col("rem_minutes").cast(IntegerType()))
        .withColumn("awake_minutes", F.col("awake_minutes").cast(IntegerType()))
        .withColumn("sleep_score", F.col("sleep_score").cast(IntegerType()))

        # Validate: total sleep should be between 1 hour and 16 hours
        .filter(F.col("total_minutes").between(60, 960))

        # Validate: sleep score should be between 0 and 100
        .filter(F.col("sleep_score").between(0, 100))

        .dropDuplicates(["user_id", "date"])

        .select(
            "user_id", "date", "sleep_onset", "total_minutes",
            "deep_minutes", "light_minutes", "rem_minutes",
            "awake_minutes", "sleep_score"
        )
    )

    output_path = str(SILVER_DIR / "sleep")
    df.write.format("delta").mode("overwrite").save(output_path)

    count = df.count()
    print(f"    → {count:,} rows → {output_path}")
    return count


# ──────────────────────────────────────────────────────────────
# STEPS
# ──────────────────────────────────────────────────────────────

def transform_steps(spark: SparkSession) -> int:
    """
    Clean and combine steps data from both sources.

    Synthetic: columns are user_id, timestamp, steps
    Fitbit: columns are Id, ActivityHour, StepTotal
    """
    print("  Transforming steps...")

    # Clean synthetic
    synthetic = spark.read.format("delta").load(
        str(BRONZE_DIR / "synthetic_steps")
    )
    synthetic = (
        synthetic
        .withColumn("timestamp", F.to_timestamp("timestamp"))
        .withColumn("steps", F.col("steps").cast(IntegerType()))
        .filter(F.col("steps") >= 0)
        .dropDuplicates(["user_id", "timestamp"])
        .select("user_id", "timestamp", "steps")
        .withColumn("source", F.lit("synthetic"))
    )

    # Clean Fitbit
    fitbit = spark.read.format("delta").load(
        str(BRONZE_DIR / "fitbit_steps")
    )
    fitbit = (
        fitbit
        .withColumnRenamed("Id", "user_id")
        .withColumn("user_id", F.col("user_id").cast("string"))
        .withColumn(
            "timestamp",
            F.to_timestamp("ActivityHour", "M/d/yyyy h:mm:ss a")
        )
        .withColumnRenamed("StepTotal", "steps")
        .withColumn("steps", F.col("steps").cast(IntegerType()))
        .filter(F.col("steps") >= 0)
        .filter(F.col("timestamp").isNotNull())
        .dropDuplicates(["user_id", "timestamp"])
        .select("user_id", "timestamp", "steps")
        .withColumn("source", F.lit("fitbit"))
    )

    combined = synthetic.unionByName(fitbit)

    output_path = str(SILVER_DIR / "steps")
    combined.write.format("delta").mode("overwrite").save(output_path)

    count = combined.count()
    print(f"    → {count:,} rows → {output_path}")
    return count


# ──────────────────────────────────────────────────────────────
# CALORIES
# ──────────────────────────────────────────────────────────────

def transform_calories(spark: SparkSession) -> int:
    """
    Clean and combine calories data from both sources.

    Synthetic: daily records with user_id, date, calories_burned, bmr, active_calories
    Fitbit: hourly records with Id, ActivityHour, Calories
    """
    print("  Transforming calories...")

    # Clean synthetic (daily level)
    synthetic = spark.read.format("delta").load(
        str(BRONZE_DIR / "synthetic_calories")
    )
    synthetic = (
        synthetic
        .withColumn("date", F.to_date("date"))
        .withColumn("calories_burned", F.col("calories_burned").cast(IntegerType()))
        .filter(F.col("calories_burned") > 0)
        .dropDuplicates(["user_id", "date"])
        .select("user_id", "date", "calories_burned")
        .withColumn("source", F.lit("synthetic"))
    )

    # Clean Fitbit (hourly → aggregate to daily for consistency)
    fitbit = spark.read.format("delta").load(
        str(BRONZE_DIR / "fitbit_calories")
    )
    fitbit = (
        fitbit
        .withColumnRenamed("Id", "user_id")
        .withColumn("user_id", F.col("user_id").cast("string"))
        .withColumn(
            "timestamp",
            F.to_timestamp("ActivityHour", "M/d/yyyy h:mm:ss a")
        )
        .withColumn("Calories", F.col("Calories").cast(IntegerType()))
        .filter(F.col("timestamp").isNotNull())

        # Fitbit calories are hourly. We sum them up to daily totals
        # to match our synthetic data's granularity.
        # .groupBy() is like SQL GROUP BY — it groups rows together
        # F.sum() adds up all values in each group
        # F.to_date() extracts just the date part from a timestamp
        .groupBy(
            F.col("user_id"),
            F.to_date("timestamp").alias("date")
        )
        .agg(F.sum("Calories").alias("calories_burned"))

        .filter(F.col("calories_burned") > 0)
        .withColumn("source", F.lit("fitbit"))
    )

    combined = synthetic.unionByName(fitbit)

    output_path = str(SILVER_DIR / "calories")
    combined.write.format("delta").mode("overwrite").save(output_path)

    count = combined.count()
    print(f"    → {count:,} rows → {output_path}")
    return count


# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────

def main():
    """Run all Silver transforms."""
    print("=" * 60)
    print("SILVER LAYER TRANSFORMS")
    print("=" * 60)

    spark = get_spark()

    counts = {}
    counts["heart_rate"] = transform_heart_rate(spark)
    counts["sleep"] = transform_sleep(spark)
    counts["steps"] = transform_steps(spark)
    counts["calories"] = transform_calories(spark)

    print("\n" + "=" * 60)
    print("SILVER TRANSFORMS COMPLETE")
    print("=" * 60)
    total = 0
    for table, count in counts.items():
        print(f"  {table}: {count:,} rows")
        total += count
    print(f"\n  TOTAL: {total:,} rows in Silver")

    spark.stop()


if __name__ == "__main__":
    main()
