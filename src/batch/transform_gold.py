"""
Gold Layer Transforms — Business-ready aggregated tables

Silver = clean, granular data (one HR reading every 15 seconds)
Gold = summarized data ready for dashboards and ML models

What this script creates:
1. gold_daily_user_summary — one row per user per day with all health metrics
2. gold_hourly_hr_stats — one row per user per hour for heart rate patterns
"""

from pathlib import Path

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

# ── Project paths ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SILVER_DIR = PROJECT_ROOT / "data" / "delta" / "silver"
GOLD_DIR = PROJECT_ROOT / "data" / "delta" / "gold"


def get_spark() -> SparkSession:
    """Create SparkSession with Delta Lake support."""
    return (
        SparkSession.builder
        .appName("WearableHealth-GoldTransforms")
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
# HOURLY HR STATS
# ──────────────────────────────────────────────────────────────

def build_hourly_hr_stats(spark: SparkSession) -> DataFrame:
    """
    Aggregate heart rate data to one row per user per hour.

    From Silver, each user has ~240 readings per hour (one every 15 sec).
    We collapse those into summary stats: avg, min, max, count, anomalies.

    Steps:
    1. Read Silver heart rate (5.4M rows)
    2. Extract date and hour from timestamp
    3. Group by user_id + date + hour
    4. Calculate stats for each group
    5. Write to Gold Delta table
    """
    print("  Building hourly HR stats...")

    hr = spark.read.format("delta").load(str(SILVER_DIR / "heart_rate"))

    # F.to_date() extracts date from timestamp: 2024-03-01 14:30:00 → 2024-03-01
    # F.hour() extracts hour: 2024-03-01 14:30:00 → 14
    hourly = (
        hr
        .withColumn("date", F.to_date("timestamp"))
        .withColumn("hour", F.hour("timestamp"))
        .groupBy("user_id", "date", "hour")
        .agg(
            # F.avg = average of all values in the group
            F.avg("heart_rate").alias("avg_hr"),

            # F.min / F.max = lowest and highest value
            F.min("heart_rate").alias("min_hr"),
            F.max("heart_rate").alias("max_hr"),

            # F.stddev = standard deviation — measures how spread out
            # the values are. High stddev means HR was jumping around a lot.
            # A stddev of 5 means "pretty stable", 20+ means "volatile"
            F.stddev("heart_rate").alias("stddev_hr"),

            # F.count = number of readings in this hour
            F.count("heart_rate").alias("reading_count"),

            # F.sum on is_anomaly works because anomaly=1, normal=0
            # So sum gives us the count of anomalies
            F.sum("is_anomaly").alias("anomaly_count"),
        )
        # Round numbers to 1 decimal place for readability
        .withColumn("avg_hr", F.round("avg_hr", 1))
        .withColumn("min_hr", F.round("min_hr", 1))
        .withColumn("max_hr", F.round("max_hr", 1))
        .withColumn("stddev_hr", F.round("stddev_hr", 1))
    )

    output_path = str(GOLD_DIR / "hourly_hr_stats")
    hourly.write.format("delta").mode("overwrite").save(output_path)

    count = hourly.count()
    print(f"    → {count:,} rows → {output_path}")
    return hourly


# ──────────────────────────────────────────────────────────────
# DAILY HR STATS (intermediate — used to build the final summary)
# ──────────────────────────────────────────────────────────────

def _build_daily_hr_stats(spark: SparkSession) -> DataFrame:
    """
    Aggregate heart rate to daily level.

    This is an intermediate DataFrame (not saved separately).
    It gets joined with steps, calories, and sleep to create
    the final daily summary.

    Why a separate function? Because it keeps the code organized.
    Each data source gets its own cleaning logic, then we join
    them all together at the end.
    """
    hr = spark.read.format("delta").load(str(SILVER_DIR / "heart_rate"))

    daily_hr = (
        hr
        .withColumn("date", F.to_date("timestamp"))
        .groupBy("user_id", "date")
        .agg(
            F.avg("heart_rate").alias("avg_hr"),
            F.min("heart_rate").alias("min_hr"),
            F.max("heart_rate").alias("max_hr"),
            F.stddev("heart_rate").alias("stddev_hr"),
            F.count("heart_rate").alias("hr_reading_count"),
            F.sum("is_anomaly").alias("anomaly_count"),
        )
        .withColumn("avg_hr", F.round("avg_hr", 1))
        .withColumn("stddev_hr", F.round("stddev_hr", 1))
    )

    return daily_hr


# ──────────────────────────────────────────────────────────────
# DAILY USER SUMMARY — the main Gold table
# ──────────────────────────────────────────────────────────────

def build_daily_user_summary(spark: SparkSession) -> DataFrame:
    """
    Join daily HR stats + steps + calories + sleep into one row per
    user per day.

    This is the most important table in the project. It's what the
    dashboard displays and what the ML model trains on.

    We use LEFT JOINs because:
    - Not every user has data in every table for every day
    - A user might have HR data but no sleep data (they didn't wear
      the watch to bed)
    - A left join keeps all rows from the LEFT table (daily_hr) and
      fills in NULL where the right table has no match
    - An inner join would DROP those rows entirely, losing data

    The join condition is: same user_id AND same date
    """
    print("  Building daily user summary...")

    # Step 1: Get daily HR stats
    daily_hr = _build_daily_hr_stats(spark)

    # Step 2: Get daily steps
    # Silver steps are hourly, so we sum to daily
    steps = spark.read.format("delta").load(str(SILVER_DIR / "steps"))
    daily_steps = (
        steps
        .withColumn("date", F.to_date("timestamp"))
        .groupBy("user_id", "date")
        .agg(F.sum("steps").alias("total_steps"))
    )

    # Step 3: Get daily calories (already daily in Silver)
    calories = spark.read.format("delta").load(str(SILVER_DIR / "calories"))
    daily_calories = (
        calories
        .select(
            F.col("user_id"),
            F.col("date"),
            F.col("calories_burned").alias("total_calories"),
        )
    )

    # Step 4: Get sleep data
    sleep = spark.read.format("delta").load(str(SILVER_DIR / "sleep"))
    daily_sleep = (
        sleep
        .select(
            "user_id",
            "date",
            "sleep_score",
            F.col("total_minutes").alias("sleep_minutes"),
            F.col("deep_minutes"),
            F.col("total_minutes"),
        )
        # Calculate deep sleep percentage
        # When total_minutes is 0, we'd get division by zero, so we
        # use F.when() as a safety check (like an if-else)
        .withColumn(
            "deep_sleep_pct",
            F.when(
                F.col("total_minutes") > 0,
                F.round(F.col("deep_minutes") / F.col("total_minutes") * 100, 1)
            ).otherwise(0.0)
        )
        .select("user_id", "date", "sleep_score", "sleep_minutes", "deep_sleep_pct")
    )

    # Step 5: Join everything together
    # .join(other_df, on=[columns], how="left")
    # "left" means: keep all rows from daily_hr, add matching data
    # from other tables. If no match exists, those columns become NULL.
    summary = (
        daily_hr
        .join(daily_steps, on=["user_id", "date"], how="left")
        .join(daily_calories, on=["user_id", "date"], how="left")
        .join(daily_sleep, on=["user_id", "date"], how="left")
    )

    # Fill NULLs with 0 for numeric columns where NULL means "no data"
    # For example: if a user has no sleep data, sleep_score = 0 is
    # better than NULL for the ML model
    summary = summary.fillna({
        "total_steps": 0,
        "total_calories": 0,
        "sleep_score": 0,
        "sleep_minutes": 0,
        "deep_sleep_pct": 0.0,
    })

    # Order by user and date for readability
    summary = summary.orderBy("user_id", "date")

    output_path = str(GOLD_DIR / "daily_user_summary")
    summary.write.format("delta").mode("overwrite").save(output_path)

    count = summary.count()
    print(f"    → {count:,} rows → {output_path}")
    return summary


# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────

def main():
    """Run all Gold transforms."""
    print("=" * 60)
    print("GOLD LAYER TRANSFORMS")
    print("=" * 60)

    spark = get_spark()

    hourly = build_hourly_hr_stats(spark)
    summary = build_daily_user_summary(spark)

    # Print a sample of the daily summary so we can verify it looks right
    print("\n" + "=" * 60)
    print("SAMPLE: Daily User Summary (first 5 rows)")
    print("=" * 60)
    summary.show(5, truncate=False)

    print("=" * 60)
    print("GOLD TRANSFORMS COMPLETE")
    print("=" * 60)

    spark.stop()


if __name__ == "__main__":
    main()
