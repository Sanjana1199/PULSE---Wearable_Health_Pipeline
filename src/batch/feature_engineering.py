"""
Feature Engineering — Create ML-ready features from Gold data

Gold tables have clean daily summaries. But ML models work better
with DERIVED features — new columns that capture patterns the raw
metrics don't show directly.

For example:
- avg_hr alone doesn't tell you if 85 bpm is normal for THIS user
- But avg_hr's z-score (how far from this user's personal average)
  tells you "this is 2.5 standard deviations above their normal"

What this script does:
1. Read the Gold daily user summary
2. Calculate per-user statistics (each person's baseline)
3. Create derived features (z-scores, ratios, ranges)
4. Save the feature table to Delta Lake
"""

from pathlib import Path

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# ── Project paths ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
GOLD_DIR = PROJECT_ROOT / "data" / "delta" / "gold"
FEATURES_DIR = PROJECT_ROOT / "data" / "delta" / "features"


def get_spark() -> SparkSession:
    """Create SparkSession with Delta Lake support."""
    return (
        SparkSession.builder
        .appName("WearableHealth-FeatureEngineering")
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


def build_features(spark: SparkSession) -> DataFrame:
    """
    Create ML-ready features from Gold daily summary.

    Features are grouped into categories:

    1. DIRECT FEATURES — simple calculations from existing columns
       - hr_range: max_hr - min_hr (how much HR swung that day)
       - rest_to_active_ratio: min_hr / max_hr
       - is_weekend: 1 if Saturday/Sunday, 0 otherwise

    2. PER-USER Z-SCORES — how unusual is today vs this user's history
       - hr_zscore: (today's avg_hr - user's mean avg_hr) / user's stddev
       - steps_zscore: same idea for steps

       Z-scores are calculated using WINDOW FUNCTIONS.

       What is a window function?
       Regular groupBy collapses rows (100 rows → 1 row per group).
       Window functions calculate across a group but KEEP every row.

       Example: "For each user, calculate the average of avg_hr across
       ALL their days, then put that number on EVERY row for that user."
       The row isn't collapsed — it still has its own date and values,
       plus now it also has the user's overall average.

       Window = "look through a window at the other rows in my group"

    3. ROLLING FEATURES — trends over the past few days
       - hr_rolling_3d_avg: average of avg_hr over past 3 days
       - This captures trends like "HR has been creeping up for 3 days"
    """
    print("  Loading Gold daily summary...")
    df = spark.read.format("delta").load(str(GOLD_DIR / "daily_user_summary"))

    # ── Direct features ────────────────────────────────────────
    print("  Creating direct features...")
    df = (
        df
        # HR range: difference between highest and lowest HR that day
        # A range of 20 means stable, 100+ means extreme swings
        .withColumn("hr_range", F.col("max_hr") - F.col("min_hr"))

        # Ratio of resting to active HR. Close to 1.0 = very flat day,
        # close to 0.3 = big difference between rest and activity
        .withColumn(
            "rest_to_active_ratio",
            F.when(F.col("max_hr") > 0, F.round(F.col("min_hr") / F.col("max_hr"), 3))
            .otherwise(0.0)
        )

        # Weekend flag: dayofweek() returns 1=Sunday, 2=Monday, ..., 7=Saturday
        # So weekend = Sunday(1) or Saturday(7)
        .withColumn(
            "is_weekend",
            F.when(F.dayofweek("date").isin(1, 7), 1).otherwise(0)
        )
    )

    # ── Per-user window for z-scores ───────────────────────────
    print("  Calculating per-user z-scores...")

    # Define a window: "for each user, look at ALL their rows"
    # partitionBy("user_id") means: separate window per user
    user_window = Window.partitionBy("user_id")

    # Calculate each user's personal average and stddev of avg_hr
    # F.avg(...).over(user_window) = "average across all rows for this user"
    df = (
        df
        .withColumn("user_mean_hr", F.avg("avg_hr").over(user_window))
        .withColumn("user_std_hr", F.stddev("avg_hr").over(user_window))
        .withColumn("user_mean_steps", F.avg("total_steps").over(user_window))
        .withColumn("user_std_steps", F.stddev("total_steps").over(user_window))
    )

    # Z-score = (value - mean) / stddev
    # This tells us how many standard deviations away from normal today is
    # Z-score of 0 = perfectly average day
    # Z-score of 2 = unusually high (top ~2.5% of days)
    # Z-score of -2 = unusually low
    df = (
        df
        .withColumn(
            "hr_zscore",
            F.when(
                F.col("user_std_hr") > 0,
                F.round((F.col("avg_hr") - F.col("user_mean_hr")) / F.col("user_std_hr"), 2)
            ).otherwise(0.0)
        )
        .withColumn(
            "steps_zscore",
            F.when(
                F.col("user_std_steps") > 0,
                F.round(
                    (F.col("total_steps") - F.col("user_mean_steps")) / F.col("user_std_steps"), 2
                )
            ).otherwise(0.0)
        )
    )

    # ── Rolling features ───────────────────────────────────────
    print("  Calculating rolling averages...")

    # Rolling window: for each user, look at the 3 rows before this one
    # ordered by date. This gives us a 3-day trailing average.
    # rowsBetween(-2, 0) means: current row and 2 rows before it = 3 rows
    rolling_window = (
        Window.partitionBy("user_id")
        .orderBy("date")
        .rowsBetween(-2, 0)  # 3-day window: 2 days ago, yesterday, today
    )

    df = df.withColumn(
        "hr_rolling_3d_avg",
        F.round(F.avg("avg_hr").over(rolling_window), 1)
    )

    # ── Select final feature columns ──────────────────────────
    # Drop the intermediate columns (user_mean_hr, user_std_hr, etc.)
    # and keep only what the ML model needs
    feature_columns = [
        # Identifiers (not used as ML features, but needed for tracking)
        "user_id", "date",

        # Original Gold metrics
        "avg_hr", "min_hr", "max_hr", "stddev_hr",
        "anomaly_count", "total_steps", "total_calories",
        "sleep_score", "sleep_minutes", "deep_sleep_pct",

        # Engineered features
        "hr_range", "rest_to_active_ratio", "is_weekend",
        "hr_zscore", "steps_zscore", "hr_rolling_3d_avg",
    ]

    df = df.select(feature_columns)

    return df


def main():
    """Build and save feature table."""
    print("=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)

    spark = get_spark()
    features = build_features(spark)

    output_path = str(FEATURES_DIR / "daily_features")
    features.write.format("delta").mode("overwrite").save(output_path)

    count = features.count()
    print(f"\n  → {count:,} rows → {output_path}")

    # Show a sample
    print("\n" + "=" * 60)
    print("SAMPLE: Feature Table (first 5 rows)")
    print("=" * 60)
    features.select(
        "user_id", "date", "avg_hr", "hr_zscore",
        "steps_zscore", "hr_range", "hr_rolling_3d_avg", "anomaly_count"
    ).show(5, truncate=False)

    print("FEATURE ENGINEERING COMPLETE")
    spark.stop()


if __name__ == "__main__":
    main()
