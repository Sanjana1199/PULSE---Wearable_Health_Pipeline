"""
Realistic Wearable Health Data Generator

Generates synthetic heart rate, sleep, steps, and calories data
with circadian rhythm patterns and injectable anomalies.
Designed to simulate Fitbit-style wearable sensor output.
"""

import os
import random
import math
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

# Seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

OUTPUT_DIR = Path(__file__).parent.parent / "raw"


def _circadian_hr(hour: float, base_hr: float = 70.0) -> float:
    """Model circadian heart rate rhythm — lowest at ~4am, highest at ~2pm."""
    return base_hr + 8 * math.sin((hour - 4) * math.pi / 12)


def _activity_hr_boost(hour: int) -> float:
    """Simulate exercise spikes during typical workout hours (6-8am, 5-7pm)."""
    if 6 <= hour <= 8 or 17 <= hour <= 19:
        if random.random() < 0.3:  # 30% chance of workout
            return random.uniform(30, 60)
    return 0.0


def generate_heart_rate(
    user_id: str,
    start_date: datetime,
    days: int = 31,
    sample_interval_sec: int = 15,
    anomaly_rate: float = 0.02,
) -> list[dict]:
    """
    Generate per-second heart rate data with circadian rhythm.

    Anomalies injected:
    - Tachycardia: HR > 150 at rest
    - Bradycardia: HR < 45
    - Irregular spikes: sudden HR jumps
    """
    records = []
    base_hr = random.uniform(62, 78)  # individual baseline

    for day in range(days):
        current_date = start_date + timedelta(days=day)

        for sec in range(0, 86400, sample_interval_sec):
            hour = sec / 3600
            timestamp = current_date + timedelta(seconds=sec)

            # Base circadian rhythm + noise
            hr = _circadian_hr(hour, base_hr)
            hr += _activity_hr_boost(int(hour))
            hr += np.random.normal(0, 3)  # natural variability

            # Inject anomalies
            is_anomaly = False
            if random.random() < anomaly_rate:
                anomaly_type = random.choice(["tachycardia", "bradycardia", "spike"])
                is_anomaly = True
                if anomaly_type == "tachycardia":
                    hr = random.uniform(150, 190)
                elif anomaly_type == "bradycardia":
                    hr = random.uniform(30, 44)
                else:  # spike
                    hr += random.uniform(50, 80)

            hr = max(30, min(220, hr))  # physiological bounds

            records.append({
                "user_id": user_id,
                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "heart_rate": round(hr, 1),
                "is_anomaly": int(is_anomaly),
            })

    return records


def generate_sleep(
    user_id: str,
    start_date: datetime,
    days: int = 31,
) -> list[dict]:
    """
    Generate nightly sleep records with stages.

    Sleep stages: deep, light, rem, awake
    Realistic proportions: ~20% deep, ~50% light, ~20% REM, ~10% awake
    """
    records = []

    for day in range(days):
        current_date = start_date + timedelta(days=day)

        # Sleep onset between 10pm-12am, duration 5.5-9 hours
        onset_hour = random.uniform(22, 24)
        duration_hours = random.gauss(7.2, 0.8)
        duration_hours = max(5.0, min(9.5, duration_hours))
        duration_min = int(duration_hours * 60)

        # Stage proportions with noise
        deep_pct = max(0.10, random.gauss(0.20, 0.05))
        rem_pct = max(0.10, random.gauss(0.20, 0.04))
        awake_pct = max(0.03, random.gauss(0.10, 0.03))
        light_pct = 1.0 - deep_pct - rem_pct - awake_pct

        records.append({
            "user_id": user_id,
            "date": current_date.strftime("%Y-%m-%d"),
            "sleep_onset": f"{int(onset_hour)}:{random.randint(0,59):02d}",
            "total_minutes": duration_min,
            "deep_minutes": round(duration_min * deep_pct),
            "light_minutes": round(duration_min * light_pct),
            "rem_minutes": round(duration_min * rem_pct),
            "awake_minutes": round(duration_min * awake_pct),
            "sleep_score": round(
                min(100, max(40, 50 + duration_hours * 5 + deep_pct * 40 + random.gauss(0, 5)))
            ),
        })

    return records


def generate_steps(
    user_id: str,
    start_date: datetime,
    days: int = 31,
    interval_min: int = 60,
) -> list[dict]:
    """
    Generate hourly step counts with realistic daily patterns.

    Patterns: low at night, spikes during commute/exercise hours.
    """
    records = []

    for day in range(days):
        current_date = start_date + timedelta(days=day)
        is_weekend = current_date.weekday() >= 5
        daily_target = random.gauss(8500 if not is_weekend else 6000, 2000)
        daily_target = max(2000, daily_target)

        for hour in range(24):
            timestamp = current_date + timedelta(hours=hour)

            # Hourly distribution weights
            if 0 <= hour <= 5:
                weight = 0.01
            elif 6 <= hour <= 8:
                weight = 0.08 if not is_weekend else 0.03
            elif 9 <= hour <= 11:
                weight = 0.06
            elif 12 <= hour <= 13:
                weight = 0.08
            elif 14 <= hour <= 16:
                weight = 0.05
            elif 17 <= hour <= 19:
                weight = 0.10
            elif 20 <= hour <= 22:
                weight = 0.04
            else:
                weight = 0.02

            steps = int(daily_target * weight * random.uniform(0.5, 1.5))
            steps = max(0, steps)

            records.append({
                "user_id": user_id,
                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "steps": steps,
            })

    return records


def generate_calories(
    user_id: str,
    start_date: datetime,
    days: int = 31,
) -> list[dict]:
    """Generate daily calorie burn estimates based on activity level."""
    records = []
    bmr = random.uniform(1400, 1900)  # basal metabolic rate

    for day in range(days):
        current_date = start_date + timedelta(days=day)
        activity_multiplier = random.uniform(1.2, 1.8)
        total_calories = round(bmr * activity_multiplier + random.gauss(0, 100))

        records.append({
            "user_id": user_id,
            "date": current_date.strftime("%Y-%m-%d"),
            "calories_burned": max(1200, total_calories),
            "bmr": round(bmr),
            "active_calories": max(0, total_calories - round(bmr)),
        })

    return records


def _write_csv(records: list[dict], filename: str) -> Path:
    """Write records to CSV in the raw data directory."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    filepath = OUTPUT_DIR / filename
    if not records:
        return filepath

    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    return filepath


def generate_all(
    num_users: int = 10,
    days: int = 31,
    start_date: datetime = datetime(2024, 3, 1),
    hr_interval_sec: int = 15,
    anomaly_rate: float = 0.02,
) -> dict[str, Path]:
    """
    Generate complete synthetic wearable dataset for multiple users.

    Returns dict of {data_type: filepath}.
    """
    all_hr = []
    all_sleep = []
    all_steps = []
    all_calories = []

    for i in range(num_users):
        user_id = f"user_{i+1:03d}"
        print(f"Generating data for {user_id}...")

        all_hr.extend(
            generate_heart_rate(user_id, start_date, days, hr_interval_sec, anomaly_rate)
        )
        all_sleep.extend(generate_sleep(user_id, start_date, days))
        all_steps.extend(generate_steps(user_id, start_date, days))
        all_calories.extend(generate_calories(user_id, start_date, days))

    files = {
        "heart_rate": _write_csv(all_hr, "heart_rate.csv"),
        "sleep": _write_csv(all_sleep, "sleep.csv"),
        "steps": _write_csv(all_steps, "steps.csv"),
        "calories": _write_csv(all_calories, "calories.csv"),
    }

    for data_type, path in files.items():
        print(f"  {data_type}: {path}")

    return files


if __name__ == "__main__":
    print("Generating synthetic wearable health data...")
    print(f"Output directory: {OUTPUT_DIR}\n")

    files = generate_all(
        num_users=10,
        days=31,
        hr_interval_sec=15,
        anomaly_rate=0.02,
    )

    # Print summary stats
    for data_type, path in files.items():
        with open(path) as f:
            row_count = sum(1 for _ in f) - 1  # minus header
        print(f"\n{data_type}: {row_count:,} rows")
