"""
Alert Service — Log and store anomaly alerts

In a production system, this would:
- Send push notifications to the user's phone
- Page an on-call doctor/nurse
- Write to a database for historical tracking
- Trigger an escalation workflow

For our portfolio project, it:
- Prints formatted alerts to the console
- Writes alerts to a JSON log file for the dashboard to read

This script can run standalone (reading from a Kafka alerts topic)
or be imported and called from the streaming consumer.
"""

import json
from datetime import datetime
from pathlib import Path

# ── Config ─────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ALERTS_DIR = PROJECT_ROOT / "data" / "alerts"
ALERTS_FILE = ALERTS_DIR / "alert_history.jsonl"


def init_alerts():
    """Create alerts directory if it doesn't exist."""
    ALERTS_DIR.mkdir(parents=True, exist_ok=True)


def format_alert(alert: dict) -> str:
    """
    Format an alert for console display.

    Different alert types get different urgency levels:
    - HIGH_HR / LOW_HR: CRITICAL (potential cardiac event)
    - VOLATILE_HR: WARNING (sensor issue or arrhythmia)
    - ANOMALY_BURST: WARNING (multiple anomalies detected)
    """
    alert_type = alert.get("alert_type", "UNKNOWN")
    user_id = alert.get("user_id", "unknown")
    avg_hr = alert.get("avg_hr", 0)
    window_start = alert.get("window_start", "")
    window_end = alert.get("window_end", "")

    if alert_type in ("HIGH_HR", "LOW_HR"):
        level = "CRITICAL"
    elif alert_type in ("VOLATILE_HR", "ANOMALY_BURST"):
        level = "WARNING"
    else:
        level = "INFO"

    return (
        f"[{level}] {alert_type} | "
        f"User: {user_id} | "
        f"Avg HR: {avg_hr:.1f} bpm | "
        f"Window: {window_start} to {window_end}"
    )


def log_alert(alert: dict):
    """
    Log an alert to console and append to the alert history file.

    We use JSONL format (JSON Lines) — one JSON object per line.
    This is better than a regular JSON array because:
    - You can append without reading the whole file
    - Each line is independently parseable
    - Easy to read with pandas: pd.read_json(file, lines=True)
    """
    init_alerts()

    # Add metadata
    alert["logged_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Print to console
    formatted = format_alert(alert)
    print(formatted)

    # Append to JSONL file
    with open(ALERTS_FILE, "a") as f:
        f.write(json.dumps(alert) + "\n")


def process_streaming_batch(batch_df, batch_id):
    """
    Process a micro-batch of alerts from Spark Structured Streaming.

    This function is designed to be used with foreachBatch():
        query = alerts.writeStream.foreachBatch(process_streaming_batch).start()

    foreachBatch gives us a regular DataFrame (not streaming),
    so we can use normal Spark/pandas operations on it.

    Parameters:
    - batch_df: a regular Spark DataFrame containing this batch's alerts
    - batch_id: sequential ID of this micro-batch
    """
    if batch_df.count() == 0:
        return

    # Filter to only non-normal alerts
    alerts_only = batch_df.filter(batch_df.alert_type != "NORMAL")

    if alerts_only.count() == 0:
        return

    print(f"\n--- Alert Batch #{batch_id} ---")

    # Convert to pandas for easy iteration
    pdf = alerts_only.toPandas()

    for _, row in pdf.iterrows():
        alert = row.to_dict()
        # Convert any non-serializable types to strings
        for key, value in alert.items():
            if not isinstance(value, (str, int, float, bool, type(None))):
                alert[key] = str(value)
        log_alert(alert)

    print(f"--- {len(pdf)} alerts logged ---\n")


def main():
    """Print any existing alert history."""
    print("=" * 60)
    print("ALERT SERVICE — History")
    print("=" * 60)

    if ALERTS_FILE.exists():
        with open(ALERTS_FILE, "r") as f:
            lines = f.readlines()
        print(f"\n  {len(lines)} alerts in history:\n")
        for line in lines[-10:]:  # Show last 10
            alert = json.loads(line)
            print(f"  {format_alert(alert)}")
        if len(lines) > 10:
            print(f"\n  ... and {len(lines) - 10} more")
    else:
        print("\n  No alerts yet. Run the streaming pipeline to generate alerts.")


if __name__ == "__main__":
    main()
