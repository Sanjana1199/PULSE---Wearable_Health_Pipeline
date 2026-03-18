# Project 2: Wearable Health Monitoring Pipeline

## Context
Sanjana wants a second portfolio project focused on **preventive healthcare with wearable data**, showcasing the skills from her Citibank experience: PySpark, Python, anomaly detection, data pipelines, and ML. The project combines batch processing, real-time streaming simulation, and ML anomaly detection — three things that existing portfolio projects rarely do together. This will be highly relevant for WHOOP and similar health-tech companies.

## Project Name
**`wearable-health-pipeline`** — "Preventive Health Analytics: Wearable Data Monitoring Pipeline"

## Location
`~/Desktop/Portfolio Projects/Project2-Wearable-Health-Pipeline/`

---

## Dataset
**FitBit Fitness Tracker Data** (Kaggle — CC0 Public Domain)
- https://www.kaggle.com/datasets/arashnic/fitbit
- 33 users, 31 days, ~940K rows across 18 CSV files
- Heart rate at **per-second** granularity (perfect for streaming simulation)
- Also includes: steps (minute-level), sleep logs, calories, activity intensity, METs
- We'll supplement with a **custom synthetic data generator** to scale up for PySpark demos and inject labeled anomalies

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA SOURCES                                 │
│  [Fitbit Kaggle CSVs]    [Synthetic Wearable Generator]            │
└────────────┬──────────────────────┬─────────────────────────────────┘
             │                      │
             v                      v
┌────────────────────┐   ┌─────────────────────┐
│   BATCH LAYER      │   │  STREAMING LAYER     │
│   (Airflow + Spark)│   │  (Kafka + Spark SS)  │
│                    │   │                       │
│ Ingest CSVs        │   │ Kafka Producer        │
│ PySpark ETL        │   │  → raw.heartrate      │
│ Delta Lake:        │   │  → raw.vitals         │
│  Bronze → Silver   │   │                       │
│  → Gold            │   │ Spark Structured      │
│                    │   │ Streaming consumer     │
│ Data Quality       │   │  → Sliding window     │
│  (Great Expect.)   │   │    feature extraction │
│                    │   │  → ML anomaly scoring  │
│ Feature Eng.       │   │  → Alert if anomaly   │
└────────┬───────────┘   └──────────┬────────────┘
         │                          │
         v                          v
┌─────────────────────────────────────────────────┐
│                 ML LAYER                         │
│  Training: Isolation Forest + Statistical        │
│  Tracking: MLflow experiments                    │
│  Features: HR stats, HRV, sleep quality score    │
│  Retraining: Airflow scheduled                   │
└────────────────────┬────────────────────────────┘
                     │
                     v
┌─────────────────────────────────────────────────┐
│              SERVING / VISUALIZATION             │
│  Streamlit Dashboard:                            │
│   • Real-time heart rate with anomaly highlights │
│   • Daily health summary (sleep, steps, HR)      │
│   • Anomaly timeline & alert history             │
│   • User comparison analytics                    │
└─────────────────────────────────────────────────┘
```

---

## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Language | Python 3.11 | Core skill |
| Batch Processing | PySpark 3.x | Citibank skill, scalable |
| Storage | Delta Lake (local) | Medallion architecture |
| Streaming | Kafka + Spark Structured Streaming | Real-time simulation |
| Orchestration | Apache Airflow 2.x | Industry standard |
| ML | scikit-learn (Isolation Forest) + MLflow | Anomaly detection + tracking |
| Data Quality | Great Expectations | Production-grade validation |
| Dashboard | Streamlit + Plotly | Interactive viz |
| Infrastructure | Docker Compose | One-command setup |
| CI/CD | GitHub Actions | Automated testing |

---

## File Structure

```
Project2-Wearable-Health-Pipeline/
├── README.md
├── docker-compose.yml                 ← Full stack (Kafka, Spark, Airflow, Streamlit)
├── requirements.txt
├── .github/
│   └── workflows/
│       └── ci.yml                     ← Lint + test on push
├── data/
│   ├── raw/                           ← Fitbit Kaggle CSVs (gitignored)
│   ├── download_data.py               ← Script to download from Kaggle API
│   └── synthetic/
│       └── generator.py               ← Realistic wearable data generator
├── src/
│   ├── batch/
│   │   ├── ingest_fitbit.py           ← Load raw CSVs into Delta Bronze
│   │   ├── transform_silver.py        ← Clean, validate, standardize
│   │   ├── transform_gold.py          ← Aggregate daily/hourly metrics
│   │   └── feature_engineering.py     ← ML-ready features (HRV, rolling stats)
│   ├── streaming/
│   │   ├── kafka_producer.py          ← Simulate real-time HR stream from data
│   │   ├── spark_streaming.py         ← Consume, compute features, score anomalies
│   │   └── alert_service.py           ← Send alerts on detected anomalies
│   ├── ml/
│   │   ├── train_model.py             ← Train Isolation Forest on batch features
│   │   ├── evaluate_model.py          ← Evaluation metrics & plots
│   │   └── predict.py                 ← Load model, score new data
│   └── quality/
│       └── expectations.py            ← Great Expectations suite definitions
├── dags/
│   └── wearable_pipeline_dag.py       ← Airflow DAG: ingest → transform → train
├── dashboard/
│   └── app.py                         ← Streamlit dashboard
├── tests/
│   ├── test_transforms.py
│   ├── test_features.py
│   └── test_model.py
├── notebooks/
│   └── exploration.ipynb              ← EDA notebook (optional, for README screenshots)
└── KNOWLEDGE_GUIDE.md                 ← Architecture decisions & data dictionary
```

---

## Build Steps (in order)

### Phase 1: Foundation (data + batch pipeline)
1. **Create project folder** and initialize git repo
2. **Download Fitbit dataset** from Kaggle → `data/raw/`
3. **Build synthetic data generator** (`data/synthetic/generator.py`)
   - Generate realistic heart rate data with circadian rhythm patterns
   - Inject labeled anomalies (tachycardia, bradycardia, irregular patterns)
   - Generate sleep, steps, calories data
4. **Build PySpark batch pipeline** (`src/batch/`)
   - `ingest_fitbit.py`: Read CSVs → write Delta Lake Bronze tables
   - `transform_silver.py`: Clean nulls, standardize timestamps, validate ranges, deduplicate
   - `transform_gold.py`: Daily/hourly aggregations, user-level summaries
   - `feature_engineering.py`: Rolling HR stats, HRV approximation, sleep quality scores
5. **Add Great Expectations** data quality checks at Bronze→Silver boundary

### Phase 2: ML anomaly detection
6. **Train anomaly detection model** (`src/ml/train_model.py`)
   - Isolation Forest on heart rate features (mean, std, min, max, rolling windows)
   - Track experiments with MLflow (parameters, metrics, model artifacts)
7. **Evaluate model** (`src/ml/evaluate_model.py`)
   - Precision, recall on injected synthetic anomalies
   - Generate evaluation plots
8. **Write prediction module** (`src/ml/predict.py`)
   - Load trained model from MLflow registry
   - Score new batches or streaming windows

### Phase 3: Streaming pipeline
9. **Set up Kafka** via Docker Compose (Zookeeper + Kafka broker)
10. **Build Kafka producer** (`src/streaming/kafka_producer.py`)
    - Replay Fitbit heart rate data as simulated real-time stream
    - Also stream from synthetic generator with anomaly injection
11. **Build Spark Structured Streaming consumer** (`src/streaming/spark_streaming.py`)
    - Consume from Kafka topic
    - Compute sliding window features (5-min rolling HR avg, std)
    - Score with trained ML model in real-time
    - Write anomalies to alert topic / PostgreSQL
12. **Build alert service** (`src/streaming/alert_service.py`)
    - Console logging + write to alert history table

### Phase 4: Orchestration + Dashboard
13. **Build Airflow DAG** (`dags/wearable_pipeline_dag.py`)
    - Task 1: Ingest new data
    - Task 2: Run Silver transforms
    - Task 3: Run Gold aggregations
    - Task 4: Retrain ML model (weekly schedule)
    - Task 5: Run data quality checks
14. **Build Streamlit dashboard** (`dashboard/app.py`)
    - Page 1: Real-time heart rate monitor with anomaly highlights
    - Page 2: Daily health summary (sleep quality, step trends, HR zones)
    - Page 3: Anomaly timeline with alert history
    - Page 4: User comparison analytics

### Phase 5: Infrastructure + Polish
15. **Docker Compose** for full stack (Kafka, Spark, Airflow, Streamlit)
16. **GitHub Actions CI** (lint, unit tests)
17. **Write README.md** with architecture diagram, setup instructions, screenshots
18. **Write KNOWLEDGE_GUIDE.md** with data dictionary and design decisions
19. **Push to GitHub** as `Sanjana1199/wearable-health-pipeline`
20. **Add to portfolio website** as a new project card

---

## Key Differentiators (vs. existing GitHub projects)
1. **Full pipeline**: batch + streaming + ML in one project (nobody does all three well)
2. **Realistic data simulator**: circadian rhythms, exercise patterns, labeled anomalies
3. **Medallion architecture**: proper Bronze→Silver→Gold with Delta Lake
4. **ML lifecycle**: MLflow tracking, not just a one-off notebook
5. **Data quality gates**: Great Expectations at each layer
6. **Containerized**: `docker-compose up` runs everything
7. **Professional docs**: architecture diagrams, data dictionary, knowledge guide

## Verification
- Run batch pipeline end-to-end: raw CSVs → Bronze → Silver → Gold → features
- Train ML model successfully with MLflow tracking
- Start Kafka + streaming pipeline, verify anomaly detection in real-time
- Open Streamlit dashboard, verify all pages render with data
- Run `pytest tests/` — all tests pass
- Run `docker-compose up` — full stack starts cleanly
- Push to GitHub, verify README renders properly
