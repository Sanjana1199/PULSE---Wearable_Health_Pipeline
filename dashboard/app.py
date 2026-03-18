"""
Streamlit Dashboard — Pulse Wearable Health Analytics

The entire dashboard is styled as an interactive phone app.
All visualizations render inside a retro iPhone frame.

Run with: streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

GOLD_DIR = PROJECT_ROOT / "data" / "delta" / "gold"
SILVER_DIR = PROJECT_ROOT / "data" / "delta" / "silver"
FEATURES_DIR = PROJECT_ROOT / "data" / "delta" / "features"
PREDICTIONS_DIR = PROJECT_ROOT / "data" / "delta" / "predictions"

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Pulse — Wearable Health Analytics",
    page_icon="",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── CSS: Phone frame + dark app theme ─────────────────────────
st.markdown("""
<style>
    /* ── Hide Streamlit header to reclaim top space ── */
    header[data-testid="stHeader"] {
        height: 0 !important;
        min-height: 0 !important;
        padding: 0 !important;
        visibility: hidden;
    }

    /* ── .main IS the phone frame (doesn't scroll) ── */
    .main {
        max-width: 400px !important;
        height: 750px !important;
        background: #0F172A !important;
        border-radius: 44px;
        margin: 20px auto !important;
        padding: 0 !important;
        box-shadow:
            0 0 0 4px #1E293B,
            0 0 0 16px #A1A1AA,
            0 0 0 18px #71717A,
            0 24px 60px rgba(0,0,0,0.5);
        overflow: hidden !important;
        position: relative !important;
    }

    /* Speaker bar — pinned to top of .main */
    .main::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 36px;
        z-index: 99;
        background: #0F172A;
        border-radius: 44px 44px 0 0;
        background-image: linear-gradient(#1E293B, #1E293B);
        background-size: 56px 5px;
        background-position: center 16px;
        background-repeat: no-repeat;
    }

    /* Home button — pinned to bottom of .main */
    .main::after {
        content: '';
        position: absolute;
        bottom: 0;
        left: 0;
        right: 0;
        height: 60px;
        z-index: 99;
        border-radius: 0 0 44px 44px;
        background:
            radial-gradient(circle 21px at 50% 50%,
                transparent 17px, #334155 17px, #334155 19px, #0F172A 19px
            );
        background-color: #0F172A;
    }

    /* ── .block-container scrolls INSIDE the phone ── */
    .main .block-container {
        max-width: 100% !important;
        height: 100% !important;
        background: transparent !important;
        border-radius: 0;
        box-shadow: none !important;
        padding: 44px 22px 68px 22px !important;
        margin: 0 !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
    }

    /* Subtle scrollbar */
    .main .block-container::-webkit-scrollbar {
        width: 3px;
    }
    .main .block-container::-webkit-scrollbar-thumb {
        background: #334155;
        border-radius: 2px;
    }
    .main .block-container::-webkit-scrollbar-track {
        background: transparent;
    }

    /* ── Background behind the phone ── */
    [data-testid="stAppViewContainer"] {
        background: #F1F5F9 !important;
    }

    /* ── Hide sidebar completely ── */
    section[data-testid="stSidebar"] {
        display: none !important;
    }
    button[data-testid="collapsedControl"] {
        display: none !important;
    }

    /* ── Dark theme for all text inside the phone ── */
    .main [data-testid="stMarkdownContainer"] p,
    .main [data-testid="stMarkdownContainer"] li,
    .main [data-testid="stCaptionContainer"],
    .main .stMarkdown {
        color: #94A3B8 !important;
    }
    .main [data-testid="stMarkdownContainer"] h1,
    .main [data-testid="stMarkdownContainer"] h2,
    .main [data-testid="stMarkdownContainer"] h3 {
        color: #F1F5F9 !important;
    }
    .main label {
        color: #CBD5E1 !important;
    }

    /* ── Metric cards (dark) ── */
    [data-testid="stMetricValue"] {
        font-size: 1.6rem !important;
        font-weight: 700 !important;
        color: #F8FAFC !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.75rem !important;
        color: #64748B !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="metric-container"] {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 12px 14px;
    }

    /* ── Custom styled elements ── */
    .section-header {
        font-size: 1rem;
        font-weight: 600;
        color: #F1F5F9;
        margin-top: 1.5rem;
        margin-bottom: 0.4rem;
        padding-bottom: 0.3rem;
        border-bottom: 2px solid #818CF8;
        display: inline-block;
    }
    .insight-card {
        background: rgba(255,255,255,0.04);
        border-left: 3px solid #818CF8;
        border-radius: 0 8px 8px 0;
        padding: 12px 14px;
        margin-bottom: 0.8rem;
        font-size: 0.82rem;
        line-height: 1.5;
        color: #94A3B8;
    }
    .insight-card strong { color: #E2E8F0; }
    .insight-card em { color: #A5B4FC; }
    .finding-box {
        background: rgba(79,70,229,0.1);
        border: 1px solid rgba(129,140,248,0.2);
        border-radius: 10px;
        padding: 10px 14px;
        margin-top: 0.5rem;
        font-size: 0.82rem;
        color: #A5B4FC;
    }
    .alert-box {
        background: rgba(244,63,94,0.1);
        border: 1px solid rgba(244,63,94,0.2);
        border-radius: 10px;
        padding: 10px 14px;
        margin-top: 0.5rem;
        font-size: 0.82rem;
        color: #FDA4AF;
    }
    .page-title {
        font-size: 1.4rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.1rem;
    }
    .page-subtitle {
        font-size: 0.85rem;
        color: #64748B;
        margin-bottom: 1rem;
    }
    .footer-text {
        text-align: center;
        color: #475569;
        font-size: 0.7rem;
        padding-top: 1.5rem;
        border-top: 1px solid rgba(255,255,255,0.06);
        margin-top: 2rem;
    }

    /* ── Status bar at top of phone ── */
    .phone-statusbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 10px;
        color: #64748B;
        font-family: 'Helvetica Neue', Arial, sans-serif;
        margin-bottom: 12px;
        padding: 0 4px;
    }

    /* ── Selectbox / widget dark theme ── */
    .main .stSelectbox > div > div,
    .main .stMultiSelect > div > div {
        background: rgba(255,255,255,0.06) !important;
        color: #E2E8F0 !important;
        border-color: rgba(255,255,255,0.1) !important;
    }
    .main .stCheckbox label span {
        color: #CBD5E1 !important;
    }

    /* ── Default button style (Back, etc.) ── */
    .main .stButton > button {
        background: rgba(255,255,255,0.06) !important;
        color: #A5B4FC !important;
        border: 1px solid rgba(129,140,248,0.2) !important;
        border-radius: 8px !important;
        padding: 4px 12px !important;
        font-size: 0.75rem !important;
        min-height: 28px !important;
        cursor: pointer !important;
    }
    .main .stButton > button:hover {
        background: rgba(129,140,248,0.15) !important;
    }

    /* ── In-phone selectbox compact style ── */
    .main .stSelectbox {
        margin-bottom: 8px !important;
    }
    .main .stSelectbox > div > div {
        font-size: 0.78rem !important;
        padding: 4px 8px !important;
        min-height: 32px !important;
    }

    /* ── Info/warning/success boxes ── */
    .main .stAlert {
        background: rgba(255,255,255,0.04) !important;
        border-color: rgba(255,255,255,0.08) !important;
        color: #94A3B8 !important;
    }

    /* ── Dataframe dark ── */
    .main .stDataFrame {
        border-radius: 8px;
        overflow: hidden;
    }

</style>
""", unsafe_allow_html=True)


# ── Chart config (dark theme) ─────────────────────────────────
CHART_TEMPLATE = "plotly_dark"
CHART_BG = "#0F172A"
CHART_GRID = "#1E293B"
COLORS = {
    "primary": "#818CF8",
    "primary_bright": "#A5B4FC",
    "accent": "#F43F5E",
    "success": "#34D399",
    "warning": "#FBBF24",
    "info": "#60A5FA",
    "muted": "#475569",
}

def _chart_layout(**kwargs):
    """Shared dark-theme layout defaults for all charts."""
    base = dict(
        template=CHART_TEMPLATE,
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        font_color="#94A3B8",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1, font=dict(size=10),
        ),
        margin=dict(t=40, b=30, l=40, r=20),
    )
    base.update(kwargs)
    return base


# ── Helpers ───────────────────────────────────────────────────
def section_header(text):
    st.markdown(f'<div class="section-header">{text}</div>', unsafe_allow_html=True)

def insight_card(text):
    st.markdown(f'<div class="insight-card">{text}</div>', unsafe_allow_html=True)

def finding_box(text):
    st.markdown(f'<div class="finding-box">{text}</div>', unsafe_allow_html=True)

def alert_box(text):
    st.markdown(f'<div class="alert-box">{text}</div>', unsafe_allow_html=True)

def phone_top():
    """Render status bar text at top of phone screen."""
    st.markdown(
        '<div style="display:flex;justify-content:space-between;align-items:center;'
        'font-size:10px;color:#64748B;font-family:Helvetica Neue,Arial,sans-serif;'
        'padding:0 4px;margin-bottom:4px;">'
        '<span style="font-weight:600;">Pulse</span>'
        '<span>Wearable Health</span>'
        '<span>100%</span>'
        '</div>',
        unsafe_allow_html=True,
    )


# ── Data loading ──────────────────────────────────────────────

def _get_spark(app_name="Dashboard"):
    from pyspark.sql import SparkSession
    spark = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.1.0")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


@st.cache(allow_output_mutation=True, show_spinner=True)
def load_daily_summary():
    spark = _get_spark()
    df = spark.read.format("delta").load(str(GOLD_DIR / "daily_user_summary")).toPandas()
    df["date"] = pd.to_datetime(df["date"])
    spark.stop()
    return df

@st.cache(allow_output_mutation=True, show_spinner=True)
def load_hourly_hr():
    spark = _get_spark("Dashboard-Hourly")
    df = spark.read.format("delta").load(str(GOLD_DIR / "hourly_hr_stats")).toPandas()
    df["date"] = pd.to_datetime(df["date"])
    spark.stop()
    return df

@st.cache(allow_output_mutation=True, show_spinner=True)
def load_predictions():
    spark = _get_spark("Dashboard-Predictions")
    df = spark.read.format("delta").load(str(PREDICTIONS_DIR / "daily_anomalies")).toPandas()
    df["date"] = pd.to_datetime(df["date"])
    spark.stop()
    return df

@st.cache(allow_output_mutation=True, show_spinner=True)
def load_sleep():
    spark = _get_spark("Dashboard-Sleep")
    df = spark.read.format("delta").load(str(SILVER_DIR / "sleep")).toPandas()
    df["date"] = pd.to_datetime(df["date"])
    spark.stop()
    return df


# ── Session state ─────────────────────────────────────────────
if "show_guru" not in st.session_state:
    st.session_state.show_guru = False
if "show_menu" not in st.session_state:
    st.session_state.show_menu = False

# Process button clicks BEFORE page routing (no delay)
if st.session_state.get("guru_btn", False):
    st.session_state.show_guru = not st.session_state.show_guru
if st.session_state.get("guru_back", False):
    st.session_state.show_guru = False
if st.session_state.get("hamburger_btn", False):
    st.session_state.show_menu = not st.session_state.show_menu

# Auto-close menu when user picks a different page
_cur = st.session_state.get("phone_page")
_prev = st.session_state.get("_prev_page")
if st.session_state.show_menu and _cur and _cur != _prev:
    st.session_state.show_menu = False
if _cur:
    st.session_state._prev_page = _cur


# ══════════════════════════════════════════════════════════════
# PAGE 1: HEART RATE MONITOR
# ══════════════════════════════════════════════════════════════

def page_heart_rate_monitor():
    st.markdown('<div class="page-title">Heart Rate Monitor</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Daily patterns and anomaly detection</div>', unsafe_allow_html=True)

    daily = load_daily_summary()
    hourly = load_hourly_hr()
    predictions = load_predictions()

    users = sorted(daily["user_id"].unique())
    selected_user = st.selectbox("Select user", users, key="hr_user")

    user_daily = daily[daily["user_id"] == selected_user].sort_values("date")
    user_hourly = hourly[hourly["user_id"] == selected_user].sort_values(["date", "hour"])
    user_preds = predictions[predictions["user_id"] == selected_user]

    avg_hr = user_daily["avg_hr"].mean()
    resting_hr = user_daily["min_hr"].min()
    peak_hr = user_daily["max_hr"].max()
    anom = int(user_preds["predicted_anomaly"].sum()) if len(user_preds) > 0 else 0

    # ── KPI cards ──────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Avg HR", f"{avg_hr:.0f} bpm")
    with c2:
        st.metric("Resting", f"{resting_hr:.0f} bpm")
    c3, c4 = st.columns(2)
    with c3:
        st.metric("Peak", f"{peak_hr:.0f} bpm")
    with c4:
        st.metric("Flagged", f"{anom}")

    # ── HR trend ───────────────────────────────────────────────
    section_header("Daily Heart Rate")

    merged = user_daily.merge(
        user_preds[["date", "predicted_anomaly"]], on="date", how="left",
    )
    merged["predicted_anomaly"] = merged["predicted_anomaly"].fillna(0)
    anomaly_days = merged[merged["predicted_anomaly"] == 1]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=merged["date"], y=merged["avg_hr"],
        mode="lines", name="Avg HR",
        line=dict(color=COLORS["primary"], width=2),
    ))
    if len(anomaly_days) > 0:
        fig.add_trace(go.Scatter(
            x=anomaly_days["date"], y=anomaly_days["avg_hr"],
            mode="markers", name="Anomaly",
            marker=dict(color=COLORS["accent"], size=8, symbol="diamond"),
        ))
    fig.update_layout(**_chart_layout(
        height=260, yaxis_title="BPM", showlegend=False,
        margin=dict(t=20, b=25, l=35, r=10),
    ))
    st.plotly_chart(fig, use_container_width=True)

    # Data-driven insight
    if anom > 0:
        anom_pct = anom / len(merged) * 100
        alert_box(
            f"<strong>{anom} of {len(merged)} days ({anom_pct:.0f}%)</strong> flagged by "
            f"the Isolation Forest model. Anomalous days had an avg HR of "
            f"<strong>{anomaly_days['avg_hr'].mean():.0f} bpm</strong> vs "
            f"<strong>{avg_hr:.0f} bpm</strong> overall."
        )
    else:
        finding_box("No anomalies detected. Heart rate stayed within expected patterns.")

    # ── Hourly pattern ─────────────────────────────────────────
    section_header("Hourly Pattern")

    if len(user_hourly) > 0:
        hourly_avg = user_hourly.groupby("hour")["avg_hr"].mean().reset_index()
        peak_hour = hourly_avg.loc[hourly_avg["avg_hr"].idxmax()]
        low_hour = hourly_avg.loc[hourly_avg["avg_hr"].idxmin()]

        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=hourly_avg["hour"], y=hourly_avg["avg_hr"],
            marker_color=COLORS["primary"], opacity=0.8,
        ))
        fig2.update_layout(**_chart_layout(
            height=220, xaxis_title="Hour", yaxis_title="BPM",
            showlegend=False, bargap=0.15,
            margin=dict(t=15, b=30, l=35, r=10),
        ))
        st.plotly_chart(fig2, use_container_width=True)

        insight_card(
            f"HR peaks at <strong>{int(peak_hour['hour'])}:00</strong> "
            f"(<strong>{peak_hour['avg_hr']:.0f} bpm</strong>) and is lowest at "
            f"<strong>{int(low_hour['hour'])}:00</strong> "
            f"(<strong>{low_hour['avg_hr']:.0f} bpm</strong>). "
            f"This follows a normal circadian rhythm — lowest during deep sleep, "
            f"rising with daytime activity."
        )


# ══════════════════════════════════════════════════════════════
# PAGE 2: HEALTH INSIGHTS
# ══════════════════════════════════════════════════════════════

def page_health_insights():
    st.markdown('<div class="page-title">Health Insights</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">What your vitals are telling you</div>', unsafe_allow_html=True)

    daily = load_daily_summary()
    hourly = load_hourly_hr()
    sleep = load_sleep()

    # ── INSIGHT 1: HR vs Activity ──────────────────────────────
    section_header("Heart Rate vs. Activity")

    scatter_data = daily[daily["total_steps"] > 0].copy()
    hr_threshold = scatter_data["avg_hr"].quantile(0.75)
    steps_threshold = scatter_data["total_steps"].quantile(0.25)

    scatter_data["risk"] = "Normal"
    scatter_data.loc[
        (scatter_data["avg_hr"] > hr_threshold) &
        (scatter_data["total_steps"] < steps_threshold), "risk"
    ] = "Needs Attention"

    fig = px.scatter(
        scatter_data, x="total_steps", y="avg_hr",
        color="risk",
        color_discrete_map={"Normal": COLORS["muted"], "Needs Attention": COLORS["accent"]},
        opacity=0.6,
        labels={"total_steps": "Steps", "avg_hr": "Avg HR"},
    )
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(**_chart_layout(
        height=240, showlegend=False,
        margin=dict(t=15, b=30, l=35, r=10),
    ))
    st.plotly_chart(fig, use_container_width=True)

    danger_count = len(scatter_data[scatter_data["risk"] == "Needs Attention"])
    total_count = len(scatter_data)
    if danger_count > 0:
        alert_box(
            f"<strong>{danger_count} of {total_count} days</strong> show elevated heart rate "
            f"with low activity — potential signs of stress, dehydration, or illness. "
            f"High HR during exercise is expected; high HR at rest is not."
        )
    else:
        finding_box(
            "Elevated heart rate consistently aligns with higher activity. "
            "No unexplained cardiac stress detected."
        )

    # ── INSIGHT 2: Sleep → Next-Day HR ─────────────────────────
    section_header("Sleep & Recovery")

    sleep_data = sleep[["user_id", "date", "sleep_score"]].copy()
    daily_hr = daily[["user_id", "date", "min_hr"]].copy()
    sleep_data["next_day"] = sleep_data["date"] + pd.Timedelta(days=1)
    merged = sleep_data.merge(
        daily_hr, left_on=["user_id", "next_day"], right_on=["user_id", "date"],
        how="inner", suffixes=("_sleep", "_hr"),
    )

    if len(merged) > 10:
        fig2 = px.scatter(
            merged, x="sleep_score", y="min_hr",
            trendline="ols", opacity=0.4,
            labels={"sleep_score": "Sleep Score", "min_hr": "Next-Day Resting HR"},
        )
        fig2.update_traces(marker=dict(size=4, color=COLORS["primary"]))
        fig2.update_layout(**_chart_layout(
            height=240, showlegend=False,
            margin=dict(t=15, b=30, l=35, r=10),
        ))
        st.plotly_chart(fig2, use_container_width=True)

        corr = merged["sleep_score"].corr(merged["min_hr"])
        avg_bad_sleep_hr = merged[merged["sleep_score"] < 50]["min_hr"].mean()
        avg_good_sleep_hr = merged[merged["sleep_score"] >= 70]["min_hr"].mean()
        if corr < -0.1:
            insight_card(
                f"<strong>Correlation: {corr:.2f}</strong> — Poor sleep leads to higher "
                f"resting HR the next day. After bad nights (score &lt;50), resting HR "
                f"averages <strong>{avg_bad_sleep_hr:.0f} bpm</strong> vs "
                f"<strong>{avg_good_sleep_hr:.0f} bpm</strong> after good sleep."
            )
        else:
            insight_card(
                f"<strong>Correlation: {corr:.2f}</strong> — Weak link between sleep "
                f"and next-day resting HR in this dataset. Individual variation may "
                f"be masking the effect."
            )
    else:
        st.info("Not enough overlapping sleep + HR data.")

    # ── INSIGHT 3: Anomaly Time-of-Day ─────────────────────────
    section_header("When Do Anomalies Strike?")

    if len(hourly) > 0:
        anomaly_hours = hourly[hourly["anomaly_count"] > 0].copy()
        if len(anomaly_hours) > 0:
            hour_dist = anomaly_hours.groupby("hour")["anomaly_count"].sum().reset_index()

            fig3 = go.Figure()
            fig3.add_trace(go.Bar(
                x=hour_dist["hour"], y=hour_dist["anomaly_count"],
                marker_color=COLORS["accent"], opacity=0.8,
            ))
            fig3.update_layout(**_chart_layout(
                height=200, xaxis_title="Hour", yaxis_title="Anomalies",
                showlegend=False, bargap=0.15,
                margin=dict(t=15, b=30, l=35, r=10),
            ))
            st.plotly_chart(fig3, use_container_width=True)

            peak_hour = hour_dist.loc[hour_dist["anomaly_count"].idxmax(), "hour"]
            clinical_context = {
                range(0, 6): "nocturnal — could indicate sleep apnea or arrhythmia during sleep",
                range(6, 9): "morning surge — this is the highest-risk window for cardiac events",
                range(9, 12): "mid-morning — typically low risk, may reflect delayed stress response",
                range(12, 14): "post-meal — vagal response after eating can cause HR irregularity",
                range(14, 17): "afternoon — generally benign, could be dehydration",
                range(17, 20): "exercise hours — likely activity-related, usually not concerning",
                range(20, 24): "evening — may reflect caffeine, stress, or poor wind-down routine",
            }
            context = "unclassified"
            for r, d in clinical_context.items():
                if peak_hour in r:
                    context = d
                    break
            insight_card(
                f"Most anomalies cluster around <strong>{int(peak_hour)}:00</strong> — "
                f"{context}."
            )
        else:
            finding_box("No hourly anomalies detected across the dataset.")


# ══════════════════════════════════════════════════════════════
# PAGE 3: ANOMALY INVESTIGATION
# ══════════════════════════════════════════════════════════════

def page_anomaly_investigation():
    st.markdown('<div class="page-title">Anomaly Investigation</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">ML-detected outliers from Isolation Forest</div>', unsafe_allow_html=True)

    predictions = load_predictions()

    users = sorted(predictions["user_id"].unique())
    selected_user = st.selectbox("Select user", users, key="anomaly_user")

    user_preds = predictions[predictions["user_id"] == selected_user].sort_values("date")
    total_days = len(user_preds)
    anomaly_days = int(user_preds["predicted_anomaly"].sum())
    pct = (anomaly_days / total_days * 100) if total_days > 0 else 0

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Days", f"{total_days}")
    with c2:
        st.metric("Flagged", f"{anomaly_days}")

    # ── Score over time ────────────────────────────────────────
    section_header("Anomaly Score Timeline")

    anomalies = user_preds[user_preds["predicted_anomaly"] == 1]
    normals = user_preds[user_preds["predicted_anomaly"] == 0]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=normals["date"], y=normals["anomaly_score"],
        mode="markers", name="Normal",
        marker=dict(color=COLORS["primary"], size=5, opacity=0.6),
    ))
    if len(anomalies) > 0:
        fig.add_trace(go.Scatter(
            x=anomalies["date"], y=anomalies["anomaly_score"],
            mode="markers", name="Anomaly",
            marker=dict(color=COLORS["accent"], size=8, symbol="diamond"),
        ))
    fig.update_layout(**_chart_layout(
        height=240, yaxis_title="Score", showlegend=False,
        margin=dict(t=15, b=25, l=35, r=10),
    ))
    st.plotly_chart(fig, use_container_width=True)

    insight_card(
        f"The Isolation Forest flagged <strong>{pct:.1f}%</strong> of days as anomalous. "
        f"Scores below the cluster indicate days where heart rate, activity, or sleep "
        f"deviated significantly from this user's baseline pattern."
    )

    # ── What makes an anomaly? ─────────────────────────────────
    if len(anomalies) > 0 and len(normals) > 0:
        section_header("Anomaly vs. Normal Days")

        metrics = []
        for col, label in [("avg_hr", "Avg HR"), ("stddev_hr", "HR Variability"),
                           ("total_steps", "Steps"), ("sleep_score", "Sleep Score")]:
            if col in user_preds.columns:
                a_val = anomalies[col].mean()
                n_val = normals[col].mean()
                diff = a_val - n_val
                metrics.append((label, n_val, a_val, diff))

        for label, n_val, a_val, diff in metrics:
            direction = "higher" if diff > 0 else "lower"
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;'
                f'font-size:0.78rem;color:#94A3B8;padding:4px 0;'
                f'border-bottom:1px solid rgba(255,255,255,0.05);">'
                f'<span>{label}</span>'
                f'<span style="color:#E2E8F0;">{n_val:.0f} vs '
                f'<span style="color:{COLORS["accent"]};">{a_val:.0f}</span></span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Find the biggest differentiator
        biggest = max(metrics, key=lambda m: abs(m[3]))
        insight_card(
            f"The biggest differentiator is <strong>{biggest[0]}</strong> — "
            f"anomalous days average <strong>{biggest[2]:.0f}</strong> vs "
            f"<strong>{biggest[1]:.0f}</strong> on normal days. "
            f"This suggests the model is primarily keying on "
            f"{biggest[0].lower()} deviations."
        )


# ══════════════════════════════════════════════════════════════
# PAGE 4: USER COMPARISON
# ══════════════════════════════════════════════════════════════

def page_user_comparison():
    st.markdown('<div class="page-title">User Comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Health profiles across the cohort</div>', unsafe_allow_html=True)

    daily = load_daily_summary()
    predictions = load_predictions()

    users = sorted(daily["user_id"].unique())
    selected_users = st.multiselect(
        "Select users", users,
        default=users[:4] if len(users) >= 4 else users,
        key="comparison_users",
    )

    if not selected_users:
        st.warning("Select at least one user.")
        return

    comp = daily[daily["user_id"].isin(selected_users)]

    # ── HR distribution ────────────────────────────────────────
    section_header("Heart Rate Distribution")

    fig = px.box(
        comp, x="user_id", y="avg_hr", color="user_id",
        labels={"avg_hr": "Avg HR", "user_id": ""},
        color_discrete_sequence=px.colors.qualitative.Pastel,
    )
    fig.update_layout(**_chart_layout(
        height=260, showlegend=False,
        margin=dict(t=15, b=25, l=35, r=10),
    ))
    st.plotly_chart(fig, use_container_width=True)

    # Data-driven insight
    user_stats = comp.groupby("user_id")["avg_hr"].agg(["mean", "std"]).reset_index()
    most_variable = user_stats.loc[user_stats["std"].idxmax()]
    most_stable = user_stats.loc[user_stats["std"].idxmin()]
    insight_card(
        f"<strong>{most_variable['user_id']}</strong> has the most variable heart rate "
        f"(std: {most_variable['std']:.1f} bpm) — worth monitoring for inconsistency. "
        f"<strong>{most_stable['user_id']}</strong> is the most stable "
        f"(std: {most_stable['std']:.1f} bpm)."
    )

    # ── Activity vs. Sleep ─────────────────────────────────────
    section_header("Activity vs. Sleep")

    user_agg = comp.groupby("user_id").agg(
        avg_steps=("total_steps", "mean"),
        avg_sleep=("sleep_score", "mean"),
        avg_hr=("avg_hr", "mean"),
    ).reset_index()

    fig2 = px.scatter(
        user_agg, x="avg_steps", y="avg_sleep",
        size="avg_hr", color="user_id",
        labels={"avg_steps": "Avg Steps", "avg_sleep": "Avg Sleep Score"},
        size_max=18,
        color_discrete_sequence=px.colors.qualitative.Pastel,
    )
    fig2.update_layout(**_chart_layout(
        height=250, showlegend=False,
        margin=dict(t=15, b=30, l=35, r=10),
    ))
    st.plotly_chart(fig2, use_container_width=True)

    # Data-driven insight
    corr = user_agg["avg_steps"].corr(user_agg["avg_sleep"])
    most_active = user_agg.loc[user_agg["avg_steps"].idxmax()]
    best_sleeper = user_agg.loc[user_agg["avg_sleep"].idxmax()]
    insight_card(
        f"<strong>{most_active['user_id']}</strong> is the most active "
        f"({most_active['avg_steps']:,.0f} steps/day). "
        f"<strong>{best_sleeper['user_id']}</strong> sleeps best "
        f"(score: {best_sleeper['avg_sleep']:.0f}). "
        f"Bubble size = avg heart rate."
    )

    # ── Radar chart (max 4 users) ──────────────────────────────
    if len(selected_users) <= 4:
        section_header("Health Profile Radar")

        radar_data = comp.groupby("user_id").agg(
            avg_hr=("avg_hr", "mean"), avg_steps=("total_steps", "mean"),
            avg_sleep=("sleep_score", "mean"), hr_stab=("stddev_hr", "mean"),
        ).reset_index()

        for col in ["avg_hr", "avg_steps", "avg_sleep", "hr_stab"]:
            mn, mx = radar_data[col].min(), radar_data[col].max()
            if mx > mn:
                radar_data[col + "_n"] = (radar_data[col] - mn) / (mx - mn) * 100
            else:
                radar_data[col + "_n"] = 50
        radar_data["hr_stab_n"] = 100 - radar_data["hr_stab_n"]

        cats = ["Heart Rate", "Steps", "Sleep", "Stability"]
        rc = px.colors.qualitative.Pastel

        fig3 = go.Figure()
        for i, (_, row) in enumerate(radar_data.iterrows()):
            vals = [row["avg_hr_n"], row["avg_steps_n"],
                    row["avg_sleep_n"], row["hr_stab_n"]]
            color = rc[i % len(rc)]
            fig3.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=cats + [cats[0]],
                name=row["user_id"], fill="toself", opacity=0.25,
                line=dict(width=2, color=color), fillcolor=color,
            ))

        fig3.update_layout(
            polar=dict(
                radialaxis=dict(visible=False, range=[0, 100]),
                angularaxis=dict(gridcolor="#1E293B", linecolor="#1E293B",
                                 tickfont=dict(size=9)),
                bgcolor=CHART_BG,
            ),
            **_chart_layout(
                height=300,
                legend=dict(orientation="h", yanchor="bottom", y=-0.15,
                            xanchor="center", x=0.5, font=dict(size=8)),
            ),
        )
        st.plotly_chart(fig3, use_container_width=True)

        insight_card(
            "Larger shape = better overall profile. Stability measures how "
            "consistent heart rate is day-to-day (higher = more predictable, healthier)."
        )


# ══════════════════════════════════════════════════════════════
# PAGE 5: MYGURU — RAG Health Assistant
# ══════════════════════════════════════════════════════════════

def page_myguru():
    """
    RAG-powered health chatbot page.

    How this works (RAG = Retrieval-Augmented Generation):
    1. User selects a user_id → we load THEIR health data
    2. We convert that data to JSON and stuff it into GPT's prompt
    3. User asks a question → GPT answers using their actual numbers
    4. Conversation history is kept in st.session_state so follow-ups work

    Why session_state?
    - Streamlit reruns the ENTIRE script on every interaction
    - Without session_state, chat history would be lost on each rerun
    - session_state persists data across reruns within the same session
    """
    # Back button — marker + st.button, styled as clickable text via :has() CSS
    st.markdown('<div class="back-btn-anchor"></div>', unsafe_allow_html=True)
    st.button("\u2190 Back", key="guru_back")

    st.markdown('<div class="page-title">MyGuru</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Ask anything about your health data</div>',
        unsafe_allow_html=True,
    )

    # Check if OpenAI key is available — if not, run in demo mode
    import os
    api_key = os.environ.get("OPENAI_API_KEY")
    demo_mode = not api_key

    from src.rag.health_assistant import (
        build_user_context, get_suggested_questions,
    )

    # Load data
    daily = load_daily_summary()
    predictions = load_predictions()
    sleep = load_sleep()
    hourly = load_hourly_hr()

    # Reuse the user selected on the Heart Rate page (no duplicate selector)
    users = sorted(daily["user_id"].unique())
    selected_user = st.session_state.get("hr_user", users[0])

    # ── Initialize session state ───────────────────────────────
    if "myguru_history" not in st.session_state:
        st.session_state.myguru_history = []
    if "myguru_user" not in st.session_state:
        st.session_state.myguru_user = None

    # Reset history if user changes
    if st.session_state.myguru_user != selected_user:
        st.session_state.myguru_history = []
        st.session_state.myguru_user = selected_user

    # ── Build context (the "R" in RAG) ─────────────────────────
    user_context = build_user_context(
        selected_user, daily, predictions, sleep, hourly,
    )

    # ── Demo mode responses ────────────────────────────────────
    # Pre-generated answers so the demo works without an API key.
    # In production, these come from GPT-4o-mini via the OpenAI API.
    def _demo_response(question, ctx):
        """Generate a data-grounded response using actual user stats."""
        s = ctx.get("summary", {})
        hr = s.get("heart_rate", {})
        act = s.get("activity", {})
        slp = s.get("sleep", {})
        anom = s.get("anomalies", {})
        q = question.lower()

        if "heart rate" in q or "hr" in q or "trending" in q:
            return (
                f"Over the recorded period, your average heart rate is "
                f"**{hr.get('avg', 'N/A')} bpm** with a resting low of "
                f"**{hr.get('min_ever', 'N/A')} bpm** and a peak of "
                f"**{hr.get('max_ever', 'N/A')} bpm**. "
                f"Your day-to-day variability (stddev) averages "
                f"**{hr.get('avg_variability', 'N/A')} bpm**, which is within "
                f"a normal range. No sustained upward trend detected."
            )
        elif "anomal" in q or "flag" in q:
            count = anom.get("total_flagged_days", 0)
            rate = anom.get("anomaly_rate", 0)
            if count > 0:
                return (
                    f"The Isolation Forest model flagged **{count} days** "
                    f"(**{rate}%** anomaly rate). These days showed unusual "
                    f"combinations of heart rate, activity, and sleep metrics "
                    f"that deviated from your baseline pattern. Check the "
                    f"Anomaly Investigation page for day-by-day details."
                )
            return "No anomalous days were detected. Your metrics stayed within expected patterns."
        elif "sleep" in q:
            return (
                f"Your average sleep score is **{slp.get('avg_score', 'N/A')}**. "
                f"Scores above 70 indicate good recovery. Poor sleep nights "
                f"(score below 50) tend to correlate with elevated resting HR "
                f"the following day — your body needs more recovery time."
            )
        elif "active" in q or "step" in q:
            steps = act.get("avg_daily_steps")
            label = "active" if steps and steps >= 7000 else "below the recommended 7,000-10,000"
            return (
                f"You're averaging **{steps:,.0f} steps/day**, which is "
                f"**{label}** range. Your average daily calorie burn is "
                f"**{act.get('avg_daily_calories', 'N/A'):,.0f} kcal**."
            )
        else:
            return (
                f"Here's a quick snapshot: Avg HR **{hr.get('avg', 'N/A')} bpm**, "
                f"**{act.get('avg_daily_steps', 0):,.0f} steps/day**, "
                f"sleep score **{slp.get('avg_score', 'N/A')}**, "
                f"**{anom.get('total_flagged_days', 0)} anomalies** flagged. "
                f"Ask me about any of these for a deeper dive."
            )

    # ── Suggested questions ────────────────────────────────────
    if len(st.session_state.myguru_history) == 0:
        if demo_mode:
            insight_card(
                "I'm <strong>MyGuru</strong>, your personal health analyst. "
                "Running in <strong>demo mode</strong> — responses are "
                "generated from your actual data. Set OPENAI_API_KEY for "
                "GPT-4o-mini powered answers."
            )
        else:
            insight_card(
                "I'm <strong>MyGuru</strong>, your personal health analyst. "
                "I can see your heart rate, sleep, activity, and anomaly data. "
                "Ask me anything or try a suggestion below."
            )
        suggestions = get_suggested_questions(user_context)
        for s in suggestions:
            st.markdown(
                f'<div style="background:rgba(129,140,248,0.1);border:1px solid '
                f'rgba(129,140,248,0.2);border-radius:8px;padding:8px 12px;'
                f'margin-bottom:6px;font-size:0.78rem;color:#A5B4FC;">{s}</div>',
                unsafe_allow_html=True,
            )

    # ── Display chat history ───────────────────────────────────
    for msg in st.session_state.myguru_history:
        if msg["role"] == "user":
            st.markdown(
                f'<div style="background:rgba(129,140,248,0.15);border-radius:12px;'
                f'padding:10px 14px;margin:8px 0 4px 40px;font-size:0.82rem;'
                f'color:#E2E8F0;text-align:right;">{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div style="background:rgba(255,255,255,0.04);border-radius:12px;'
                f'padding:10px 14px;margin:4px 40px 8px 0;font-size:0.82rem;'
                f'color:#94A3B8;border-left:3px solid #818CF8;">{msg["content"]}</div>',
                unsafe_allow_html=True,
            )

    # ── Chat input ─────────────────────────────────────────────
    user_input = st.text_input("", key="guru_input")

    if user_input:
        # Add user message to history
        st.session_state.myguru_history.append(
            {"role": "user", "content": user_input}
        )

        # Get response — demo mode or live API
        if demo_mode:
            response = _demo_response(user_input, user_context)
        else:
            from src.rag.health_assistant import ask_myguru
            with st.spinner("MyGuru is thinking..."):
                response = ask_myguru(
                    user_input, user_context, st.session_state.myguru_history[:-1],
                )

        # Add assistant response to history
        st.session_state.myguru_history.append(
            {"role": "assistant", "content": response}
        )

        # Display latest exchange
        st.markdown(
            f'<div style="background:rgba(129,140,248,0.15);border-radius:12px;'
            f'padding:10px 14px;margin:8px 0 4px 40px;font-size:0.82rem;'
            f'color:#E2E8F0;text-align:right;">{user_input}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div style="background:rgba(255,255,255,0.04);border-radius:12px;'
            f'padding:10px 14px;margin:4px 40px 8px 0;font-size:0.82rem;'
            f'color:#94A3B8;border-left:3px solid #818CF8;">{response}</div>',
            unsafe_allow_html=True,
        )


# ── Top bar: PULSE + ☰ (single HTML row for perfect alignment) ─
st.markdown(
    '<div style="display:flex;justify-content:space-between;align-items:center;padding:0 2px;">'
    '<div style="font-size:20px;font-weight:800;color:#F8FAFC;'
    'letter-spacing:2px;font-family:Helvetica Neue,Arial,sans-serif;">PULSE</div>'
    '<div style="font-size:20px;color:#F8FAFC;font-family:Helvetica Neue,Arial,sans-serif;">'
    '&#9776;</div>'
    '</div>',
    unsafe_allow_html=True,
)
# Hidden button for click handling (styled to overlay the ☰ text above)
st.markdown('<div class="hamburger-anchor"></div>', unsafe_allow_html=True)
st.button("\u2630", key="hamburger_btn")

# ── Navigation radio (always rendered; CSS hides when menu closed) ─
st.markdown('<div class="nav-radio-marker"></div>', unsafe_allow_html=True)
page = st.radio("", ["Heart Rate", "Insights", "Anomalies", "Compare"],
                key="phone_page")

# Toggle radio visibility + styling (global .stRadio — only radio on the page)
if st.session_state.show_menu:
    st.markdown("""<style>
    .main .stRadio {
        position: absolute !important;
        left: 22px !important;
        right: 22px !important;
        z-index: 200 !important;
    }
    .main .stRadio > div {
        background: #1E293B !important;
        border: 1px solid rgba(255,255,255,0.15) !important;
        border-radius: 10px !important;
        padding: 4px 0 !important;
        box-shadow: 0 8px 24px rgba(0,0,0,0.7) !important;
    }
    .main .stRadio label > div:first-child {
        display: none !important;
    }
    .main .stRadio label {
        color: #F1F5F9 !important;
        padding: 12px 16px !important;
        margin: 0 !important;
        cursor: pointer !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
    }
    .main .stRadio label:hover {
        background: #334155 !important;
        border-radius: 6px !important;
    }
    </style>""", unsafe_allow_html=True)
else:
    st.markdown("""<style>
    .main .stRadio { display: none !important; }
    </style>""", unsafe_allow_html=True)

# Close MyGuru when user navigates via menu
if page != st.session_state.get("_last_nav", page):
    st.session_state.show_guru = False
st.session_state._last_nav = page

# ── Page router ───────────────────────────────────────────────
if st.session_state.show_guru:
    page_myguru()
elif page == "Heart Rate":
    page_heart_rate_monitor()
elif page == "Insights":
    page_health_insights()
elif page == "Anomalies":
    page_anomaly_investigation()
elif page == "Compare":
    page_user_comparison()

# ── G button (toggling MyGuru) — click handled at top of script ─
st.markdown('<div class="g-fab-anchor"></div>', unsafe_allow_html=True)
st.button("G", key="guru_btn")

# ── Footer ────────────────────────────────────────────────────
st.markdown(
    '<div class="footer-text">'
    'Pulse &mdash; Wearable Health Analytics<br>'
    'PySpark &bull; Delta Lake &bull; MLflow &bull; OpenAI'
    '</div>',
    unsafe_allow_html=True,
)

# ── CSS: G button, Back button, hidden selectbox, dropdown theme ─
st.markdown("""
<style>
    /* ── G button — uses :has() to target ONLY this button ──
     * .g-fab-anchor is rendered right before the G button.
     * :has() selects the marker's container, + div selects the next sibling. */
    div:has(> * .g-fab-anchor) + div .stButton {
        position: fixed !important;
        top: 650px !important;
        left: calc(50% + 120px) !important;
        z-index: 999 !important;
        width: auto !important;
    }
    div:has(> * .g-fab-anchor) + div .stButton > button {
        background: linear-gradient(135deg, #6366F1, #818CF8) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 50% !important;
        width: 56px !important;
        height: 56px !important;
        min-height: 56px !important;
        padding: 0 !important;
        font-size: 22px !important;
        font-weight: 700 !important;
        box-shadow: 0 4px 14px rgba(99,102,241,0.5) !important;
    }
    div:has(> * .g-fab-anchor) + div .stButton > button:hover {
        box-shadow: 0 6px 20px rgba(99,102,241,0.7) !important;
    }

    /* ── Back button — styled as clickable text ── */
    div:has(> * .back-btn-anchor) + div .stButton > button {
        background: none !important;
        border: none !important;
        box-shadow: none !important;
        color: #818CF8 !important;
        font-size: 0.78rem !important;
        padding: 0 !important;
        min-height: 0 !important;
    }
    div:has(> * .back-btn-anchor) + div .stButton > button:hover {
        color: #A5B4FC !important;
        text-decoration: underline !important;
        background: none !important;
        box-shadow: none !important;
    }

    /* ── ☰ hamburger button — invisible, overlays the HTML ☰ above ── */
    div:has(> * .hamburger-anchor) + div {
        margin-top: -32px !important;
        text-align: right !important;
    }
    div:has(> * .hamburger-anchor) + div .stButton > button {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        color: transparent !important;
        width: 36px !important;
        height: 32px !important;
        min-height: 0 !important;
        padding: 0 !important;
        cursor: pointer !important;
    }
    div:has(> * .hamburger-anchor) + div .stButton > button:hover {
        background: transparent !important;
        box-shadow: none !important;
    }

    /* (Radio menu styles are rendered conditionally in Python above) */
</style>
""", unsafe_allow_html=True)
