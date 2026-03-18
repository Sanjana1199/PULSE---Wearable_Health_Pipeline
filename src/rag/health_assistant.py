"""
MyGuru — RAG-Powered Health Assistant

RAG stands for Retrieval-Augmented Generation. Here's the idea:
  1. RETRIEVE: Pull the user's actual health data from Delta Lake
  2. AUGMENT: Stuff that data into the prompt so GPT can see it
  3. GENERATE: GPT answers the user's question using their real data

Why not use a vector database (ChromaDB, FAISS, Pinecone)?
  - Vector DBs are great for UNSTRUCTURED data (PDFs, articles, docs)
  - Our data is STRUCTURED (numbers in tables: HR, steps, sleep scores)
  - Embedding "avg_hr: 82" into a 1536-dim vector loses precision
  - Instead, we convert the DataFrame to JSON and pass it directly
  - GPT-4o-mini has a 128K token context window — plenty for health data

Why GPT-4o-mini instead of GPT-4o?
  - 25x cheaper ($0.15 vs $5.00 per million input tokens)
  - Same 128K context window
  - More than capable for health data Q&A
  - For a portfolio project, cost efficiency matters

Why streaming?
  - Without streaming: user waits 3-5 seconds, then sees full response
  - With streaming: words appear as GPT generates them (like ChatGPT)
  - Much better UX — the user feels like they're having a conversation
"""

import os
import json
from datetime import datetime

import pandas as pd

# Only import OpenAI when actually needed (not in demo mode)
# This avoids ModuleNotFoundError if openai isn't installed
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


# ── Config ─────────────────────────────────────────────────────
# The model to use. GPT-4o-mini is the sweet spot: cheap + capable.
MODEL = "gpt-4o-mini"

# How many recent days of DETAILED data to include in the prompt.
# More days = more context for GPT, but more tokens = more cost.
# 14 days is a good balance: enough to spot trends, cheap enough to run.
RECENT_DAYS = 14

# Temperature controls randomness. 0.3 = mostly factual, slight variety.
# 0.0 = fully deterministic (same question → same answer every time)
# 1.0 = very creative (might hallucinate health advice — dangerous!)
TEMPERATURE = 0.3


# ── Clinical Reference Ranges ─────────────────────────────────
# These go into the system prompt so GPT knows what's "normal."
# Without these, GPT might say "82 bpm is concerning" when it's fine.
CLINICAL_RANGES = """
Clinical Reference Ranges (resting adults):
- Resting Heart Rate: 60-100 bpm (athletes: 40-60 bpm)
- Bradycardia (low): below 60 bpm
- Tachycardia (high): above 100 bpm
- Heart Rate Variability: higher is generally better (indicates adaptability)
- Sleep Score: 0-100 (below 50 = poor, 50-70 = fair, above 70 = good)
- Daily Steps: 7,000-10,000 recommended; below 5,000 = sedentary
- Deep Sleep: 15-25% of total sleep is healthy
"""


def get_client() -> OpenAI:
    """
    Create an OpenAI client.

    The API key comes from the environment variable OPENAI_API_KEY.
    In production, you'd use a secrets manager (AWS Secrets Manager,
    HashiCorp Vault). For local development, set it in your shell:
        export OPENAI_API_KEY="sk-your-key-here"
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not set. Run: export OPENAI_API_KEY='sk-your-key-here'"
        )
    return OpenAI(api_key=api_key)


# ═══════════════════════════════════════════════════════════════
# STEP 1: RETRIEVE — Pull user's data and format as context
# ═══════════════════════════════════════════════════════════════

def build_user_context(
    user_id: str,
    daily_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    sleep_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
) -> dict:
    """
    Build a context dictionary for one user's health data.

    This is the "R" in RAG — Retrieval. We're pulling the relevant
    data that GPT needs to answer questions about this specific user.

    Why filter by user first?
    - Sending ALL 43 users' data would waste tokens (= money)
    - GPT doesn't need other users' data to answer "How's MY heart rate?"
    - Filtering keeps the context focused and relevant

    Why JSON format?
    - GPT parses JSON better than CSV or plain text
    - JSON preserves column names as keys (self-documenting)
    - Structured format reduces misinterpretation

    Returns a dict with:
    - summary: overall stats for the user (entire date range)
    - recent_daily: last 14 days of daily data (detailed)
    - anomalies: days flagged by Isolation Forest
    - sleep_summary: sleep statistics
    - hourly_pattern: average HR by hour of day
    """
    # Filter everything to this user
    user_daily = daily_df[daily_df["user_id"] == user_id].sort_values("date")
    user_preds = predictions_df[predictions_df["user_id"] == user_id].sort_values("date")
    user_sleep = sleep_df[sleep_df["user_id"] == user_id].sort_values("date")
    user_hourly = hourly_df[hourly_df["user_id"] == user_id]

    # ── Overall summary (entire date range) ────────────────────
    # This gives GPT the "big picture" without sending every row.
    summary = {
        "user_id": user_id,
        "date_range": {
            "start": str(user_daily["date"].min().date()) if len(user_daily) > 0 else "N/A",
            "end": str(user_daily["date"].max().date()) if len(user_daily) > 0 else "N/A",
            "total_days": len(user_daily),
        },
        "heart_rate": {
            "avg": round(user_daily["avg_hr"].mean(), 1) if len(user_daily) > 0 else None,
            "min_ever": round(user_daily["min_hr"].min(), 1) if len(user_daily) > 0 else None,
            "max_ever": round(user_daily["max_hr"].max(), 1) if len(user_daily) > 0 else None,
            "avg_variability": round(user_daily["stddev_hr"].mean(), 1) if len(user_daily) > 0 else None,
        },
        "activity": {
            "avg_daily_steps": round(user_daily["total_steps"].mean(), 0) if len(user_daily) > 0 else None,
            "avg_daily_calories": round(user_daily["total_calories"].mean(), 0) if len(user_daily) > 0 else None,
        },
        "sleep": {
            "avg_score": round(user_sleep["sleep_score"].mean(), 1) if len(user_sleep) > 0 else None,
            "avg_minutes": round(user_sleep["sleep_minutes"].mean(), 0) if "sleep_minutes" in user_sleep.columns and len(user_sleep) > 0 else None,
        },
        "anomalies": {
            "total_flagged_days": int(user_preds["predicted_anomaly"].sum()) if len(user_preds) > 0 else 0,
            "anomaly_rate": round(
                user_preds["predicted_anomaly"].mean() * 100, 1
            ) if len(user_preds) > 0 else 0,
        },
    }

    # ── Recent daily data (last 14 days) ───────────────────────
    # Why 14 days? It's enough to spot weekly patterns and trends,
    # but small enough to fit comfortably in the context window.
    # Sending 365 days of hourly data would cost 10x more tokens.
    recent = user_daily.tail(RECENT_DAYS)
    recent_records = []
    for _, row in recent.iterrows():
        record = {
            "date": str(row["date"].date()),
            "avg_hr": round(row["avg_hr"], 1),
            "min_hr": round(row["min_hr"], 1),
            "max_hr": round(row["max_hr"], 1),
            "steps": int(row["total_steps"]),
            "calories": int(row["total_calories"]),
        }
        if "sleep_score" in row and pd.notna(row["sleep_score"]):
            record["sleep_score"] = round(row["sleep_score"], 1)
        recent_records.append(record)

    # ── Anomaly details ────────────────────────────────────────
    # Only include flagged days — GPT doesn't need normal days for
    # anomaly questions, and this saves tokens.
    anomaly_records = []
    if len(user_preds) > 0:
        anomalies = user_preds[user_preds["predicted_anomaly"] == 1]
        for _, row in anomalies.iterrows():
            record = {"date": str(row["date"].date()), "anomaly_score": round(row["anomaly_score"], 3)}
            for col in ["avg_hr", "total_steps", "sleep_score", "stddev_hr"]:
                if col in row and pd.notna(row[col]):
                    record[col] = round(row[col], 1)
            anomaly_records.append(record)

    # ── Hourly pattern (average across all days) ───────────────
    # Collapse to a 24-hour profile: "what does a typical day look like?"
    hourly_pattern = []
    if len(user_hourly) > 0:
        hourly_avg = user_hourly.groupby("hour")["avg_hr"].mean().reset_index()
        for _, row in hourly_avg.iterrows():
            hourly_pattern.append({
                "hour": int(row["hour"]),
                "avg_hr": round(row["avg_hr"], 1),
            })

    return {
        "summary": summary,
        "recent_daily": recent_records,
        "anomalies": anomaly_records,
        "hourly_pattern": hourly_pattern,
    }


# ═══════════════════════════════════════════════════════════════
# STEP 2: AUGMENT — Build the prompt with data context
# ═══════════════════════════════════════════════════════════════

def build_system_prompt(user_context: dict) -> str:
    """
    Construct the system message for GPT.

    The system message sets the "personality" and rules for the AI.
    It runs ONCE at the start of the conversation and persists across
    all follow-up messages. This is where we:

    1. Define the role: "You are a health analyst"
    2. Inject the user's data: the JSON context from Step 1
    3. Set guardrails: "Don't diagnose", "Cite actual numbers"
    4. Include clinical references: what's normal vs concerning

    Why system message and not user message?
    - System messages have higher "authority" in GPT's attention
    - The data context stays stable across the conversation
    - User messages change with each question
    """
    context_json = json.dumps(user_context, indent=2)

    return f"""You are MyGuru, a personal health analytics assistant for wearable device users.

ROLE:
- You analyze heart rate, sleep, activity, and anomaly detection data
- You explain health patterns in plain, friendly language
- You reference the user's ACTUAL data (numbers, dates, trends)
- You are NOT a doctor — always suggest consulting a healthcare provider for medical concerns

BEHAVIOR:
- Keep answers concise (3-5 sentences for simple questions, more for complex analysis)
- Always cite specific numbers from the data (e.g., "Your avg HR was 82 bpm on March 5th")
- When discussing anomalies, explain what the Isolation Forest model flagged and possible reasons
- If the data doesn't contain enough info to answer, say so honestly
- Use bullet points for readability when listing multiple findings

{CLINICAL_RANGES}

THE USER'S HEALTH DATA:
{context_json}

DATA NOTES:
- "anomaly_score" is from an Isolation Forest ML model. More negative = more anomalous.
- "predicted_anomaly" = 1 means the model flagged that day as unusual.
- "hourly_pattern" shows average HR by hour of day across all recorded days.
- "recent_daily" contains the last {RECENT_DAYS} days of detailed metrics.
"""


# ═══════════════════════════════════════════════════════════════
# STEP 3: GENERATE — Call OpenAI and stream the response
# ═══════════════════════════════════════════════════════════════

def ask_myguru(
    question: str,
    user_context: dict,
    chat_history: list[dict],
) -> str:
    """
    Send a question to GPT-4o-mini and get a health-grounded answer.

    How the OpenAI Chat Completions API works:
    - You send a list of "messages" with roles: system, user, assistant
    - "system": sets the AI's behavior and context (our data lives here)
    - "user": the human's questions
    - "assistant": the AI's previous answers (conversation memory)
    - GPT reads ALL messages and generates the next assistant response

    Why include chat_history?
    - Without it, every question is independent (GPT forgets everything)
    - With it, users can ask follow-ups: "Tell me more about that day"
    - GPT sees the full conversation and maintains context

    Parameters:
    - question: the user's new question
    - user_context: the data context dict from build_user_context()
    - chat_history: list of prior messages [{"role": "user", "content": "..."}, ...]

    Returns:
    - The assistant's response as a string
    """
    client = get_client()

    # Build the message list:
    # 1. System prompt (with data) — always first
    # 2. Previous conversation (alternating user/assistant)
    # 3. New user question — always last
    messages = [
        {"role": "system", "content": build_system_prompt(user_context)},
    ]
    messages.extend(chat_history)
    messages.append({"role": "user", "content": question})

    # Call the API
    # stream=False here — we handle streaming in the dashboard layer
    # so Streamlit can render tokens as they arrive.
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=TEMPERATURE,
        max_tokens=800,
    )

    return response.choices[0].message.content


def ask_myguru_stream(
    question: str,
    user_context: dict,
    chat_history: list[dict],
):
    """
    Same as ask_myguru() but STREAMS the response.

    What is streaming?
    - Normal API call: wait 3-5 seconds → get complete response
    - Streaming: get response word-by-word as GPT generates it
    - This is how ChatGPT shows text appearing in real-time

    How it works:
    - Set stream=True in the API call
    - Instead of one response object, you get an ITERATOR of "chunks"
    - Each chunk contains a few tokens (words/word-parts)
    - You yield them one by one → Streamlit displays progressively

    Why use a generator (yield)?
    - Generators are lazy — they produce values on demand
    - Perfect for streaming: produce one chunk, display it, get the next
    - Memory efficient: you never hold the full response in memory
    """
    client = get_client()

    messages = [
        {"role": "system", "content": build_system_prompt(user_context)},
    ]
    messages.extend(chat_history)
    messages.append({"role": "user", "content": question})

    # stream=True returns an iterator instead of a complete response
    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=TEMPERATURE,
        max_tokens=800,
        stream=True,
    )

    # Yield each chunk's text content as it arrives.
    # delta.content is None for the first/last chunks (metadata only),
    # so we filter those out.
    for chunk in stream:
        if chunk.choices[0].delta.content is not None:
            yield chunk.choices[0].delta.content


# ═══════════════════════════════════════════════════════════════
# BONUS: Dynamic suggested questions
# ═══════════════════════════════════════════════════════════════

def get_suggested_questions(user_context: dict) -> list[str]:
    """
    Generate 3-4 starter questions based on what's interesting in the data.

    Why dynamic instead of hardcoded?
    - If a user has anomalies, suggest "What caused my flagged days?"
    - If they have sleep data, suggest "How does my sleep affect my HR?"
    - If they have no anomalies, don't suggest anomaly questions

    This is a simple rule-based approach. In production, you could
    use GPT to generate personalized questions, but that costs an
    extra API call per page load — not worth it for a portfolio project.
    """
    questions = []
    summary = user_context.get("summary", {})

    # Always include a general one
    questions.append("How has my heart rate been trending recently?")

    # Anomaly-specific
    anom_count = summary.get("anomalies", {}).get("total_flagged_days", 0)
    if anom_count > 0:
        questions.append(f"I had {anom_count} flagged days — what happened?")
    else:
        questions.append("Are there any concerning patterns in my data?")

    # Sleep-specific
    avg_sleep = summary.get("sleep", {}).get("avg_score")
    if avg_sleep is not None:
        if avg_sleep < 60:
            questions.append("My sleep score seems low — what can I improve?")
        else:
            questions.append("How is my sleep affecting my recovery?")

    # Activity-specific
    avg_steps = summary.get("activity", {}).get("avg_daily_steps")
    if avg_steps is not None:
        questions.append("Am I active enough based on my step count?")

    return questions[:4]  # Cap at 4
