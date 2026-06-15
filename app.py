import json
import logging
import random
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import streamlit as st
import streamlit.components.v1 as components


APP_TITLE = "Notification Intelligence Tool"
MODEL_NAME = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TIMEOUT_SECONDS = 300

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
TEMPLATES_FILE = DATA_DIR / "templates.json"
REVIEWS_FILE = DATA_DIR / "reviews.json"
GENERATIONS_FILE = DATA_DIR / "generations.json"
LIBRARIES_FILE = DATA_DIR / "libraries.json"

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)


def ensure_data_files() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for file_path in [TEMPLATES_FILE, REVIEWS_FILE, GENERATIONS_FILE, LIBRARIES_FILE]:
        if not file_path.exists():
            file_path.write_text("[]", encoding="utf-8")


def initialize_session_state() -> None:
    defaults = {
        "generated_notifications": [],
        "last_generation_context": {},
        "active_notification_idx": None,
        "active_modal": "none",
        "save_flow_action": "",
        "selected_library_id": None,
        "active_library_id": None,
        "current_page": "✨ Generate",
        "last_review_result": None,
        "last_compare_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_json_list(file_path: Path) -> List[Dict[str, Any]]:
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return []


def save_json_list(file_path: Path, data: List[Dict[str, Any]]) -> None:
    file_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def now_iso() -> str:
    return datetime.now().isoformat()


def inject_modern_theme() -> None:
    st.markdown(
        """
        <style>
            .stApp { background: #0B1020; color: #e5e7eb; }
            section[data-testid="stSidebar"] { background: #0F172A; border-right: 1px solid #1F2937; }
            div[data-testid="stMetric"] { background:#111827; border:1px solid #1F2937; border-radius:14px; padding:10px; }
            .studio-card {
                background: #111827; border: 1px solid #1F2937; border-radius: 16px;
                padding: 16px;
                margin-bottom: 12px;
                box-shadow: 0 6px 18px rgba(0,0,0,0.30);
                transition: transform .15s ease, box-shadow .15s ease, border-color .15s ease;
            }
            .studio-card:hover { transform: translateY(-2px); box-shadow: 0 10px 22px rgba(0,0,0,0.38); border-color:#6366F1; }
            .studio-nav-title {
                color:#e5e7eb; font-size:14px; font-weight:600; margin-bottom:8px;
            }
            .studio-header {
                border:1px solid #1F2937; border-radius:16px; background:linear-gradient(120deg, rgba(99,102,241,.16), rgba(17,24,39,.92));
                padding:16px; margin-bottom:14px;
            }
            .studio-badge {
                display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600;
                background:#6366F1; color:white;
            }
            .soft-text { color:#9ca3af; font-size: 13px; }
            .empty-state {
                border:1px dashed #1F2937; border-radius:16px; padding:24px; text-align:center; color:#9ca3af;
                background: rgba(17,24,39,0.6);
            }
            section[data-testid="stSidebar"] .stButton button {
                width:100%; border-radius:12px; border:1px solid #1F2937; background:#111827; color:#e5e7eb;
                text-align:left; padding:0.55rem 0.75rem;
            }
            section[data-testid="stSidebar"] .stButton button:hover { border-color:#6366F1; background:#0b1224; }
            .primary-btn button { background:#6366F1 !important; border-color:#6366F1 !important; color:#fff !important; }
            .success-btn button { background:#22C55E !important; border-color:#22C55E !important; color:#06120a !important; }
            .outline-btn button { background:transparent !important; border-color:#6366F1 !important; color:#c7d2fe !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def strip_reasoning_blocks(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def extract_json_payload(text: str) -> Optional[Dict[str, Any]]:
    direct_json = strip_reasoning_blocks(text)
    try:
        parsed = json.loads(direct_json)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", direct_json)
    if not match:
        return None

    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        return None
    return None


def sanitize_text(value: str, max_len: int) -> str:
    return re.sub(r"[#*`_]", "", value).strip()[:max_len]


def normalize_notification(notification: Dict[str, Any], fallback_category: str) -> Dict[str, str]:
    title = sanitize_text(str(notification.get("title", "")).strip(), 60)
    body = sanitize_text(str(notification.get("body", "")).strip(), 120)
    cta = sanitize_text(
        str(notification.get("Cta Button", notification.get("cta_button", notification.get("cta", "")))).strip(),
        40,
    )
    category = sanitize_text(str(notification.get("category", fallback_category)).strip(), 30) or fallback_category
    return {"title": title, "body": body, "cta_button": cta, "category": category}


def parse_notifications(raw_output: str, expected_count: int) -> Optional[List[Dict[str, str]]]:
    payload = extract_json_payload(raw_output)
    if not payload:
        return None

    notifications = payload.get("notifications")
    if not isinstance(notifications, list):
        return None

    defaults = ["Curiosity", "FOMO", "Emotional"]
    normalized: List[Dict[str, str]] = []
    for idx, item in enumerate(notifications[:expected_count]):
        if isinstance(item, dict):
            normalized.append(normalize_notification(item, defaults[idx % len(defaults)]))

    if len(normalized) != expected_count:
        return None
    return normalized


def build_notification_copy_text(index: int, notification: Dict[str, str]) -> str:
    return (
        f"Title:\n{notification['title']}\n\n"
        f"Body:\n{notification['body']}\n\n"
        f"CTA:\n{notification['cta_button']}"
    )


def copy_to_clipboard(value: str) -> None:
    escaped = json.dumps(value)
    components.html(
        f"""
        <script>
            navigator.clipboard.writeText({escaped});
        </script>
        """,
        height=0,
    )


def open_modal(modal_type: str, notification_idx: int) -> None:
    # Enforce one modal at a time.
    st.session_state["active_modal"] = "none"
    st.session_state["active_notification_idx"] = None
    st.session_state["active_modal"] = modal_type
    st.session_state["active_notification_idx"] = notification_idx


def call_ollama(prompt: str) -> Tuple[Optional[str], Optional[str]]:
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {"temperature": 0.4, "top_p": 0.9},
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT_SECONDS)
        response.raise_for_status()
        response_data = response.json()
        model_output = response_data.get("response", "").strip()
        if not model_output:
            LOGGER.error("Ollama returned empty response payload: %s", response_data)
            return None, "Generation failed because Ollama returned an empty response."
        return strip_reasoning_blocks(model_output), None
    except requests.Timeout:
        LOGGER.exception("Ollama request timed out at %s seconds.", OLLAMA_TIMEOUT_SECONDS)
        return None, "Ollama timed out. Retry once the machine is less busy."
    except requests.ConnectionError:
        LOGGER.exception("Failed to connect to Ollama at %s", OLLAMA_URL)
        return None, "Could not connect to Ollama on localhost. Ensure `ollama serve` is running."
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        body = exc.response.text[:500] if exc.response is not None else ""
        LOGGER.exception("Ollama API HTTP error. status=%s body=%s", status, body)
        return None, f"Ollama API error (HTTP {status}). Please try again."
    except ValueError:
        LOGGER.exception("Invalid JSON received from Ollama API.")
        return None, "Received invalid response format from Ollama."
    except requests.RequestException:
        LOGGER.exception("Unexpected Ollama request failure.")
        return None, "Unexpected Ollama error occurred. Please retry."


def build_generation_prompt(
    show_name: str,
    genres: List[str],
    goal: str,
    audience: str,
    custom_prompt: str,
    num_copies: int,
) -> str:
    genres_line = ", ".join(genres)
    return f"""
You are an expert growth copywriter for Kuku TV and Kuu FM.
Return only valid JSON with exactly {num_copies} notifications.

Context:
- Show Name: {show_name}
- Genres: {genres_line}
- Goal: {goal}
- Audience: {audience}
- Prompt: {custom_prompt}

Constraints:
- No markdown, no hashtags, no explanations, no reasoning.
- Title max 60 chars.
- Body max 120 chars.
- Category can be: Curiosity, FOMO, Emotional.

Output JSON schema exactly:
{{
  "notifications": [
    ... exactly {num_copies} items, each item has:
    {{
      "title": "",
      "body": "",
      "Cta Button": "",
      "category": ""
    }}
  ]
}}
""".strip()


def build_single_regen_prompt(
    show_name: str,
    genres: List[str],
    goal: str,
    audience: str,
    custom_prompt: str,
    category: str,
    existing_title: str,
    existing_body: str,
    user_instruction: str,
) -> str:
    genres_line = ", ".join(genres)
    return f"""
Generate one improved push notification in JSON for this show.

Context:
- Show Name: {show_name}
- Genres: {genres_line}
- Goal: {goal}
- Audience: {audience}
- Prompt: {custom_prompt}
- Category: {category}
- Existing Title: {existing_title}
- Existing Body: {existing_body}
- Regeneration Instruction: {user_instruction}

Rules:
- Return only valid JSON.
- No hashtags, markdown, explanations, or reasoning.
- Title max 60 chars.
- Body max 120 chars.

Schema:
{{
  "notification": {{
    "title": "",
    "body": "",
    "Cta Button": "",
    "category": "{category}"
  }}
}}
""".strip()


def parse_single_notification(raw_output: str, fallback_category: str) -> Optional[Dict[str, str]]:
    payload = extract_json_payload(raw_output)
    if not payload or not isinstance(payload.get("notification"), dict):
        return None
    return normalize_notification(payload["notification"], fallback_category)


def build_dimension_review_prompt(notification_text: str) -> str:
    return f"""Score this push notification for Kuku TV/Kuu FM. Return JSON only.
Do NOT output overall score or CTR.

Notification:
{notification_text}

Schema:
{{
  "curiosity": {{"score": 0, "why": "", "missing": "", "improve": ""}},
  "emotion": {{"score": 0, "why": "", "missing": "", "improve": ""}},
  "urgency": {{"score": 0, "why": "", "missing": "", "improve": ""}},
  "cta": {{"score": 0, "why": "", "missing": "", "improve": ""}},
  "clarity": {{"score": 0, "why": "", "missing": "", "improve": ""}},
  "strengths": ["", "", ""],
  "weaknesses": ["", ""],
  "improvements": ["", ""],
  "fixes": [{{"issue": "", "impact": "", "fix": ""}}],
  "improved_version": {{"title": "", "body": "", "cta": ""}},
  "notification_type": ""
}}

Rules:
- Each score must be integer 0-10.
- Be strict: generic copy scores 4-6, strong copy 7-9, weak copy 0-4.
- Score curiosity, emotion, urgency, CTA strength, clarity separately.
""".strip()


def build_compare_variants_prompt(variant_a: str, variant_b: str) -> str:
    return f"""Compare two push notifications for Kuku TV/Kuu FM. Return JSON only.
Do NOT output overall score or CTR.

Variant A:
{variant_a}

Variant B:
{variant_b}

Schema:
{{
  "variant_a": {{
    "curiosity": {{"score": 0}},
    "emotion": {{"score": 0}},
    "urgency": {{"score": 0}},
    "cta": {{"score": 0}},
    "clarity": {{"score": 0}}
  }},
  "variant_b": {{
    "curiosity": {{"score": 0}},
    "emotion": {{"score": 0}},
    "urgency": {{"score": 0}},
    "cta": {{"score": 0}},
    "clarity": {{"score": 0}}
  }},
  "winner_analysis": "",
  "advantages_a": ["", ""],
  "advantages_b": ["", ""],
  "a_learns_from_b": ["", ""],
  "b_learns_from_a": ["", ""]
}}

Rules:
- Each score integer 0-10.
- Be strict and consistent between variants.
""".strip()


def parse_notification_input(notification_text: str) -> Dict[str, str]:
    title = ""
    body = notification_text.strip()
    cta = ""

    title_match = re.search(r"(?i)title:\s*(.+)", notification_text)
    body_match = re.search(r"(?i)body:\s*(.+)", notification_text)
    cta_match = re.search(r"(?i)(cta|cta button):\s*(.+)", notification_text)

    if title_match:
        title = title_match.group(1).strip()
    if body_match:
        body = body_match.group(1).strip()
    if cta_match:
        cta = cta_match.group(2).strip()

    return {"title": title, "body": body, "cta": cta}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


DIMENSION_KEYS = ("curiosity", "emotion", "urgency", "cta", "clarity")
DIMENSION_WEIGHTS = {
    "curiosity": 0.30,
    "emotion": 0.20,
    "urgency": 0.20,
    "cta": 0.15,
    "clarity": 0.15,
}
HISTORICAL_AVG_CTR = 1.15


def normalize_dimension_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 5.0
    return clamp(score, 0.0, 10.0)


def extract_dimension_block(payload: Dict[str, Any], key: str) -> Dict[str, Any]:
    block = payload.get(key, {})
    if isinstance(block, dict):
        return block
    return {"score": block}


def fallback_dimension_scores(notification_text: str) -> Dict[str, Dict[str, Any]]:
    parsed = parse_notification_input(notification_text)
    text = f"{parsed['title']} {parsed['body']} {parsed['cta']}".strip().lower()

    curiosity_words = ["secret", "hidden", "what", "why", "reveal", "truth", "wait", "kya", "kyun"]
    urgency_words = ["now", "today", "limited", "last", "hurry", "ending", "tonight", "abhi", "jaldi"]
    emotion_words = ["love", "fear", "heart", "shock", "feel", "family", "pain", "dream", "dard"]
    cta_words = ["watch", "listen", "tap", "start", "play", "open", "join", "dekho", "suno"]

    def dim_score(words: List[str], base: float, step: float, cap: float) -> float:
        hits = sum(1 for w in words if w in text)
        return clamp(base + hits * step, 1.0, cap)

    char_len = len(text)
    clarity = 8.0 if 30 <= char_len <= 160 else 5.0
    if parsed["title"] and parsed["body"]:
        clarity += 0.5
    clarity = clamp(clarity, 2.0, 9.0)

    scores = {
        "curiosity": dim_score(curiosity_words, 3.0, 1.2, 9.0),
        "emotion": dim_score(emotion_words, 3.0, 1.0, 9.0),
        "urgency": dim_score(urgency_words, 2.5, 1.1, 9.0),
        "cta": dim_score(cta_words, 3.5, 1.2, 9.5),
        "clarity": clarity,
    }
    return {
        key: {
            "score": round(scores[key], 1),
            "why": "Rule-based fallback score.",
            "missing": "Add stronger hooks and clearer action.",
            "improve": "Increase curiosity, urgency, and CTA clarity.",
        }
        for key in DIMENSION_KEYS
    }


def parse_llm_dimensions(raw_output: str, notification_text: str) -> Dict[str, Any]:
    payload = extract_json_payload(raw_output or "")
    fallback_dims = fallback_dimension_scores(notification_text)
    parsed_input = parse_notification_input(notification_text)

    if not payload:
        return {
            "dimensions": fallback_dims,
            "strengths": ["Readable structure"],
            "weaknesses": ["Needs stronger hook and urgency"],
            "improvements": ["Add curiosity opener", "Strengthen CTA", "Add time sensitivity"],
            "fixes": [
                {
                    "issue": "Weak urgency",
                    "impact": "Users may delay opening.",
                    "fix": "Add now/tonight/limited wording.",
                }
            ],
            "improved_version": parsed_input,
            "notification_type": "Curiosity Driven",
            "source": "fallback",
        }

    dimensions: Dict[str, Dict[str, Any]] = {}
    for key in DIMENSION_KEYS:
        block = extract_dimension_block(payload, key)
        dimensions[key] = {
            "score": normalize_dimension_score(block.get("score", fallback_dims[key]["score"])),
            "why": str(block.get("why", "")).strip(),
            "missing": str(block.get("missing", "")).strip(),
            "improve": str(block.get("improve", "")).strip(),
        }

    improved = payload.get("improved_version", {})
    return {
        "dimensions": dimensions,
        "strengths": payload.get("strengths", []),
        "weaknesses": payload.get("weaknesses", []),
        "improvements": payload.get("improvements", payload.get("suggested_improvements", [])),
        "fixes": payload.get("fixes", payload.get("issue_impact_fix", [])),
        "improved_version": {
            "title": sanitize_text(str(improved.get("title", parsed_input.get("title", ""))), 60),
            "body": sanitize_text(str(improved.get("body", parsed_input.get("body", ""))), 120),
            "cta": sanitize_text(str(improved.get("cta", parsed_input.get("cta", ""))), 40),
        },
        "notification_type": payload.get("notification_type", "Curiosity Driven"),
        "source": "llm",
    }


def compute_overall_score(dimensions: Dict[str, Dict[str, Any]]) -> float:
    total = 0.0
    for key, weight in DIMENSION_WEIGHTS.items():
        total += normalize_dimension_score(dimensions[key]["score"]) * weight
    return round(total, 1)


def compute_predicted_ctr(overall_score: float) -> float:
    score = clamp(overall_score, 0.0, 10.0)
    if score < 4:
        ctr = 0.2 + (score / 4.0) * (0.8 - 0.2)
    elif score < 6:
        ctr = 0.8 + ((score - 4.0) / 2.0) * (1.5 - 0.8)
    elif score < 7:
        ctr = 1.5 + (score - 6.0) * (2.0 - 1.5)
    elif score < 8:
        ctr = 2.0 + (score - 7.0) * (2.5 - 2.0)
    elif score < 9:
        ctr = 2.5 + (score - 8.0) * (3.0 - 2.5)
    else:
        ctr = 3.0 + min((score - 9.0) / 1.0, 1.0) * (4.0 - 3.0)
    return round(clamp(ctr, 0.2, 4.0), 1)


def get_performance_band(predicted_ctr: float) -> str:
    if predicted_ctr < 0.8:
        return "Poor"
    if predicted_ctr < 1.5:
        return "Average"
    if predicted_ctr < 2.2:
        return "Good"
    if predicted_ctr < 3.0:
        return "Strong"
    return "Exceptional"


def compare_to_average(predicted_ctr: float) -> str:
    delta_pct = ((predicted_ctr - HISTORICAL_AVG_CTR) / HISTORICAL_AVG_CTR) * 100
    if delta_pct >= 0:
        return f"+{abs(delta_pct):.0f}% Better Than Average"
    return f"-{abs(delta_pct):.0f}% Below Average"


def build_review_result(notification_text: str, llm_payload: Dict[str, Any]) -> Dict[str, Any]:
    dimensions = llm_payload["dimensions"]
    overall = compute_overall_score(dimensions)
    predicted_ctr = compute_predicted_ctr(overall)
    type_scores = {
        "Curiosity Driven": dimensions["curiosity"]["score"],
        "Emotion Driven": dimensions["emotion"]["score"],
        "Urgency Driven": dimensions["urgency"]["score"],
    }
    return {
        "overall_score": overall,
        "predicted_ctr": predicted_ctr,
        "performance_band": get_performance_band(predicted_ctr),
        "confidence": "High" if llm_payload.get("source") == "llm" else "Medium",
        "comparison": compare_to_average(predicted_ctr),
        "dimensions": dimensions,
        "breakdown": {
            "Curiosity Score": round(dimensions["curiosity"]["score"], 1),
            "Emotion Score": round(dimensions["emotion"]["score"], 1),
            "Urgency Score": round(dimensions["urgency"]["score"], 1),
            "CTA Score": round(dimensions["cta"]["score"], 1),
            "Clarity Score": round(dimensions["clarity"]["score"], 1),
        },
        "notification_type": llm_payload.get("notification_type")
        or max(type_scores, key=type_scores.get),
        "strengths": llm_payload.get("strengths", []),
        "weaknesses": llm_payload.get("weaknesses", []),
        "improvements": llm_payload.get("improvements", []),
        "fixes": llm_payload.get("fixes", []),
        "improved_version": llm_payload.get("improved_version", {}),
    }


def call_ollama_review(prompt: str) -> Tuple[Optional[str], Optional[str]]:
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {"temperature": 0.2, "top_p": 0.85, "num_predict": 700},
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=90)
        response.raise_for_status()
        model_output = response.json().get("response", "").strip()
        if not model_output:
            return None, "Review failed: empty model response."
        return strip_reasoning_blocks(model_output), None
    except requests.Timeout:
        return None, "Review timed out. Please retry with shorter copy."
    except requests.RequestException:
        LOGGER.exception("Review request failed.")
        return None, "Review service unavailable. Using fallback scoring."


def parse_compare_payload(raw_output: str, variant_a: str, variant_b: str) -> Dict[str, Any]:
    payload = extract_json_payload(raw_output or "")
    if not payload:
        a_dims = fallback_dimension_scores(variant_a)
        b_dims = fallback_dimension_scores(variant_b)
        return {
            "variant_a": {"dimensions": a_dims},
            "variant_b": {"dimensions": b_dims},
            "winner_analysis": "Unable to compare with model output. Using fallback scores.",
            "advantages_a": [],
            "advantages_b": [],
            "a_learns_from_b": [],
            "b_learns_from_a": [],
        }

    def parse_side(side_key: str, fallback_text: str) -> Dict[str, Dict[str, Any]]:
        side = payload.get(side_key, {})
        fallback = fallback_dimension_scores(fallback_text)
        parsed: Dict[str, Dict[str, Any]] = {}
        for key in DIMENSION_KEYS:
            block = extract_dimension_block(side, key)
            parsed[key] = {"score": normalize_dimension_score(block.get("score", fallback[key]["score"]))}
        return parsed

    return {
        "variant_a": {"dimensions": parse_side("variant_a", variant_a)},
        "variant_b": {"dimensions": parse_side("variant_b", variant_b)},
        "winner_analysis": str(payload.get("winner_analysis", "")).strip(),
        "advantages_a": payload.get("advantages_a", []),
        "advantages_b": payload.get("advantages_b", []),
        "a_learns_from_b": payload.get("a_learns_from_b", []),
        "b_learns_from_a": payload.get("b_learns_from_a", []),
    }


def build_compare_result(variant_a: str, variant_b: str, compare_payload: Dict[str, Any]) -> Dict[str, Any]:
    result_a = build_review_result(
        variant_a,
        {
            "dimensions": compare_payload["variant_a"]["dimensions"],
            "strengths": [],
            "weaknesses": [],
            "improvements": [],
            "fixes": [],
            "improved_version": parse_notification_input(variant_a),
            "notification_type": "",
            "source": "llm",
        },
    )
    result_b = build_review_result(
        variant_b,
        {
            "dimensions": compare_payload["variant_b"]["dimensions"],
            "strengths": [],
            "weaknesses": [],
            "improvements": [],
            "fixes": [],
            "improved_version": parse_notification_input(variant_b),
            "notification_type": "",
            "source": "llm",
        },
    )

    if result_a["overall_score"] > result_b["overall_score"]:
        winner = "Variant A"
    elif result_b["overall_score"] > result_a["overall_score"]:
        winner = "Variant B"
    elif result_a["predicted_ctr"] >= result_b["predicted_ctr"]:
        winner = "Variant A"
    else:
        winner = "Variant B"

    dim_labels = {
        "curiosity": "Curiosity",
        "emotion": "Emotion",
        "urgency": "Urgency",
        "cta": "CTA",
        "clarity": "Clarity",
    }
    winner_reasons = []
    for key, label in dim_labels.items():
        a_score = result_a["dimensions"][key]["score"]
        b_score = result_b["dimensions"][key]["score"]
        if abs(a_score - b_score) >= 0.5:
            if a_score > b_score:
                winner_reasons.append(f"Variant A has stronger {label.lower()} ({a_score}/10 vs {b_score}/10).")
            else:
                winner_reasons.append(f"Variant B has stronger {label.lower()} ({b_score}/10 vs {a_score}/10).")

    return {
        "variant_a": result_a,
        "variant_b": result_b,
        "winner": winner,
        "winner_analysis": compare_payload.get("winner_analysis") or " ".join(winner_reasons[:2]),
        "winner_reasons": winner_reasons,
        "advantages_a": compare_payload.get("advantages_a", []),
        "advantages_b": compare_payload.get("advantages_b", []),
        "a_learns_from_b": compare_payload.get("a_learns_from_b", []),
        "b_learns_from_a": compare_payload.get("b_learns_from_a", []),
    }


def render_review_dashboard(review: Dict[str, Any]) -> None:
    band_color = {
        "Poor": "#EF4444",
        "Average": "#F59E0B",
        "Good": "#F59E0B",
        "Strong": "#22C55E",
        "Exceptional": "#22C55E",
    }.get(review["performance_band"], "#F59E0B")

    st.markdown("### 📊 Notification Review")
    st.markdown("━━━━━━━━━━━━━━━━━━━━━━━")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Overall Score", f"{review['overall_score']} / 10")
    k2.metric("Predicted CTR", f"{review['predicted_ctr']}%")
    k3.markdown(
        f"<div class='studio-card'><strong>Performance Band</strong><br>"
        f"<span style='color:{band_color};font-weight:700'>{review['performance_band']}</span></div>",
        unsafe_allow_html=True,
    )
    k4.metric("Confidence", review["confidence"])
    st.caption(f"Compared To Average: {review['comparison']}")
    st.markdown("━━━━━━━━━━━━━━━━━━━━━━━")

    st.markdown("### 📈 Score Breakdown")
    b1, b2, b3, b4, b5 = st.columns(5)
    breakdown = review["breakdown"]
    b1.metric("Curiosity", f"{breakdown['Curiosity Score']}/10")
    b2.metric("Emotion", f"{breakdown['Emotion Score']}/10")
    b3.metric("Urgency", f"{breakdown['Urgency Score']}/10")
    b4.metric("CTA", f"{breakdown['CTA Score']}/10")
    b5.metric("Clarity", f"{breakdown['Clarity Score']}/10")

    for key, label in [
        ("curiosity", "Curiosity"),
        ("emotion", "Emotion"),
        ("urgency", "Urgency"),
        ("cta", "CTA"),
        ("clarity", "Clarity"),
    ]:
        dim = review["dimensions"][key]
        st.markdown(
            f"<div class='studio-card'><strong>{label} ({dim['score']}/10)</strong><br>"
            f"<span class='soft-text'>Why:</span> {dim.get('why', '-')}"
            f"<br><span class='soft-text'>Missing:</span> {dim.get('missing', '-')}"
            f"<br><span class='soft-text'>Improve:</span> {dim.get('improve', '-')}</div>",
            unsafe_allow_html=True,
        )

    st.markdown("### 🎯 Notification Type")
    st.markdown(f"**{review['notification_type']}**")

    st.markdown("### ✅ What's Working")
    for item in review.get("strengths", [])[:4]:
        st.markdown(f"- {item}")

    st.markdown("### ⚠️ Areas To Improve")
    for item in review.get("weaknesses", [])[:4]:
        st.markdown(f"- {item}")

    st.markdown("### 💡 Suggested Improvements")
    for i, item in enumerate(review.get("improvements", [])[:4], start=1):
        st.markdown(f"{i}. {item}")

    st.markdown("### Actionable CTR Fixes")
    for row in review.get("fixes", [])[:3]:
        st.markdown(
            f"<div class='studio-card'><strong>Issue:</strong> {row.get('issue', '')}<br>"
            f"<strong>Impact:</strong> {row.get('impact', '')}<br>"
            f"<strong>Fix:</strong> {row.get('fix', '')}</div>",
            unsafe_allow_html=True,
        )

    improved = review.get("improved_version", {})
    st.markdown("### 🚀 Improved Version")
    st.markdown(
        f"<div class='studio-card'><strong>Title:</strong> {improved.get('title', '')}<br>"
        f"<strong>Body:</strong> {improved.get('body', '')}<br>"
        f"<strong>CTA:</strong> {improved.get('cta', '')}</div>",
        unsafe_allow_html=True,
    )


def render_variant_compare_card(label: str, review: Dict[str, Any], is_winner: bool) -> None:
    border = "border:2px solid #22C55E;" if is_winner else "border:1px solid #1F2937;"
    st.markdown(
        f"<div class='studio-card' style='{border}'><strong>{label}</strong>"
        f"{' 🏆' if is_winner else ''}</div>",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    c1.metric("Overall Score", f"{review['overall_score']} / 10")
    c2.metric("Predicted CTR", f"{review['predicted_ctr']}%")
    st.markdown(
        f"- Curiosity: {review['breakdown']['Curiosity Score']}/10\n"
        f"- Emotion: {review['breakdown']['Emotion Score']}/10\n"
        f"- Urgency: {review['breakdown']['Urgency Score']}/10\n"
        f"- CTA: {review['breakdown']['CTA Score']}/10\n"
        f"- Clarity: {review['breakdown']['Clarity Score']}/10"
    )


def build_variant_prompt(base_copy: str) -> str:
    return f"""
Create multiple rewrite variants for this notification copy:
{base_copy}

Generate each section with 3 variants:
1) Curiosity
2) Urgency
3) Emotional
4) Personalized
5) Short
6) Long
""".strip()


def load_libraries() -> List[Dict[str, Any]]:
    return load_json_list(LIBRARIES_FILE)


def save_libraries(libraries: List[Dict[str, Any]]) -> None:
    save_json_list(LIBRARIES_FILE, libraries)


def get_library_by_id(libraries: List[Dict[str, Any]], library_id: str) -> Optional[Dict[str, Any]]:
    for lib in libraries:
        if lib.get("id") == library_id:
            return lib
    return None


def create_library(show_name: str, genre: str, description: str) -> str:
    libraries = load_libraries()
    library_id = str(uuid.uuid4())
    timestamp = now_iso()
    libraries.append(
        {
            "id": library_id,
            "library_name": show_name.strip(),
            "show_name": show_name.strip(),
            "genres": [g.strip() for g in genre.split(",") if g.strip()],
            "description": description.strip(),
            "created_at": timestamp,
            "updated_at": timestamp,
            "templates": [],
        }
    )
    save_libraries(libraries)
    return library_id


def save_notification_to_library(
    library_id: str,
    show_name: str,
    notification: Dict[str, str],
    genres: List[str],
    source: str = "Generated",
) -> bool:
    libraries = load_libraries()
    library = get_library_by_id(libraries, library_id)
    if not library:
        return False

    timestamp = now_iso()
    library["templates"].append(
        {
            "id": str(uuid.uuid4()),
            "show_name": show_name,
            "notification_title": notification["title"],
            "notification_body": notification["body"],
            "cta_button": notification["cta_button"],
            "category": notification["category"],
            "created_date": timestamp,
            "source": source,
            "tags": [notification["category"].lower(), "push", "kuku", *[g.lower() for g in genres]],
        }
    )
    library["updated_at"] = timestamp
    save_libraries(libraries)
    return True


@st.dialog("Save to Library")
def save_to_library_dialog() -> None:
    idx = st.session_state.get("active_notification_idx")
    generated = st.session_state.get("generated_notifications", [])
    context = st.session_state.get("last_generation_context", {})
    if idx is None or idx >= len(generated):
        st.warning("No notification selected.")
        return

    current = generated[idx]
    st.markdown("### Choose Action")
    action_col_1, action_col_2 = st.columns(2)
    if action_col_1.button("Add To Existing Library", use_container_width=True):
        st.session_state["save_flow_action"] = "Add to Existing Library"
    if action_col_2.button("Create New Library", use_container_width=True):
        st.session_state["save_flow_action"] = "Create New Library"
    action = st.session_state.get("save_flow_action", "")
    st.session_state["save_flow_action"] = action

    libraries = load_libraries()
    if action == "Add to Existing Library":
        if libraries:
            options = {
                f"{lib.get('library_name', lib.get('show_name','Unknown'))} ({len(lib.get('templates', []))} templates)": lib["id"]
                for lib in libraries
            }
            chosen_label = st.selectbox("Select Library", options=list(options.keys()), key="library_select_label")
            st.session_state["selected_library_id"] = options[chosen_label]
        else:
            st.info("No existing libraries found. Choose Create New Library.")
    elif action == "Create New Library":
        st.markdown("### Create New Library")
        new_show = st.text_input("Show Name", key="new_library_show_name")
        new_genre = st.text_input("Genre(s) comma separated", key="new_library_genre")
        new_description = st.text_area("Description", key="new_library_description")
        if st.button("Create Library", use_container_width=True):
            if not new_show.strip():
                st.warning("Show Name is required.")
            else:
                new_id = create_library(new_show, new_genre, new_description)
                st.session_state["selected_library_id"] = new_id
                st.toast("✓ Library Created")
                st.rerun()
    else:
        st.caption("Select an action to continue.")

    save_col_1, save_col_2 = st.columns(2)
    if save_col_1.button("Close", use_container_width=True):
        st.session_state["active_modal"] = "none"
        st.session_state["active_notification_idx"] = None
        st.rerun()
    if save_col_2.button("Save Notification", type="primary", use_container_width=True):
        target_library = st.session_state.get("selected_library_id")
        if not target_library:
            st.warning("Please select or create a library.")
        else:
            ok = save_notification_to_library(
                library_id=target_library,
                show_name=context.get("show_name", ""),
                notification=current,
                genres=context.get("genres", []),
            )
            if ok:
                st.toast("✓ Template Saved")
                st.session_state["active_modal"] = "none"
                st.session_state["active_notification_idx"] = None
                st.rerun()
            else:
                st.error("Failed to save template.")


@st.dialog("Regenerate Notification")
def regenerate_dialog() -> None:
    idx = st.session_state.get("active_notification_idx")
    generated = st.session_state.get("generated_notifications", [])
    context = st.session_state.get("last_generation_context", {})
    if idx is None or idx >= len(generated):
        st.warning("No notification selected.")
        return

    current = generated[idx]
    st.markdown("### Regenerate Notification")
    instruction = st.text_area(
        "Instruction",
        placeholder=(
            "Make it more catchy\n"
            "Add urgency\n"
            "More emotional\n"
            "Increase curiosity\n"
            "Shorter copy\n"
            "Add stronger CTA\n"
            "Make it Gen Z friendly"
        ),
        key=f"regen_instruction_{idx}",
    )
    c1, c2 = st.columns(2)
    if c1.button("Cancel", use_container_width=True):
        st.session_state["active_modal"] = "none"
        st.session_state["active_notification_idx"] = None
        st.rerun()
    if c2.button("Regenerate", type="primary", use_container_width=True):
        regen_prompt = build_single_regen_prompt(
            show_name=context.get("show_name", ""),
            genres=context.get("genres", []),
            goal=context.get("goal", ""),
            audience=context.get("audience", ""),
            custom_prompt=context.get("custom_prompt", ""),
            category=current.get("category", "Curiosity"),
            existing_title=current.get("title", ""),
            existing_body=current.get("body", ""),
            user_instruction=instruction.strip() or "Improve quality while keeping intent.",
        )
        with st.spinner(f"Regenerating Notification {idx + 1}..."):
            raw_output, error = call_ollama(regen_prompt)
        if error:
            st.error(error)
            return
        updated = parse_single_notification(raw_output or "", current.get("category", "Curiosity"))
        if not updated:
            st.error("Could not parse regenerated notification. Please retry.")
            return
        st.session_state["generated_notifications"][idx] = updated
        st.session_state["active_modal"] = "none"
        st.session_state["active_notification_idx"] = None
        st.toast(f"Notification {idx + 1} regenerated.")
        st.rerun()


def sidebar_menu() -> str:
    libraries = load_libraries()
    template_count = sum(len(lib.get("templates", [])) for lib in libraries)
    try:
        is_connected = requests.get("http://localhost:11434", timeout=2).ok
    except requests.RequestException:
        is_connected = False

    nav_items = [
        "🏠 Dashboard",
        "✨ Generate",
        "🔍 Review",
        "🔄 Variants",
        "📚 Template Repository",
        "📊 Analytics",
    ]
    st.sidebar.markdown("## Notification Intelligence")
    st.sidebar.markdown('<div class="studio-nav-title">Sections</div>', unsafe_allow_html=True)
    for item in nav_items:
        is_active = st.session_state.get("current_page") == item
        btn_label = f"{'▌ ' if is_active else ''}{item}"
        if st.sidebar.button(btn_label, key=f"nav_{item}", use_container_width=True):
            st.session_state["current_page"] = item
    menu = st.session_state.get("current_page", "✨ Generate")
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Model: {MODEL_NAME}")
    st.sidebar.caption(f"Status: {'🟢 Ollama Connected' if is_connected else '🔴 Ollama Offline'}")
    st.sidebar.caption(f"Templates: {template_count} Saved")
    st.sidebar.caption(f"Libraries: {len(libraries)} Shows")
    return menu


def render_dashboard() -> None:
    st.markdown("## Dashboard")
    libraries = load_libraries()
    generations = load_json_list(GENERATIONS_FILE)
    template_count = sum(len(lib.get("templates", [])) for lib in libraries)
    generated_today = sum(1 for g in generations if g.get("timestamp", "").startswith(datetime.now().strftime("%Y-%m-%d")))
    show_counter: Dict[str, int] = {}
    for lib in libraries:
        show_counter[lib.get("show_name", "Unknown")] = len(lib.get("templates", []))
    most_used_show = max(show_counter, key=show_counter.get) if show_counter else "-"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Libraries", len(libraries))
    c2.metric("Total Templates", template_count)
    c3.metric("Generated Today", generated_today)
    c4.metric("Most Used Show", most_used_show)

    st.markdown("### Quick Actions")
    qa1, qa2, qa3 = st.columns(3)
    if qa1.button("Generate Notification", use_container_width=True):
        st.session_state["nav_override"] = "✨ Generate"
    if qa2.button("Review Notification", use_container_width=True):
        st.session_state["nav_override"] = "🔍 Review"
    if qa3.button("Open Repository", use_container_width=True):
        st.session_state["nav_override"] = "📚 Template Repository"

    st.markdown("### Recent Activity")
    recent_generations = list(reversed(generations[-5:]))
    if not recent_generations:
        st.markdown('<div class="empty-state">No activity yet. Generate your first notification.</div>', unsafe_allow_html=True)
    for item in recent_generations:
        st.markdown(
            f"""
            <div class="studio-card">
              <div><strong>{item.get("show_name", "Untitled Show")}</strong></div>
              <div class="soft-text">{item.get("timestamp", "-")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_notification_card(index: int, notification: Dict[str, str]) -> None:
    badge_color = {
        "Curiosity": "#2563eb",
        "FOMO": "#dc2626",
        "Emotional": "#7c3aed",
    }.get(notification["category"], "#0ea5e9")

    genres = st.session_state.get("last_generation_context", {}).get("genres", [])
    genre_badges = " ".join(
        [
            f'<span class="studio-badge" style="background:#334155;margin-left:6px;">{g}</span>'
            for g in genres
        ]
    )

    st.markdown(
        f"""
        <div class="studio-card">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <div><strong>Notification {index}</strong></div>
            <span class="studio-badge" style="background:{badge_color};">{notification['category']}</span>
          </div>
          <div style="margin-top:8px;">{genre_badges}</div>
          <div style="margin-top:10px;"><strong>Title:</strong> {notification['title']}</div>
          <div style="margin-top:6px;"><strong>Body:</strong> {notification['body']}</div>
          <div style="margin-top:6px;"><strong>Cta button:</strong> {notification['cta_button']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    b1, b2, b3 = st.columns(3)
    if b1.button("📋 Copy", key=f"copy_notif_{index}", use_container_width=True):
        copy_to_clipboard(build_notification_copy_text(index, notification))
        st.toast("✓ Copied to clipboard")
    if b2.button("💾 Save to Library", key=f"save_notif_{index}", use_container_width=True):
        open_modal("save_library", index - 1)
    if b3.button("🔄 Regenerate", key=f"regen_notif_{index}", use_container_width=True):
        open_modal("regenerate", index - 1)


def render_generate_page() -> None:
    st.markdown("## Generate Notifications")
    left, right = st.columns([1, 1.2], gap="large")

    with left:
        with st.form("generate_form"):
            show_name = st.text_input("Show Name", placeholder="e.g. Crime Files")
            genres = st.multiselect(
                "Multi-select Genre",
                options=["Revenge", "Drama", "Romance", "Crime", "Thriller", "Family", "Comedy"],
                default=[],
            )
            num_copies = st.number_input("Number of Copies", min_value=1, max_value=10, value=3, step=1)
            goal = st.text_input("Goal", placeholder="e.g. Episode starts")
            audience = st.text_input("Audience", placeholder="e.g. Hindi listeners, 18-35")
            custom_prompt = st.text_area("Prompt", placeholder="Tone, context, CTA preference...")
            submitted = st.form_submit_button("Generate Notifications", type="primary", use_container_width=True)

        if submitted:
            if num_copies < 1 or num_copies > 10:
                st.error("Number of Copies must be between 1 and 10.")
            elif not all([show_name.strip(), goal.strip(), audience.strip()]) or not genres:
                st.warning("Please fill Show Name, Genres, Goal, and Audience.")
            else:
                prompt = build_generation_prompt(
                    show_name=show_name,
                    genres=genres,
                    goal=goal,
                    audience=audience,
                    custom_prompt=custom_prompt,
                    num_copies=int(num_copies),
                )
                loading = st.empty()
                loading_messages = [
                    "✨ Generating your best notifications...",
                    "🧠 Analyzing audience intent...",
                    "🚀 Crafting high-performing copies...",
                    "🎯 Finding the strongest hooks...",
                    "⚡ Creating engaging notification variants...",
                ]
                selected_loading_message = random.choice(loading_messages)
                loading.markdown(
                    f"""
                    <div class="studio-card">
                        <div style="font-size:16px;font-weight:600;">{selected_loading_message}</div>
                        <div class="soft-text" style="margin-top:8px;">Preparing high-quality card outputs...</div>
                    </div>
                    <div class="studio-card"><div class="soft-text">▮▮▮▮▮</div></div>
                    <div class="studio-card"><div class="soft-text">▮▮▮▮▮</div></div>
                    <div class="studio-card"><div class="soft-text">▮▮▮▮▮</div></div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.spinner(" "):
                    result, error_message = call_ollama(prompt)
                loading.empty()
                if error_message:
                    st.error(error_message)
                    st.info("Please retry in a moment. If issue persists, ensure local model service is running.")
                else:
                    parsed = parse_notifications(result or "", int(num_copies))
                    if not parsed:
                        st.error("Model returned invalid JSON format. Please retry.")
                    else:
                        st.session_state["generated_notifications"] = parsed
                        st.session_state["last_generation_context"] = {
                            "show_name": show_name.strip(),
                            "genres": genres,
                            "goal": goal.strip(),
                            "audience": audience.strip(),
                            "custom_prompt": custom_prompt.strip(),
                            "num_copies": int(num_copies),
                        }
                        generations = load_json_list(GENERATIONS_FILE)
                        generations.append(
                            {
                                "timestamp": now_iso(),
                                "show_name": show_name.strip(),
                                "genres": genres,
                                "goal": goal.strip(),
                                "audience": audience.strip(),
                                "custom_prompt": custom_prompt.strip(),
                                "notifications": parsed,
                            }
                        )
                        save_json_list(GENERATIONS_FILE, generations)
                        st.toast(f"Generated {int(num_copies)} notifications.")

    with right:
        st.markdown("### Generated Results")
        generated = st.session_state.get("generated_notifications", [])
        if not generated:
            st.markdown(
                '<div class="empty-state">No notifications yet. Generate to see premium cards here.</div>',
                unsafe_allow_html=True,
            )
        for idx, notification in enumerate(generated, start=1):
            render_notification_card(idx, notification)

    if st.session_state.get("active_modal") == "save_library":
        save_to_library_dialog()
    elif st.session_state.get("active_modal") == "regenerate":
        regenerate_dialog()


def render_review_page() -> None:
    st.markdown("## Review")
    tab_review, tab_compare = st.tabs(["Review Copy", "Compare Variants"])

    with tab_review:
        notification_text = st.text_area(
            "Paste notification/copy to review",
            height=180,
            placeholder="Title: ...\nBody: ...\nCTA: ...",
            key="review_input_text",
        )
        if st.button("Review Copy", use_container_width=True, key="review_copy_btn"):
            if not notification_text.strip():
                st.warning("Please paste a notification first.")
            else:
                with st.spinner("✨ Analyzing notification quality..."):
                    raw, err = call_ollama_review(build_dimension_review_prompt(notification_text))
                llm_payload = parse_llm_dimensions(raw or "", notification_text)
                review = build_review_result(notification_text, llm_payload)
                st.session_state["last_review_result"] = review
                if err:
                    st.warning("Model insights unavailable. Scores computed with fallback dimensions.")

                reviews = load_json_list(REVIEWS_FILE)
                reviews.append(
                    {
                        "timestamp": now_iso(),
                        "input_copy": notification_text,
                        "review": review,
                    }
                )
                save_json_list(REVIEWS_FILE, reviews)

        if st.session_state.get("last_review_result"):
            render_review_dashboard(st.session_state["last_review_result"])

    with tab_compare:
        left, right = st.columns(2)
        with left:
            variant_a = st.text_area("Variant A", height=160, placeholder="Paste Variant A...", key="compare_variant_a")
        with right:
            variant_b = st.text_area("Variant B", height=160, placeholder="Paste Variant B...", key="compare_variant_b")

        if st.button("Compare Variants", use_container_width=True, key="compare_variants_btn"):
            if not variant_a.strip() or not variant_b.strip():
                st.warning("Please paste both Variant A and Variant B.")
            else:
                with st.spinner("🎯 Running head-to-head analysis..."):
                    raw, err = call_ollama_review(build_compare_variants_prompt(variant_a, variant_b))
                compare_payload = parse_compare_payload(raw or "", variant_a, variant_b)
                compare_result = build_compare_result(variant_a, variant_b, compare_payload)
                st.session_state["last_compare_result"] = compare_result
                if err:
                    st.warning("Comparison insights partially unavailable. Scores computed deterministically.")

        compare = st.session_state.get("last_compare_result")
        if compare:
            c1, c2 = st.columns(2)
            with c1:
                render_variant_compare_card(
                    "Variant A",
                    compare["variant_a"],
                    compare["winner"] == "Variant A",
                )
            with c2:
                render_variant_compare_card(
                    "Variant B",
                    compare["variant_b"],
                    compare["winner"] == "Variant B",
                )

            st.markdown("---")
            st.markdown(f"### Winner: **{compare['winner']}** 🏆")
            st.markdown(f"**Winner Analysis:** {compare.get('winner_analysis', '')}")
            for reason in compare.get("winner_reasons", [])[:4]:
                st.markdown(f"- {reason}")

            st.markdown("### Head-to-Head Insights")
            i1, i2 = st.columns(2)
            with i1:
                st.markdown("**Advantages of A**")
                for item in compare.get("advantages_a", [])[:4]:
                    st.markdown(f"- {item}")
                st.markdown("**What A can learn from B**")
                for item in compare.get("a_learns_from_b", [])[:4]:
                    st.markdown(f"- {item}")
            with i2:
                st.markdown("**Advantages of B**")
                for item in compare.get("advantages_b", [])[:4]:
                    st.markdown(f"- {item}")
                st.markdown("**What B can learn from A**")
                for item in compare.get("b_learns_from_a", [])[:4]:
                    st.markdown(f"- {item}")


def render_variants_page() -> None:
    st.markdown("## Variants")
    base_copy = st.text_area("Enter base copy", height=150, placeholder="New episode is live. Tap to watch now.")
    if st.button("Generate Variants", use_container_width=True):
        if not base_copy.strip():
            st.warning("Please enter a base copy first.")
            return
        with st.spinner("Generating variants..."):
            variants, err = call_ollama(build_variant_prompt(base_copy))
        if err:
            st.error(err)
            return
        st.text_area("Generated Variants", value=variants or "", height=420)


def template_matches_query(template: Dict[str, Any], query: str, show_name: str, genre: str) -> bool:
    q = query.lower()
    tags = " ".join(template.get("tags", []))
    genre_joined = genre if isinstance(genre, str) else " ".join(genre)
    return (
        q in show_name.lower()
        or q in genre_joined.lower()
        or q in template.get("notification_title", "").lower()
        or q in template.get("notification_body", "").lower()
        or q in tags.lower()
    )


def render_library_detail(library: Dict[str, Any]) -> None:
    st.markdown(f"### {library.get('library_name', library.get('show_name', 'Library'))}")
    st.caption(f"{len(library.get('templates', []))} templates")
    query = st.text_input("Search templates (show, text, tags, genre)")
    templates = library.get("templates", [])
    if query.strip():
        templates = [
            t
            for t in templates
            if template_matches_query(t, query.strip(), library.get("show_name", ""), library.get("genres", []))
        ]
    if not templates:
        st.markdown(
            '<div class="empty-state">No templates saved yet.<br>Generate and save your first notification.</div>',
            unsafe_allow_html=True,
        )
        return
    for template in templates:
        st.markdown(
            f"""
            <div class="studio-card">
              <div><strong>{template.get("notification_title", "")}</strong></div>
              <div style="margin-top:6px;">{template.get("notification_body", "")}</div>
              <div class="soft-text" style="margin-top:8px;">Tags: {", ".join(template.get("tags", []))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        if c1.button("Copy Template", key=f"copy_template_{template.get('id')}"):
            copy_to_clipboard(
                f"Title: {template.get('notification_title','')}\nBody: {template.get('notification_body','')}"
            )
            st.toast("Copied to Clipboard")
        if c2.button("Edit Template", key=f"edit_template_{template.get('id')}"):
            template["notification_title"] = st.text_input(
                "Edit title", value=template.get("notification_title", ""), key=f"edit_title_{template.get('id')}"
            )
            template["notification_body"] = st.text_area(
                "Edit body", value=template.get("notification_body", ""), key=f"edit_body_{template.get('id')}"
            )
        if c3.button("Delete Template", key=f"delete_template_{template.get('id')}"):
            library["templates"] = [t for t in library.get("templates", []) if t.get("id") != template.get("id")]
            library["updated_at"] = now_iso()
            libs = load_libraries()
            for i, lib in enumerate(libs):
                if lib.get("id") == library.get("id"):
                    libs[i] = library
            save_libraries(libs)
            st.toast("Template Deleted")
            st.rerun()


def render_repository_page() -> None:
    st.markdown("## Template Repository")
    libraries = load_libraries()
    if not libraries:
        st.markdown(
            '<div class="empty-state">No libraries saved yet.<br>Create one from Save to Library in Generate.</div>',
            unsafe_allow_html=True,
        )
        return

    if st.session_state.get("active_library_id"):
        active = get_library_by_id(libraries, st.session_state["active_library_id"])
        back_col, _ = st.columns([1, 6])
        if back_col.button("← Back", use_container_width=True):
            st.session_state["active_library_id"] = None
            st.rerun()
        if active:
            render_library_detail(active)
        return

    search_query = st.text_input("Search libraries and templates")
    cols = st.columns(3)
    filtered = libraries
    if search_query.strip():
        filtered = []
        for lib in libraries:
            genres_text = ", ".join(lib.get("genres", []))
            if search_query.lower() in lib.get("show_name", "").lower() or search_query.lower() in genres_text.lower():
                filtered.append(lib)
                continue
            matches_template = any(
                template_matches_query(t, search_query, lib.get("show_name", ""), lib.get("genres", []))
                for t in lib.get("templates", [])
            )
            if matches_template:
                filtered.append(lib)

    for i, lib in enumerate(filtered):
        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="studio-card">
                  <div style="font-size:12px;" class="soft-text">Show Poster</div>
                  <div style="margin-top:8px;"><strong>{lib.get("library_name", lib.get("show_name", "Unknown"))}</strong></div>
                  <div class="soft-text">Genres: {", ".join(lib.get("genres", []))}</div>
                  <div class="soft-text">Templates: {len(lib.get("templates", []))}</div>
                  <div class="soft-text">Created: {lib.get("created_at", "-")[:10]}</div>
                  <div class="soft-text">Updated: {lib.get("updated_at", "-")[:10]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            a1, a2, a3 = st.columns(3)
            if a1.button("Open", key=f"open_lib_{lib.get('id')}", use_container_width=True):
                st.session_state["active_library_id"] = lib.get("id")
                st.rerun()
            if a2.button("Edit", key=f"edit_lib_{lib.get('id')}", use_container_width=True):
                lib["description"] = st.text_input(
                    "Description", value=lib.get("description", ""), key=f"edit_desc_{lib.get('id')}"
                )
                lib["updated_at"] = now_iso()
                save_libraries(libraries)
                st.toast("Library updated")
            if a3.button("Delete", key=f"delete_lib_{lib.get('id')}", use_container_width=True):
                new_libs = [x for x in libraries if x.get("id") != lib.get("id")]
                save_libraries(new_libs)
                st.toast("Library deleted")
                st.rerun()


def render_analytics_placeholder() -> None:
    st.markdown("## Analytics")
    st.info("Coming Soon: CTR insights, pattern discovery, and top-performing templates.")


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    ensure_data_files()
    initialize_session_state()
    inject_modern_theme()

    st.markdown(
        """
        <div class="studio-header">
          <div style="font-size:26px;font-weight:700;">Notification Intelligence</div>
          <div class="soft-text">AI-powered Notification Studio for Kuku TV & Kuku FM</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    menu = sidebar_menu()
    override = st.session_state.pop("nav_override", None)
    if override:
        st.session_state["current_page"] = override
        menu = override

    if menu == "🏠 Dashboard":
        render_dashboard()
    elif menu == "✨ Generate":
        render_generate_page()
    elif menu == "🔍 Review":
        render_review_page()
    elif menu == "🔄 Variants":
        render_variants_page()
    elif menu == "📚 Template Repository":
        render_repository_page()
    elif menu == "📊 Analytics":
        render_analytics_placeholder()
    else:
        render_generate_page()


if __name__ == "__main__":
    main()
