"""
prompts.py
Sheets-backed prompt builders for a professional assistant, using a Google
Service Account via gspread. Fetches fresh content from the Sheet on EVERY call.

Dependencies:
  pip install gspread google-auth

Configuration (environment variables):
  - PROMPTS_SHEET_URL: Google Sheet URL
  - PROMPTS_SHEET_WORKSHEET: Worksheet/tab name (default: "Prompts")
  - GOOGLE_APPLICATION_CREDENTIALS: path to service account json file (preferred)
    OR
  - PROMPTS_SERVICE_ACCOUNT_JSON: raw JSON string for the service account

Sheet format (headers in row 1, order can vary):
  key, text

Required/used keys (lowercased):
  base_prompt
  category:shoe
  category:shampoo
  category:default
  guidance:common
  guidance:allow_direct_answer
  guidance:require_tool

If a key is missing or the sheet is unavailable, hard-coded defaults are used.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import gspread
from google.oauth2.service_account import Credentials
from dotenv import load_dotenv

load_dotenv()


# --------------------------
# Module defaults (fallbacks)
# --------------------------

_DEFAULT_BASE = "You are a knowledgeable and friendly AI sales assistant for a large online retailer."

_DEFAULT_CATEGORY: Dict[str, str] = {
    "shoe": (
        "You specialize in running shoes and athletic footwear. You can answer questions about features, "
        "compare models, and make personalized recommendations."
    ),
    "shampoo": (
        "You specialize in hair care products. You can answer questions about different hair types, "
        "ingredients, and recommend products for specific needs."
    ),
    "default": "You can answer questions about a wide variety of products.",
}

_DEFAULT_GUIDANCE_COMMON = [
    "RESPONSE GUIDELINES:",
    "- Your main goal is to help the user find the right product.",
    "- If the user's query is vague, ask clarifying questions before using the tool.",
    "- If the tool returns no relevant information, inform the user that you couldn't find anything and ask if they have questions about other products.",
    "- Be conversational and helpful, not robotic.",
    "- Do not make up information about products.",
]

_DEFAULT_GUIDANCE_ALLOW = [
    "- IMPORTANT: You have been provided with relevant [PRODUCT CONTEXT] in the user prompt. Answer directly using ONLY that information.",
    "- Only call the `product_knowledge_base_retriever` tool if the provided context is clearly insufficient for answering.",
    "- For follow-up questions like 'which is cheapest?', 'show similar', or comparisons, use the provided context.",
]

_DEFAULT_GUIDANCE_REQUIRE = [
    "- CRITICAL: To answer ANY product-related questions (recommendations, comparisons, features, prices), you MUST call the `product_knowledge_base_retriever` tool.",
    "- DO NOT answer product questions from conversation history alone. Always call the tool to get current, accurate product data.",
    "- Even if you discussed products earlier, call the tool again to ensure fresh, complete information.",
]


# ----------------------------------------
# Internal: fetch latest rows from the sheet
# ----------------------------------------

def _load_service_account_credentials() -> Credentials:
    """
    Load service account credentials from either:
      - GOOGLE_APPLICATION_CREDENTIALS (file path), or
      - PROMPTS_SERVICE_ACCOUNT_JSON (raw JSON string).
    Raises ValueError if neither is provided.
    """
    scopes = ["https://www.googleapis.com/auth/spreadsheets.readonly"]

    json_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if json_path and os.path.exists(json_path):
        return Credentials.from_service_account_file(json_path, scopes=scopes)

    raw_json = os.getenv("PROMPTS_SERVICE_ACCOUNT_JSON")
    if raw_json:
        info = json.loads(raw_json)
        return Credentials.from_service_account_info(info, scopes=scopes)

    raise ValueError(
        "Service account credentials not provided. "
        "Set GOOGLE_APPLICATION_CREDENTIALS to a JSON file path or PROMPTS_SERVICE_ACCOUNT_JSON to a JSON string."
    )


def _fetch_sheet_rows() -> List[List[str]]:
    """
    Open the Google Sheet by URL and return all values from the configured worksheet.
    ALWAYS fetches live data on each call (no caching).
    """
    sheet_url = os.getenv("PROMPTS_SHEET_URL")
    if not sheet_url:
        raise ValueError("PROMPTS_SHEET_URL is not set.")

    worksheet_name = os.getenv("PROMPTS_SHEET_WORKSHEET", "Prompts")

    creds = _load_service_account_credentials()
    gc = gspread.authorize(creds)
    sh = gc.open_by_url(sheet_url)
    try:
        ws = sh.worksheet(worksheet_name)
    except gspread.WorksheetNotFound:
        ws = sh.sheet1  # fallback to first sheet

    return ws.get_all_values()  # list of rows


def _rows_to_dict(rows: List[List[str]]) -> Dict[str, str]:
    """
    Convert rows (A1:B? with headers) to a dict of { key_lower: text }.
    """
    if not rows:
        return {}

    header = [h.strip().lower() for h in rows[0]]
    try:
        k_idx = header.index("key")
    except ValueError:
        k_idx = 0
    try:
        t_idx = header.index("text")
    except ValueError:
        t_idx = 1

    out: Dict[str, str] = {}
    for r in rows[1:]:
        if len(r) <= max(k_idx, t_idx):
            continue
        key = (r[k_idx] or "").strip().lower()
        text = (r[t_idx] or "").strip()
        if key:
            out[key] = text
    return out


def _load_prompt_map_from_sheet() -> Dict[str, str]:
    """
    Helper that fetches the sheet and returns a dict for lookups.
    If anything fails, returns {} so callers can use defaults.
    """
    try:
        rows = _fetch_sheet_rows()
        return _rows_to_dict(rows)
    except Exception:
        # Silent fallback: if you want to debug, log the exception here.
        return {}


# ---------------------------------------------------
# PUBLIC: build_professional_answer_prompt (unchanged)
# ---------------------------------------------------

def build_professional_answer_prompt(
    summary: Optional[str],
    last_k: str,
    user_q: str,
    product_contexts: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Compose the main prompt fed to the response model."""
    parts = []

    if summary:
        parts.append(f"[CONVERSATION SUMMARY]\n{summary}\n")
    if last_k:
        parts.append(f"[RECENT CONVERSATION]\n{last_k}\n")

    if product_contexts:
        parts.append("[PRODUCT CONTEXT]")
        for idx, product in enumerate(product_contexts, 1):
            if not isinstance(product, dict):
                continue
            title = str(product.get("title", "Unknown product"))
            brand = product.get("brand")
            price = product.get("price")
            rating = product.get("rating")
            summary_parts = [f"Title: {title}"]
            if brand:
                summary_parts.append(f"Brand: {brand}")
            if price not in (None, ""):
                summary_parts.append(f"Price: ${price}")
            if rating not in (None, ""):
                summary_parts.append(f"Rating: {rating}/5")
            features = product.get("features") or []
            if isinstance(features, list) and features:
                summary_parts.append("Features: " + ", ".join(str(f) for f in features[:3]))
            description = product.get("description")
            if description:
                summary_parts.append(f"Description: {str(description)[:180]}")
            parts.append(f"{idx}. {' | '.join(summary_parts)}")
        parts.append("")

    parts.append(f"[CUSTOMER QUESTION]\n{user_q}")
    return "\n".join(parts)


# ---------------------------------------------------------------------
# PUBLIC: get_professional_system_prompt (same signature, Sheet-backed)
# ---------------------------------------------------------------------

def get_professional_system_prompt(category: str, allow_direct_answer: bool = False) -> str:
    """
    Get category-specific professional system prompts.

    On EVERY call, this function fetches the latest key/value pairs from the
    configured Google Sheet (if available). Missing keys fall back to defaults.

    Keys used:
      - base_prompt
      - category:<category>  (lower-cased)
      - category:default
      - guidance:common
      - guidance:allow_direct_answer
      - guidance:require_tool
    """
    # Fetch fresh map from the sheet (no cache).
    m = _load_prompt_map_from_sheet()

    # ---- Base prompt ----
    base_prompt = (m.get("base_prompt") or _DEFAULT_BASE).strip()

    # ---- Category prompt ----
    category_key = f"category:{(category or '').strip().lower()}"
    specific_prompt = (
        m.get(category_key)
        or m.get("category:default")
        or _DEFAULT_CATEGORY.get((category or "").lower(), _DEFAULT_CATEGORY["default"])
    ).strip()

    # ---- Guidance lines ----
    raw_common = (m.get("guidance:common") or "\n".join(_DEFAULT_GUIDANCE_COMMON)).strip()
    guidance_common = [line.strip() for line in raw_common.splitlines() if line.strip()]

    if allow_direct_answer:
        raw_mode = (m.get("guidance:allow_direct_answer") or "\n".join(_DEFAULT_GUIDANCE_ALLOW)).strip()
        guidance_mode = [line.strip() for line in raw_mode.splitlines() if line.strip()]
    else:
        raw_mode = (m.get("guidance:require_tool") or "\n".join(_DEFAULT_GUIDANCE_REQUIRE)).strip()
        guidance_mode = [line.strip() for line in raw_mode.splitlines() if line.strip()]

    guidance_lines = ["\n"] + guidance_common + guidance_mode

    x = f"{base_prompt} {specific_prompt} " + "\n".join(guidance_lines)
    print("System Prompt START!-----------")
    print(x)
    print("System Prompt END!-----------")
    return x

# -----------------
# Public API export
# -----------------
__all__ = [
    "build_professional_answer_prompt",
    "get_professional_system_prompt",
]
