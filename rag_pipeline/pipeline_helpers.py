# from __future__ import annotations

# import logging
# from typing import Any, Dict, List, Optional, Sequence, Set

# from .memory import Memory
# from .pipeline_constants import (
#     ACKNOWLEDGEMENT_PHRASES,
#     ACKNOWLEDGEMENT_TOKENS,
#     ALNUM_APOS_RE,
#     ALNUM_RE,
#     GENERIC_DIRECT_REQUEST_FILLERS,
#     GENERIC_PRODUCT_TOKENS,
#     NON_INFORMATIVE_TOKENS,
# )


# def recommendation_key(product: Dict[str, Any]) -> Optional[str]:
#     sku = str(
#         product.get("sku")
#         or product.get("SKU")
#         or product.get("product_id")
#         or product.get("id")
#         or ""
#     ).strip()
#     if sku:
#         return sku.lower()
#     title = str(product.get("title") or product.get("name") or "").strip().lower()
#     brand = str(product.get("brand") or "").strip().lower()
#     if title or brand:
#         return f"{brand}::{title}"
#     try:
#         return str(product)
#     except Exception:
#         return None


# def looks_like_direct_product_request(user_q: str) -> bool:
#     if not user_q:
#         return False
#     lowered = user_q.lower()
#     triggers = [
#         "do you have",
#         "have you got",
#         "looking for",
#         "searching for",
#         "trying to find",
#         "want",
#         "need",
#         "show me",
#         "get me",
#         "find me",
#     ]
#     if not any(trigger in lowered for trigger in triggers):
#         return False
#     tokens = [tok for tok in ALNUM_RE.findall(lowered) if tok not in NON_INFORMATIVE_TOKENS]
#     if len(tokens) < 2:
#         return False
#     informative_tokens = [
#         tok
#         for tok in tokens
#         if tok not in GENERIC_PRODUCT_TOKENS and tok not in GENERIC_DIRECT_REQUEST_FILLERS
#     ]
#     return bool(informative_tokens)


# def is_detail_followup_query(user_q: str) -> bool:
#     if not user_q:
#         return False
#     lowered = user_q.strip().lower()
#     if not lowered:
#         return False
#     detail_keywords = [
#         "price",
#         "cost",
#         "how much",
#         "discount",
#         "sale",
#         "deal",
#         "rating",
#         "ratings",
#         "review",
#         "reviews",
#         "ingredient",
#         "ingredients",
#         "benefit",
#         "benefits",
#         "usage",
#         "use it",
#         "apply it",
#         "how to apply",
#         "how to use",
#         "size",
#         "ml",
#         "oz",
#         "available",
#         "stock",
#         "shade",
#         "color options",
#     ]
#     return any(keyword in lowered for keyword in detail_keywords)


# def is_acknowledgement(user_q: str) -> bool:
#     if not user_q:
#         return False
#     lowered = user_q.strip().lower()
#     if not lowered:
#         return False
#     if lowered in ACKNOWLEDGEMENT_PHRASES:
#         return True
#     tokens = ALNUM_APOS_RE.findall(lowered)
#     if not tokens:
#         return False
#     return all(tok in ACKNOWLEDGEMENT_TOKENS for tok in tokens)


# def filter_seen_recommendations(
#     recommendations: List[Dict[str, Any]],
#     cat_key: str,
#     memory: Memory,
#     *,
#     preserve_first: bool = False,
# ) -> List[Dict[str, Any]]:
#     if not recommendations or cat_key == "general":
#         return recommendations

#     seen_skus = memory.get_seen_skus(cat_key)
#     if not seen_skus:
#         return recommendations

#     filtered: List[Dict[str, Any]] = []
#     seen_set = set(seen_skus)

#     for rec in recommendations:
#         sku = (
#             rec.get("sku")
#             or rec.get("SKU")
#             or rec.get("product_id")
#             or rec.get("id")
#         )
#         key = str(sku).strip().lower() if sku else None
#         if key and key in seen_set:
#             continue
#         filtered.append(rec)

#     if filtered:
#         return filtered

#     if not preserve_first:
#         return recommendations

#     unique: List[Dict[str, Any]] = []
#     seen_keys: Set[str] = set()
#     for rec in recommendations:
#         key = str(
#             rec.get("sku")
#             or rec.get("SKU")
#             or rec.get("product_id")
#             or rec.get("id")
#             or ""
#         ).strip().lower()
#         if key in seen_keys:
#             continue
#         seen_keys.add(key)
#         unique.append(rec)
#     return unique


# def slim_recommendations_for_history(
#     recommendations: List[Dict[str, Any]]
# ) -> List[Dict[str, Any]]:
#     slimmed: List[Dict[str, Any]] = []
#     for rec in recommendations:
#         if not isinstance(rec, dict):
#             continue
#         features = rec.get("features") or []
#         if isinstance(features, str):
#             features = [features]
#         slimmed.append(
#             {
#                 "title": rec.get("title") or rec.get("name"),
#                 "sku": rec.get("sku") or rec.get("id") or rec.get("product_id"),
#                 "features": features,
#             }
#         )
#     return slimmed


# def rag_history_for_prompt(recent_rag_results: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
#     history: List[Dict[str, Any]] = []
#     for entry in list(recent_rag_results):
#         recs = []
#         for prod in entry.get("recommendations", [])[:3]:
#             if not isinstance(prod, dict):
#                 continue
#             features = prod.get("features") or []
#             recs.append({
#                 "sku": prod.get("sku"),
#                 "title": prod.get("title") or prod.get("name"),
#                 "features": features,
#             })
#         history.append({
#             "queries": entry.get("queries", []),
#             "category": entry.get("category"),
#             "top_matches": recs,
#         })
#     return history


# def recent_user_queries(memory: Memory, limit: int) -> List[str]:
#     queries: List[str] = []
#     for turn in reversed(memory.conversation_history):
#         if turn.get("role") != "user":
#             continue
#         text = (turn.get("text") or "").strip()
#         if not text:
#             continue
#         queries.append(text)
#         if len(queries) >= limit:
#             break
#     return list(reversed(queries))


# def recent_conversation(memory: Memory, max_turns: int, truncate: int = 160, skip_latest_user: bool = False) -> str:
#     lines: List[str] = []
#     skipped_user = False
#     for turn in reversed(memory.conversation_history[-max_turns:]):
#         role = turn.get("role")
#         if role not in {"user", "assistant"}:
#             continue
#         if skip_latest_user and not skipped_user and role == "user":
#             skipped_user = True
#             continue
#         text = (turn.get("text") or "").strip()
#         if truncate and len(text) > truncate:
#             text = text[:truncate] + "..."
#         lines.append(f"{role}: {text}")
#     return "\n".join(lines)


# def recent_recommendations_fallback(
#     recent_rag_results: Sequence[Dict[str, Any]],
#     limit: int = 10,
# ) -> List[Dict[str, Any]]:
#     deduped: List[Dict[str, Any]] = []
#     seen: Set[str] = set()
#     for entry in reversed(recent_rag_results):
#         for prod in entry.get("recommendations", []):
#             if not isinstance(prod, dict):
#                 continue
#             sku = str(prod.get("sku") or prod.get("id") or prod.get("product_id") or "").strip().lower()
#             title_key = str(prod.get("title") or prod.get("name") or "").strip().lower()
#             feature_key = "::".join((prod.get("features") or [])[:2]) if isinstance(prod.get("features"), list) else ""
#             key = sku or f"{title_key}::{feature_key}"
#             if key in seen:
#                 continue
#             seen.add(key)
#             deduped.append(prod)
#             if len(deduped) >= limit:
#                 return deduped
#     return deduped



from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Set

from .memory import Memory
from .pipeline_constants import (
    ACKNOWLEDGEMENT_PHRASES,
    ACKNOWLEDGEMENT_TOKENS,
    ALNUM_APOS_RE,
    ALNUM_RE,
    GENERIC_DIRECT_REQUEST_FILLERS,
    GENERIC_PRODUCT_TOKENS,
    NON_INFORMATIVE_TOKENS,
)


def recommendation_key(product: Dict[str, Any]) -> Optional[str]:
    sku = str(
        product.get("sku")
        or product.get("SKU")
        or product.get("product_id")
        or product.get("id")
        or ""
    ).strip()
    if sku:
        return sku.lower()
    title = str(product.get("title") or product.get("name") or "").strip().lower()
    brand = str(product.get("brand") or "").strip().lower()
    if title or brand:
        return f"{brand}::{title}"
    try:
        return str(product)
    except Exception:
        return None


def looks_like_direct_product_request(user_q: str) -> bool:
    if not user_q:
        return False
    lowered = user_q.lower()
    triggers = [
        "do you have",
        "have you got",
        "looking for",
        "searching for",
        "trying to find",
        "want",
        "need",
        "show me",
        "get me",
        "find me",
    ]
    if not any(trigger in lowered for trigger in triggers):
        return False
    tokens = [tok for tok in ALNUM_RE.findall(lowered) if tok not in NON_INFORMATIVE_TOKENS]
    if len(tokens) < 2:
        return False
    informative_tokens = [
        tok
        for tok in tokens
        if tok not in GENERIC_PRODUCT_TOKENS and tok not in GENERIC_DIRECT_REQUEST_FILLERS
    ]
    return bool(informative_tokens)


def is_detail_followup_query(user_q: str) -> bool:
    if not user_q:
        return False
    lowered = user_q.strip().lower()
    if not lowered:
        return False
    detail_keywords = [
        "price",
        "cost",
        "how much",
        "discount",
        "sale",
        "deal",
        "rating",
        "ratings",
        "review",
        "reviews",
        "ingredient",
        "ingredients",
        "benefit",
        "benefits",
        "usage",
        "use it",
        "apply it",
        "how to apply",
        "how to use",
        "size",
        "ml",
        "oz",
        "available",
        "stock",
        "shade",
        "color options",
    ]
    return any(keyword in lowered for keyword in detail_keywords)


def is_acknowledgement(user_q: str) -> bool:
    if not user_q:
        return False
    lowered = user_q.strip().lower()
    if not lowered:
        return False
    if lowered in ACKNOWLEDGEMENT_PHRASES:
        return True
    tokens = ALNUM_APOS_RE.findall(lowered)
    if not tokens:
        return False
    return all(tok in ACKNOWLEDGEMENT_TOKENS for tok in tokens)


def filter_seen_recommendations(
    recommendations: List[Dict[str, Any]],
    cat_key: str,
    memory: Memory,
    *,
    preserve_first: bool = False,
) -> List[Dict[str, Any]]:
    if not recommendations or cat_key == "general":
        return recommendations

    seen_skus = memory.get_seen_skus(cat_key)
    if not seen_skus:
        return recommendations

    filtered: List[Dict[str, Any]] = []
    seen_set = set(seen_skus)

    for rec in recommendations:
        sku = (
            rec.get("sku")
            or rec.get("SKU")
            or rec.get("product_id")
            or rec.get("id")
        )
        key = str(sku).strip().lower() if sku else None
        if key and key in seen_set:
            continue
        filtered.append(rec)

    if filtered:
        return filtered

    if not preserve_first:
        return recommendations

    unique: List[Dict[str, Any]] = []
    seen_keys: Set[str] = set()
    for rec in recommendations:
        key = str(
            rec.get("sku")
            or rec.get("SKU")
            or rec.get("product_id")
            or rec.get("id")
            or ""
        ).strip().lower()
        if key in seen_keys:
            continue
        seen_keys.add(key)
        unique.append(rec)
    return unique


def slim_recommendations_for_history(
    recommendations: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    slimmed: List[Dict[str, Any]] = []
    for rec in recommendations:
        if not isinstance(rec, dict):
            continue
        features = rec.get("features") or []
        if isinstance(features, str):
            features = [features]
        slimmed.append(
            {
                "title": rec.get("title") or rec.get("name"),
                "sku": rec.get("sku") or rec.get("id") or rec.get("product_id"),
                "features": features,
            }
        )
    return slimmed


def rag_history_for_prompt(recent_rag_results: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    history: List[Dict[str, Any]] = []
    for entry in list(recent_rag_results):
        recs = []
        for prod in entry.get("recommendations", [])[:3]:
            if not isinstance(prod, dict):
                continue
            features = prod.get("features") or []
            recs.append({
                "sku": prod.get("sku"),
                "title": prod.get("title") or prod.get("name"),
                "features": features,
            })
        history.append({
            "queries": entry.get("queries", []),
            "category": entry.get("category"),
            "top_matches": recs,
        })
    return history


def recent_user_queries(memory: Memory, limit: int) -> List[str]:
    queries: List[str] = []
    for turn in reversed(memory.conversation_history):
        if turn.get("role") != "user":
            continue
        text = (turn.get("text") or "").strip()
        if not text:
            continue
        queries.append(text)
        if len(queries) >= limit:
            break
    return list(reversed(queries))


def recent_conversation(
    memory: Memory,
    max_turns: int,
    truncate: int = 160,
    skip_latest_user: bool = False,
) -> str:
    """
    Build recent conversation text for the LLM.

    Uses:
      - Global rolling summary over all past windows.
      - Unsummarized tail buffer managed by Memory (16-turn algo).

    Memory side:
      - Before first summary: buffer contains all turns.
      - After summary at 16 turns: summary is updated, buffer is reduced to
        the configured bridge turns from that window (default 3).
      - Then buffer grows again (3, 4, ... 16), summarize again, and so on.

    Summary is appended after the recent turns so the freshest dialogue stays first.
    """

    summary_line: Optional[str] = None

    # 1) Inject global summary (if available)
    try:
        if hasattr(memory, "get_conversation_summary"):
            summary = memory.get_conversation_summary()
            if summary:
                s = summary.strip()
                if truncate and len(s) > truncate:
                    s = s[:truncate] + "..."
                summary_line = f"older conversation turn's summary: {s}"
    except Exception:
        # Never kill prompt on summary failure
        pass

    # If caller explicitly passes <= 0, just return summary
    if max_turns <= 0:
        return summary_line or ""

    # 2) Use the summary buffer as the raw recent turns
    try:
        if hasattr(memory, "get_summary_buffer"):
            turns_source = memory.get_summary_buffer() or []
        else:
            # Fallback to full history only if buffer API is missing
            turns_source = memory.conversation_history
    except Exception:
        turns_source = memory.conversation_history

    lines: List[str] = []
    skipped_user = False
    count = 0

    # Iterate newest -> oldest, but cap at max_turns without slicing
    for turn in reversed(turns_source):
        if count >= max_turns:
            break

        role = turn.get("role")
        if role not in {"user", "assistant"}:
            continue

        if skip_latest_user and not skipped_user and role == "user":
            skipped_user = True
            continue

        text = (turn.get("text") or "").strip()
        if not text:
            continue

        if truncate and len(text) > truncate:
            text = text[:truncate] + "..."

        lines.append(f"{role}: {text}")
        count += 1

    if summary_line:
        lines.append(summary_line)

    return "\n".join(lines)




def recent_recommendations_fallback(
    recent_rag_results: Sequence[Dict[str, Any]],
    limit: int = 10,
) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for entry in reversed(recent_rag_results):
        for prod in entry.get("recommendations", []):
            if not isinstance(prod, dict):
                continue
            sku = str(prod.get("sku") or prod.get("id") or prod.get("product_id") or "").strip().lower()
            title_key = str(prod.get("title") or prod.get("name") or "").strip().lower()
            feature_key = "::".join((prod.get("features") or [])[:2]) if isinstance(prod.get("features"), list) else ""
            key = sku or f"{title_key}::{feature_key}"
            if key in seen:
                continue
            seen.add(key)
            deduped.append(prod)
            if len(deduped) >= limit:
                return deduped
    return deduped
