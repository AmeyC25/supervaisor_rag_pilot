from __future__ import annotations

import re
from typing import Dict, Set

# Core thresholds and limits
CONTEXT_REUSE_SIM_THRESHOLD = 0.78
CONTEXT_REUSE_RECENCY_SECONDS = 15 * 60
CLARIFICATION_CONFIDENCE_THRESHOLD = 0.55  # Threshold below which to ask clarifying questions
MAX_CLARIFICATION_QUESTIONS = 3

DIRECT_MATCH_HIGH_SCORE = 8.0
DIRECT_MATCH_MEDIUM_SCORE = 5.0
RECENT_PRODUCT_MIN_CONFIDENCE = 0.6

# Token vocabularies
NON_INFORMATIVE_TOKENS: Set[str] = {
    "skincare",
    "haircare",
    "makeup",
    "fragrance",
    "product",
    "products",
    "looking",
    "look",
    "need",
    "want",
    "search",
    "find",
    "show",
    "give",
    "recommend",
    "recommendation",
    "suggest",
    "suggestions",
    "help",
    "i",
    "im",
    "i'm",
    "am",
    "hey",
    "hi",
    "hello",
    "hiya",
    "dry",
    "scalp",
    "itch",
    "itchy",
    "hydration",
    "hydrating",
    "sensitive",
    "sensitivity",
    "something",
    "anything",
    "thing",
    "items",
    "item",
    "please",
}

GENERIC_PRODUCT_TOKENS: Set[str] = {
    "skincare",
    "skin",
    "haircare",
    "hair",
    "makeup",
    "cosmetics",
    "fragrance",
    "perfume",
    "cologne",
    "shampoo",
    "conditioner",
    "serum",
    "cleanser",
    "toner",
    "essence",
    "mask",
    "scrub",
    "cream",
    "lotion",
    "moisturizer",
    "moisturiser",
    "oil",
    "balm",
    "spray",
    "mist",
    "gel",
    "wash",
    "body",
    "face",
    "blush",
    "bronzer",
    "highlighter",
    "foundation",
    "concealer",
    "powder",
    "palette",
    "eyeshadow",
    "lipstick",
    "lip",
    "lips",
    "lipgloss",
    "lipstain",
    "liner",
    "mascara",
    "primer",
    "brow",
    "kit",
    "set",
}

GENERIC_DIRECT_REQUEST_FILLERS: Set[str] = {
    "for",
    "to",
    "a",
    "an",
    "the",
    "some",
    "any",
    "my",
    "me",
    "please",
    "one",
}

ACKNOWLEDGEMENT_TOKENS: Set[str] = {
    "yes",
    "yeah",
    "yep",
    "yup",
    "sure",
    "ok",
    "okay",
    "alright",
    "cool",
    "great",
    "thanks",
    "thank",
    "thankyou",
    "awesome",
    "sounds",
    "good",
    "perfect",
    "fine",
    "yess",
    "indeed",
    "pls",
    "please",
}

ACKNOWLEDGEMENT_PHRASES: Set[str] = {
    "yes",
    "yes please",
    "yes sure",
    "yes thanks",
    "yes thank you",
    "yeah",
    "yeah please",
    "yeah sure",
    "yep",
    "yep thanks",
    "yup",
    "sure",
    "sure thanks",
    "ok",
    "ok thanks",
    "okay",
    "okay thanks",
    "alright",
    "sounds good",
    "sounds great",
    "sounds perfect",
    "great",
    "great thanks",
    "thank you",
    "thanks",
    "cool",
    "cool thanks",
}

# Precompiled regex patterns for hot paths
ALNUM_RE = re.compile(r"[a-z0-9]+")
ALNUM_APOS_RE = re.compile(r"[a-z0-9']+")
ALPHA_RE = re.compile(r"[A-Za-z]+")

# Option thresholds
DEFAULT_OPTION_THRESHOLD = 0.45
TOPIC_THRESHOLD_OVERRIDES: Dict[str, Dict[str, float]] = {
    "skincare": {
        "skin_type": 0.52,
        "product_focus": 0.48,
        "skin_goal": 0.48,
    },
    "haircare": {
        "product_focus": 0.48,
        "hair_goal": 0.48,
    },
    "makeup": {
        "product_focus": 0.50,
        "finish_preference": 0.48,
    },
    "fragrance": {
        "audience": 0.48,
        "scent_profile": 0.48,
        "format": 0.48,
        "budget": 0.46,
        "usage": 0.46,
        "use_case": 0.46,
    },
}

NO_KB_ANSWER = (
    "I checked our product knowledge base but couldn't find anything on that yet. "
    "Feel free to ask about another item or provide more details."
)

PRODUCTS_FILE = "product.json"
