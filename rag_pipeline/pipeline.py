from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple, Set, Sequence

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from enhanced_knowledge_base import ProductDoc, create_comprehensive_knowledge_base

from .cache import SemanticCache
from .config import (
    MODEL_EMBED,
    MODEL_MAIN,
    MODEL_SMALL,
    RAW_TURNS_KEPT,
    SUMMARIZE_THRESHOLD_TOKENS,
    TOPK_PASSAGES,
    TOPK_RETRIEVE,
    PIPELINE_LOG_LEVEL,
    USE_UNIFIED_CONTROLLER,
    model_config,
)
from .index import Doc, EnhancedVectorIndex
from .knowledge import load_product_docs_from_json
from .llm import llm_generate, llm_generate_with_tools, summarize_text
from .local_embeddings import embed_text
from .memory import CachedToolContext, Memory
from .performance import performance_profiler
from .prompts import build_professional_answer_prompt, get_professional_system_prompt
from .providers import openai_client
from .semantic import classify_category_nlp, classify_intent
from .tools import tool_executor, tool_registry
from .utils import token_count, cosine
from .recommendation_system import ProductRecommendationSystem
from .canvas_agent import generate_canvas_spec
from .unified_classifier import UnifiedClassifier


CONTEXT_REUSE_SIM_THRESHOLD = 0.78
CONTEXT_REUSE_RECENCY_SECONDS = 15 * 60
CLARIFICATION_CONFIDENCE_THRESHOLD = 0.55  # Threshold below which to ask clarifying questions
MAX_CLARIFICATION_QUESTIONS = 3

DIRECT_MATCH_HIGH_SCORE = 8.0
DIRECT_MATCH_MEDIUM_SCORE = 5.0
RECENT_PRODUCT_MIN_CONFIDENCE = 0.6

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
rec_system = ProductRecommendationSystem(
    "not-set",  # Won't error if not set
    PRODUCTS_FILE
)
tool_registry.add_tool_dependencies({"rec_system": rec_system, "TOPK_RETRIEVE": TOPK_RETRIEVE})


logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s | pipeline | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
logger.setLevel(PIPELINE_LOG_LEVEL)


@dataclass
class ClarificationQuestion:
    id: str
    topic: str
    text: str
    options: List[str] = field(default_factory=list)
    required: bool = True
    priority: int = 100
    source: str = "structured"


@dataclass
class ClarificationFlowState:
    category: str
    original_query: str
    intent: str
    metrics: Dict[str, Any]
    questions: List[ClarificationQuestion]
    answers: Dict[str, str] = field(default_factory=dict)
    current_index: int = 0
    awaiting_index: Optional[int] = None
    created_at: float = field(default_factory=time.time)
    question_lookup: Dict[str, ClarificationQuestion] = field(init=False)

    def __post_init__(self) -> None:
        self.question_lookup = {question.topic: question for question in self.questions}


@dataclass
class ClarificationAnswerResult:
    response: Optional[Dict[str, Any]] = None
    new_query: Optional[str] = None
    classification_override: Optional[Tuple[str, float, Dict[str, Any]]] = None
    resume_category: Optional[str] = None
    preference_summary: Optional[str] = None


class EnhancedPipeline:
    """End-to-end retrieval augmented generation pipeline with clarification support."""

    def __init__(self, index: EnhancedVectorIndex, cache: SemanticCache, memory: Memory):
        self.index = index
        self.cache = cache
        self.memory = memory
        # Load store_json once
        try:
            with open(os.path.join(os.path.dirname(__file__), "..", "product.json"), "r", encoding="utf-8") as f:
                self.store_json = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self.store_json = {}
        self.query_stopwords = self._load_query_stopwords()
        self.clarification_templates = self._build_clarification_templates()
        self.preference_labels = self._build_preference_labels()
        self.active_clarification: Optional[ClarificationFlowState] = None
        self.option_embedding_cache: Dict[str, np.ndarray] = {}
        self.preference_matchers = self._prepare_preference_matchers()
        self.placement_index = self._build_placement_index()
        self.unified_classifier: Optional[UnifiedClassifier] = UnifiedClassifier() if USE_UNIFIED_CONTROLLER else None

    def _normalize_category_key(self, value: Optional[str]) -> Optional[str]:
        if not value:
            return None
        lower = value.strip().lower()
        replacements = {
            "hair care": "haircare",
            "hair-care": "haircare",
            "beauty tools": "beauty_tools",
            "beauty-tools": "beauty_tools",
        }
        normalized = replacements.get(lower)
        if normalized:
            return normalized
        return lower.replace(" ", "_")

    def _build_preference_labels(self) -> Dict[str, str]:
        return {
            "audience": "Audience",
            "scent_profile": "Scent profile",
            "format": "Format",
            "use_case": "Use case",
            "product_focus": "Product focus",
            "skin_goal": "Skin goal",
            "skin_type": "Skin type",
            "hair_goal": "Hair concern",
            "hair_type": "Hair type",
            "finish_preference": "Finish preference",
            "budget": "Budget",
            "usage": "Usage context",
            "concern": "Concern",
            "category": "Category",
            "tool_type": "Tool type",
            "usage_area": "Usage area",
        }

    @staticmethod
    def _score_to_confidence(score: float) -> float:
        if score <= 0:
            return 0.0
        return min(1.0, score / DIRECT_MATCH_HIGH_SCORE)

    def _is_generic_query_tokens(self, tokens: Sequence[str]) -> bool:
        candidate_tokens: List[str] = []
        for tok in tokens:
            if not tok:
                continue
            if tok in self.query_stopwords:
                continue
            candidate_tokens.append(tok)
        if not candidate_tokens:
            return False
        for tok in candidate_tokens:
            if tok not in GENERIC_PRODUCT_TOKENS and tok not in NON_INFORMATIVE_TOKENS:
                return False
        return True

    @staticmethod
    def _recommendation_key(product: Dict[str, Any]) -> Optional[str]:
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
            return json.dumps(product, sort_keys=True)
        except Exception:
            return str(id(product))

    def _resolve_direct_product(
        self,
        signals: Dict[str, Any],
        user_query: str,
        category_hint: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        queries: List[str] = []
        sku_hint = signals.get("sku")
        title_hint = str(signals.get("title") or "").strip()
        brand_hint = str(signals.get("brand") or "").strip()
        if sku_hint:
            queries.append(str(sku_hint))
        if title_hint and brand_hint:
            queries.append(f"{brand_hint} {title_hint}")
        if title_hint:
            queries.append(title_hint)
        if brand_hint and not title_hint:
            queries.append(brand_hint)
        queries.append(user_query)

        normalized_sku = str(sku_hint or "").strip().lower()
        seen_queries: Set[str] = set()

        for raw_query in queries:
            query = (raw_query or "").strip()
            if not query:
                continue
            key = query.lower()
            if key in seen_queries:
                continue
            seen_queries.add(key)

            for candidate in self._lookup_product_via_tool(query, category_hint, num_results=5):
                candidate_sku = str(candidate.get("sku") or candidate.get("id") or "").strip().lower()
                candidate_title = str(candidate.get("title") or candidate.get("name") or "").strip().lower()
                candidate_brand = str(candidate.get("brand") or "").strip().lower()

                if normalized_sku and candidate_sku == normalized_sku:
                    return candidate
                if title_hint and title_hint.lower() in candidate_title:
                    if not brand_hint or not candidate_brand or brand_hint.lower() in candidate_brand:
                        return candidate
                if brand_hint and not title_hint and brand_hint.lower() in candidate_brand:
                    return candidate
                if not normalized_sku and not title_hint and not brand_hint:
                    return candidate
        return None

    def _apply_direct_product_selection(
        self,
        product: Dict[str, Any],
        category_hint: Optional[str],
        confidence: float,
        metrics: Dict[str, Any],
        current_category: Optional[str],
        require_confirmation: bool = False,
        source: str = "controller",
    ) -> Tuple[Optional[str], float]:
        resolved_category = self._category_for_memory(product.get("category")) or self._category_for_memory(category_hint)
        confidence = max(0.0, min(1.0, confidence))
        score = confidence * DIRECT_MATCH_HIGH_SCORE

        if require_confirmation or confidence < 0.75:
            metrics["candidate_product_info"] = product
            metrics["candidate_product_score"] = score
            metrics["candidate_product_category"] = resolved_category
            metrics.pop("direct_product_info", None)
            metrics.pop("direct_product_category", None)
            metrics.pop("direct_product_match", None)
        else:
            metrics.pop("candidate_product_info", None)
            metrics.pop("candidate_product_score", None)
            metrics.pop("candidate_product_category", None)
            metrics["direct_product_match"] = True
            metrics["direct_product_info"] = product
            if resolved_category and resolved_category != "general":
                metrics["direct_product_category"] = resolved_category
                current_category = resolved_category
            if resolved_category:
                metrics["recent_category"] = resolved_category
            metrics["clarification_completed"] = True
            metrics["controller_requested_clarification"] = False
            metrics["direct_product_confidence"] = confidence
            if resolved_category and resolved_category != "general":
                self.memory.set_last_product(
                    resolved_category,
                    product,
                    confidence=self._score_to_confidence(score),
                    source=source,
                )
        return current_category, max(confidence, metrics.get("controller_category_confidence") or 0.0)

    def _looks_like_direct_product_request(self, user_q: str) -> bool:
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
        tokens = [tok for tok in re.findall(r"[a-z0-9]+", lowered) if tok not in NON_INFORMATIVE_TOKENS]
        if len(tokens) < 2:
            return False
        informative_tokens = [
            tok
            for tok in tokens
            if tok not in GENERIC_PRODUCT_TOKENS and tok not in GENERIC_DIRECT_REQUEST_FILLERS
        ]
        return bool(informative_tokens)

    def _is_detail_followup_query(self, user_q: str) -> bool:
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

    def _is_acknowledgement(self, user_q: str) -> bool:
        if not user_q:
            return False
        lowered = user_q.strip().lower()
        if not lowered:
            return False
        if lowered in ACKNOWLEDGEMENT_PHRASES:
            return True
        tokens = re.findall(r"[a-z0-9']+", lowered)
        if not tokens:
            return False
        for tok in tokens:
            if tok not in ACKNOWLEDGEMENT_TOKENS:
                return False
        return True

    def _ensure_recommendation_coverage(
        self,
        base: Sequence[Dict[str, Any]],
        user_query: str,
        category: Optional[str],
        minimum: int,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        seen: Set[str] = set()

        def add_items(items: Sequence[Dict[str, Any]]) -> None:
            for item in items:
                if not isinstance(item, dict):
                    continue
                key = self._recommendation_key(item)
                if key is None:
                    continue
                title_text = str(item.get("title") or item.get("name") or "").strip()
                brand_text = str(item.get("brand") or "").strip()
                if not title_text and not brand_text:
                    continue
                if key in seen:
                    continue
                seen.add(key)
                results.append(item if item in base else dict(item))

        add_items(base)
        if len(results) >= minimum:
            return results

        if rec_system is None:
            return results

        normalized_category = self._category_for_memory(category)
        fetch_targets: List[Optional[str]] = [normalized_category]
        if normalized_category and normalized_category != "general":
            fetch_targets.append(None)

        request_size = max(minimum * 2, minimum + 3)
        for target in fetch_targets:
            try:
                extra = rec_system.get_recommendations(
                    user_query=user_query,
                    num_recommendations=request_size,
                    fast_mode=True,
                    category=target,
                )
            except Exception as exc:
                logger.debug("recommendation expansion failed category=%s error=%s", target, exc)
                continue
            add_items(extra.get("recommendations") or [])
            if len(results) >= minimum:
                break

        return results

    @staticmethod
    def _default_section_for_category(category: Optional[str]) -> Optional[str]:
        mapping = {
            "haircare": "F1-HAIRCARE",
            "skincare": "F1-SKINCARE",
            "makeup": "F1-MAKEUP",
            "fragrance": "F1-FRAGRANCE",
        }
        return mapping.get((category or "").lower())

    def _enforce_display_canvas(
        self,
        canvas_spec: Optional[Dict[str, Any]],
        recommendations: List[Dict[str, Any]],
        category: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        if not recommendations:
            return canvas_spec

        highlighted: List[Dict[str, Any]] = []
        seen_highlight: Set[str] = set()
        for rec in recommendations:
            sku_raw = rec.get("sku") or rec.get("SKU") or rec.get("product_id")
            if sku_raw:
                sku_str = str(sku_raw)
            else:
                key = self._recommendation_key(rec)
                sku_str = key if key else f"item-{len(highlighted) + 1}"
            if sku_str in seen_highlight:
                continue
            seen_highlight.add(sku_str)
            item = {"sku": sku_str}
            placement = self.placement_index.get(sku_str)
            if placement:
                item["position"] = placement.get("position")
                item["label"] = placement.get("position_label")
            highlighted.append(item)
            if len(highlighted) >= 5:
                break

        fallback_props: Dict[str, Any] = {
            "section_id": self._default_section_for_category(category) or "F1-SKINCARE",
            "highlighted": highlighted[:5],
        }

        if not isinstance(canvas_spec, dict):
            return {"component": "Display", "props": fallback_props}

        component = canvas_spec.get("component")
        props = canvas_spec.setdefault("props", {})
        if not isinstance(props, dict):
            props = {}
            canvas_spec["props"] = props

        existing_highlighted = props.get("highlighted")
        if (
            component != "Display"
            or not isinstance(existing_highlighted, list)
            or len(existing_highlighted) < min(len(highlighted), 5)
        ):
            return {"component": "Display", "props": fallback_props}

        if "section_id" not in props or not props["section_id"]:
            props["section_id"] = fallback_props["section_id"]

        return canvas_spec

    def _controller_conversation_summary(self, limit: int = 6) -> str:
        history = self.memory.conversation_history[-limit:]
        if not history:
            return "No prior conversation."
        lines: List[str] = []
        for turn in reversed(history):
            role = turn.get("role", "")
            text = turn.get("text", "")
            lines.append(f"{role}: {text}")
        return "\n".join(lines)

    def _controller_preference_snapshot(self) -> Dict[str, Dict[str, str]]:
        snapshot: Dict[str, Dict[str, str]] = {}
        for cat, state in self.memory.by_cat.items():
            if getattr(state, "preferences", None):
                snapshot[cat] = dict(state.preferences)
        return snapshot

    def _controller_recent_product_titles(self, limit: int = 4) -> List[str]:
        titles: List[str] = []
        for state in self.memory.by_cat.items():
            cat, cat_state = state
            for entry in getattr(cat_state, "recent_products", []):
                title = (
                    entry.product.get("title")
                    or entry.product.get("name")
                    or entry.product.get("sku")
                )
                if title and title not in titles:
                    titles.append(title)
                if len(titles) >= limit:
                    break
            if len(titles) >= limit:
                break
        return titles

    def _build_clarification_templates(self) -> Dict[str, List[Dict[str, Any]]]:
        templates: Dict[str, List[Dict[str, Any]]] = {}
        questions_section = (self.store_json or {}).get("questions") or {}

        topic_overrides = {
            "skincare_q1": "product_focus",
            "skincare_q2": "skin_goal",
            "haircare_q1": "product_focus",
            "haircare_q2": "hair_goal",
            "makeup_q1": "product_focus",
            "makeup_q2": "finish_preference",
            "fragrance_q1": "scent_profile",
            "fragrance_q2": "format",
            "tools_q1": "tool_type",
            "tools_q2": "usage_area",
        }

        for display_cat, question_list in questions_section.items():
            cat_key = self._normalize_category_key(display_cat)
            if not cat_key:
                continue
            cat_templates = templates.setdefault(cat_key, [])
            for idx, question in enumerate(question_list):
                qid = question.get("id") or f"{cat_key}_q{idx + 1}"
                topic = topic_overrides.get(qid, question.get("topic", qid))
                cat_templates.append(
                    {
                        "id": qid,
                        "topic": topic,
                        "text": question.get("text", ""),
                        "options": list(question.get("options", [])),
                        "required": True,
                        "priority": idx + 1,
                        "source": "structured",
                    }
                )

        extras: Dict[str, List[Dict[str, Any]]] = {
            "fragrance": [
                {
                    "id": "fragrance_audience",
                    "topic": "audience",
                    "text": "Are you shopping for a fragrance that's more for men, women, or something unisex?",
                    "options": ["Men", "Women", "Unisex", "Not sure"],
                    "required": True,
                    "priority": 0,
                    "source": "structured",
                },
                {
                    "id": "fragrance_use_case",
                    "topic": "use_case",
                    "text": "When do you plan to wear this fragrance? Daily, special occasions, gifting, or something else?",
                    "options": ["Everyday", "Evenings", "Gifting", "Not sure"],
                    "required": False,
                    "priority": 5,
                    "source": "structured",
                },
            ],
            "skincare": [
                {
                    "id": "skincare_skin_type",
                    "topic": "skin_type",
                    "text": "What is your skin type? For example: dry, oily, combination, sensitive, or normal.",
                    "options": ["Dry", "Oily", "Combination", "Sensitive", "Normal", "Not sure"],
                    "required": True,
                    "priority": 0,
                    "source": "structured",
                },
            ],
            "haircare": [
                {
                    "id": "haircare_hair_type",
                    "topic": "hair_type",
                    "text": "What is your hair type or texture? For example: straight, wavy, curly, coily.",
                    "options": ["Straight", "Wavy", "Curly", "Coily", "Not sure"],
                    "required": False,
                    "priority": 0,
                    "source": "structured",
                },
            ],
            "makeup": [
                {
                    "id": "makeup_skin_type",
                    "topic": "skin_type",
                    "text": "Do you have a skin type preference we should consider for makeup? Dry, oily, combination, sensitive, or normal?",
                    "options": ["Dry", "Oily", "Combination", "Sensitive", "Normal", "Not sure"],
                    "required": False,
                    "priority": 0,
                    "source": "structured",
                },
            ],
        }

        for cat_key, extra_questions in extras.items():
            cat_templates = templates.setdefault(cat_key, [])
            existing_topics = {tpl["topic"] for tpl in cat_templates}
            for question in extra_questions:
                if question["topic"] in existing_topics:
                    continue
                cat_templates.append(question)

        for template_list in templates.values():
            template_list.sort(key=lambda item: item.get("priority", 100))

        self._inject_product_derived_options(templates)
        return templates

    def _inject_product_derived_options(self, templates: Dict[str, List[Dict[str, Any]]]) -> None:
        products = (self.store_json or {}).get("products", [])
        if not products:
            return

        for product in products:
            cat_key = self._category_for_memory(product.get("category"))
            if cat_key not in templates:
                continue

            product_type = str(product.get("product_type") or "").strip()
            title = str(product.get("title") or "").strip()

            if product_type:
                self._ensure_template_option(templates, cat_key, "product_focus", product_type)
                lowered = product_type.lower()
                if "shampoo" in lowered:
                    self._ensure_template_option(templates, cat_key, "product_focus", "Shampoo")
                if "conditioner" in lowered:
                    self._ensure_template_option(templates, cat_key, "product_focus", "Conditioner")
                if "serum" in lowered and cat_key != "skincare":
                    self._ensure_template_option(templates, cat_key, "product_focus", "Serum")
            if title:
                lowered_title = title.lower()
                if "shampoo" in lowered_title:
                    self._ensure_template_option(templates, cat_key, "product_focus", "Shampoo")
                if "conditioner" in lowered_title:
                    self._ensure_template_option(templates, cat_key, "product_focus", "Conditioner")

    def _ensure_template_option(
        self,
        templates: Dict[str, List[Dict[str, Any]]],
        cat_key: str,
        topic: str,
        option_value: str,
    ) -> None:
        option_value = option_value.strip()
        if not option_value:
            return
        template_list = templates.get(cat_key)
        if not template_list:
            return
        for template in template_list:
            if template.get("topic") != topic:
                continue
            options = template.setdefault("options", [])
            if option_value not in options:
                options.append(option_value)
            return

    def _prepare_preference_matchers(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        matchers: Dict[str, Dict[str, Dict[str, Any]]] = {}

        for cat_key, templates in self.clarification_templates.items():
            cat_map = matchers.setdefault(cat_key, {})
            topic_thresholds = TOPIC_THRESHOLD_OVERRIDES.get(cat_key, {})
            for template in templates:
                topic = template.get("topic")
                if not topic:
                    continue
                options = [opt for opt in template.get("options", []) if opt]
                threshold = topic_thresholds.get(topic, DEFAULT_OPTION_THRESHOLD)
                cfg = cat_map.setdefault(topic, {"phrases": {}, "threshold": threshold})
                cfg["threshold"] = max(cfg.get("threshold", threshold), threshold)
                for option in options:
                    phrase_set = cfg["phrases"].setdefault(option, set())
                    phrase_set.add(option.strip())
                    for variant in self._expand_option_variants(option):
                        phrase_set.add(variant)

        self._augment_matchers_with_products(matchers)

        for cat_map in matchers.values():
            for cfg in cat_map.values():
                cfg["phrases"] = {
                    value: sorted({phrase for phrase in phrases if phrase})
                    for value, phrases in cfg.get("phrases", {}).items()
                }
                cfg.setdefault("threshold", DEFAULT_OPTION_THRESHOLD)

        return matchers

    def _build_placement_index(self) -> Dict[str, Dict[str, Any]]:
        index: Dict[str, Dict[str, Any]] = {}
        placements = (self.store_json or {}).get("placements", [])
        for placement in placements:
            section_id = placement.get("section_id")
            for cell in placement.get("grid", []):
                sku = str(cell.get("sku") or "").strip()
                if not sku:
                    continue
                index[sku] = {
                    "section_id": section_id,
                    "position": cell.get("position"),
                    "position_label": cell.get("position_label") or cell.get("position"),
                }
        return index

    def _expand_option_variants(self, option: str) -> Set[str]:
        variants: Set[str] = set()
        if not option:
            return variants

        lower = option.strip().lower()
        if not lower:
            return variants

        variants.add(lower)
        normalized = re.sub(r"[^a-z0-9]+", " ", lower).strip()
        if normalized:
            variants.add(normalized)

        parts = re.split(r"[\/|,;]+", lower)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            variants.add(part)
            normalized_part = re.sub(r"[^a-z0-9]+", " ", part).strip()
            if normalized_part:
                variants.add(normalized_part)

        if "(" in lower and ")" in lower:
            prefix, _, suffix = lower.partition("(")
            suffix = suffix.rstrip(")")
            prefix = prefix.strip()
            for token in re.split(r"[\/|,;]+", suffix):
                token = token.strip()
                if not token:
                    continue
                variants.add(token)
                normalized_token = re.sub(r"[^a-z0-9]+", " ", token).strip()
                if normalized_token:
                    variants.add(normalized_token)
                if prefix:
                    combined = f"{prefix} {token}".strip()
                    variants.add(combined)
                    combined_norm = re.sub(r"[^a-z0-9]+", " ", combined).strip()
                    if combined_norm:
                        variants.add(combined_norm)

        for value in list(variants):
            compact = value.replace(" ", "")
            if compact:
                variants.add(compact)
            if value.endswith("s") and len(value) > 3:
                variants.add(value[:-1])
            elif len(value) > 2:
                variants.add(f"{value}s")

        return {variant for variant in variants if variant}

    def _augment_matchers_with_products(self, matchers: Dict[str, Dict[str, Dict[str, Any]]]) -> None:
        products = (self.store_json or {}).get("products", [])
        if not products:
            return

        def extract_product_phrases(product: Dict[str, Any]) -> Set[str]:
            phrases: Set[str] = set()

            def add_text(value: Any) -> None:
                if not value:
                    return
                raw = str(value).lower()
                for fragment in re.split(r"[\n,;/|]+", raw):
                    fragment = fragment.strip()
                    if not fragment:
                        continue
                    normalized = re.sub(r"[^a-z0-9 ]+", " ", fragment).strip()
                    if not normalized:
                        continue
                    if 0 < len(normalized.split()) <= 6:
                        phrases.add(normalized)
                    for token in normalized.split():
                        if len(token) >= 3:
                            phrases.add(token)

            add_text(product.get("title"))
            add_text(product.get("name"))
            add_text(product.get("product_type"))
            add_text(product.get("category"))
            add_text(product.get("brand"))
            for tag in product.get("tags") or []:
                add_text(tag)
            for feature in product.get("features") or []:
                add_text(feature)
            metadata = product.get("metadata") or {}
            for field in ("features", "benefits"):
                for value in metadata.get(field) or []:
                    add_text(value)
            add_text(product.get("description"))
            add_text(product.get("meta_keywords"))

            return {phrase for phrase in phrases if phrase}

        for product in products:
            cat_key = self._category_for_memory(product.get("category"))
            if cat_key == "general" or cat_key not in matchers:
                continue

            descriptors = extract_product_phrases(product)
            if not descriptors:
                continue

            descriptor_text = " ".join(sorted(descriptors))
            descriptor_emb = self._get_text_embedding(descriptor_text)
            if descriptor_emb is None:
                continue

            cat_map = matchers.get(cat_key, {})
            for topic, cfg in cat_map.items():
                options = list(cfg.get("phrases", {}).keys())
                if not options:
                    continue

                threshold = cfg.get("threshold", DEFAULT_OPTION_THRESHOLD)
                best_option = None
                best_score = threshold
                for option in options:
                    opt_emb = self._get_text_embedding(option)
                    if opt_emb is None:
                        continue
                    score = cosine(descriptor_emb, opt_emb)
                    if score > best_score:
                        best_score = score
                        best_option = option

                if best_option:
                    phrase_set = cfg["phrases"].setdefault(best_option, set())
                    for phrase in descriptors:
                        phrase_set.add(phrase)

    def _load_query_stopwords(self) -> Set[str]:
        """
        Load stopwords used to strip conversational filler from product lookup queries.
        Uses a configurable resource file with a conservative fallback set.
        """
        fallback_words = {
            "a",
            "about",
            "above",
            "after",
            "again",
            "against",
            "all",
            "am",
            "an",
            "and",
            "any",
            "are",
            "aren't",
            "as",
            "at",
            "be",
            "because",
            "been",
            "before",
            "being",
            "below",
            "between",
            "both",
            "but",
            "by",
            "can",
            "could",
            "couldn't",
            "did",
            "didn't",
            "do",
            "does",
            "doesn't",
            "doing",
            "don't",
            "down",
            "during",
            "each",
            "few",
            "for",
            "from",
            "further",
            "had",
            "hadn't",
            "has",
            "hasn't",
            "have",
            "haven't",
            "having",
            "he",
            "he'd",
            "he'll",
            "he's",
            "her",
            "here",
            "here's",
            "hers",
            "herself",
            "him",
            "himself",
            "his",
            "how",
            "how's",
            "i",
            "i'd",
            "i'll",
            "i'm",
            "i've",
            "if",
            "in",
            "into",
            "is",
            "isn't",
            "it",
            "it's",
            "its",
            "itself",
            "let's",
            "me",
            "more",
            "most",
            "mustn't",
            "my",
            "myself",
            "no",
            "nor",
            "not",
            "of",
            "off",
            "on",
            "once",
            "only",
            "or",
            "other",
            "ought",
            "our",
            "ours",
            "ourselves",
            "out",
            "over",
            "own",
            "same",
            "she",
            "she'd",
            "she'll",
            "she's",
            "should",
            "shouldn't",
            "so",
            "some",
            "such",
            "than",
            "that",
            "that's",
            "the",
            "their",
            "theirs",
            "them",
            "themselves",
            "then",
            "there",
            "there's",
            "these",
            "they",
            "they'd",
            "they'll",
            "they're",
            "they've",
            "this",
            "those",
            "through",
            "to",
            "too",
            "under",
            "until",
            "up",
            "very",
            "was",
            "wasn't",
            "we",
            "we'd",
            "we'll",
            "we're",
            "we've",
            "were",
            "weren't",
            "what",
            "what's",
            "when",
            "when's",
            "where",
            "where's",
            "which",
            "while",
            "who",
            "who's",
            "whom",
            "why",
            "why's",
            "with",
            "won't",
            "would",
            "wouldn't",
            "you",
            "you'd",
            "you'll",
            "you're",
            "you've",
            "your",
            "yours",
            "yourself",
            "yourselves",
        }

        stopwords: Set[str] = set()
        resource_path = os.path.join(os.path.dirname(__file__), "resources", "query_stopwords.txt")

        if os.path.exists(resource_path):
            try:
                with open(resource_path, "r", encoding="utf-8") as handle:
                    for line in handle:
                        entry = line.strip().lower()
                        if not entry or entry.startswith("#"):
                            continue
                        stopwords.add(entry)
            except OSError as exc:
                logger.warning("query_stopwords: failed to read %s (%s)", resource_path, exc)

        stopwords.update(fallback_words)
        return stopwords

    def _lookup_product_via_tool(
        self,
        query: str,
        category_hint: Optional[str] = None,
        num_results: int = 5,
    ) -> List[Dict[str, Any]]:
        if not query or rec_system is None:
            return []
        try:
            response = rec_system.get_recommendations(
                user_query=query,
                num_recommendations=max(1, num_results),
                fast_mode=True,
                category=category_hint,
            )
        except Exception as exc:
            logger.debug("direct_product: tool lookup failed query=%s error=%s", query, exc)
            return []
        recs = response.get("recommendations") or []
        return [rec for rec in recs if isinstance(rec, dict)]

    def _resolve_direct_product(
        self,
        signals: Dict[str, Any],
        user_query: str,
        category_hint: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        queries: List[str] = []
        sku_hint = signals.get("sku")
        title_hint = str(signals.get("title") or "").strip()
        brand_hint = str(signals.get("brand") or "").strip()
        if sku_hint:
            queries.append(str(sku_hint))
        if title_hint and brand_hint:
            queries.append(f"{brand_hint} {title_hint}")
        if title_hint:
            queries.append(title_hint)
        if brand_hint and not title_hint:
            queries.append(brand_hint)
        queries.append(user_query)

        seen_queries: Set[str] = set()
        normalized_sku = str(sku_hint or "").strip().lower()
        for raw_query in queries:
            query = (raw_query or "").strip()
            if not query:
                continue
            key = query.lower()
            if key in seen_queries:
                continue
            seen_queries.add(key)

            for candidate in self._lookup_product_via_tool(query, category_hint, num_results=5):
                candidate_sku = str(candidate.get("sku") or candidate.get("id") or "").strip().lower()
                candidate_title = str(candidate.get("title") or candidate.get("name") or "").strip().lower()
                candidate_brand = str(candidate.get("brand") or "").strip().lower()

                if normalized_sku and candidate_sku == normalized_sku:
                    return candidate
                if title_hint and title_hint.lower() in candidate_title:
                    if not brand_hint or not candidate_brand or brand_hint.lower() in candidate_brand:
                        return candidate
                if brand_hint and not title_hint and brand_hint.lower() in candidate_brand:
                    return candidate
                if not normalized_sku and not title_hint and not brand_hint:
                    return candidate
        return None

    def _rank_products_by_name_similarity(
        self,
        user_q: str,
        products: List[Dict[str, Any]],
        metrics: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Order products by semantic similarity between the query and product naming."""

        if not products:
            return []
        if len(products) == 1:
            return list(products)

        query_text = user_q.strip()
        if not query_text:
            return list(products)

        query_emb = self._get_text_embedding(query_text)
        if query_emb is None:
            return list(products)

        def build_candidate_text(product: Dict[str, Any]) -> str:
            parts: List[str] = []
            for key in ("brand", "title", "name", "product_type"):
                value = product.get(key)
                if value:
                    parts.append(str(value))
            if not parts:
                sku = (
                    product.get("sku")
                    or product.get("product_id")
                    or product.get("id")
                    or product.get("SKU")
                )
                if sku:
                    parts.append(str(sku))
            return " ".join(parts).strip()

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for product in products:
            candidate_text = build_candidate_text(product)
            if not candidate_text:
                continue
            candidate_emb = self._get_text_embedding(candidate_text)
            if candidate_emb is None:
                continue
            similarity = cosine(query_emb, candidate_emb)
            scored.append((similarity, product))

        if not scored:
            return list(products)

        scored.sort(key=lambda item: item[0], reverse=True)
        ranked: List[Dict[str, Any]] = [product for _, product in scored]
        seen_ids = {id(product) for product in ranked}

        for product in products:
            if id(product) not in seen_ids:
                ranked.append(product)
                seen_ids.add(id(product))

        if metrics is not None and scored:
            top_similarity = float(scored[0][0])
            metrics["top_name_similarity"] = top_similarity
            top_product = ranked[0]
            metrics["top_name_similarity_title"] = (
                top_product.get("title")
                or top_product.get("name")
                or top_product.get("sku")
            )

        return ranked

    def _category_for_memory(self, category: Optional[str]) -> str:
        normalized = self._normalize_category_key(category)
        return normalized if normalized else "general"

    def _structured_questions_for_category(self, category: Optional[str]) -> List[ClarificationQuestion]:
        cat_key = self._category_for_memory(category)
        templates = self.clarification_templates.get(cat_key, [])
        questions: List[ClarificationQuestion] = []
        for template in templates:
            topic = template.get("topic")
            if topic and self.memory.has_preference(cat_key, topic):
                continue
            questions.append(
                ClarificationQuestion(
                    id=template.get("id", f"{cat_key}_q{len(questions) + 1}"),
                    topic=topic or template.get("id", "general"),
                    text=template.get("text", ""),
                    options=list(template.get("options", [])),
                    required=template.get("required", True),
                    priority=template.get("priority", 100),
                    source=template.get("source", "structured"),
                )
            )
        return questions

    def _reprioritize_by_focus(
        self,
        recommendations: List[Dict[str, Any]],
        category: Optional[str],
    ) -> List[Dict[str, Any]]:
        if not recommendations:
            return recommendations

        cat_key = self._category_for_memory(category)
        if not cat_key or cat_key == "general":
            return recommendations

        preferences = self.memory.get_preferences(cat_key)
        if not preferences:
            return recommendations

        focus_value = preferences.get("product_focus") or preferences.get("concern")
        if not focus_value:
            return recommendations

        focus_tokens = {token.strip().lower() for token in focus_value.split() if token}
        if not focus_tokens:
            return recommendations

        matched: List[Dict[str, Any]] = []
        unmatched: List[Dict[str, Any]] = []

        for rec in recommendations:
            haystack_parts: List[str] = []
            title = rec.get("title") or rec.get("name")
            if title:
                haystack_parts.append(str(title))
            product_type = rec.get("product_type")
            if product_type:
                haystack_parts.append(str(product_type))
            tags = rec.get("tags")
            if isinstance(tags, list):
                haystack_parts.extend(str(tag) for tag in tags if tag)
            haystack = " ".join(haystack_parts).lower()
            if not haystack:
                unmatched.append(rec)
                continue

            if any(token in haystack for token in focus_tokens):
                matched.append(rec)
            else:
                unmatched.append(rec)

        if not matched:
            return recommendations

        reordered: List[Dict[str, Any]] = []
        seen_ids: Set[int] = set()
        for group in (matched, unmatched):
            for rec in group:
                rec_id = id(rec)
                if rec_id in seen_ids:
                    continue
                seen_ids.add(rec_id)
                reordered.append(rec)

        return reordered

    def _deprioritize_recent_products(
        self,
        recommendations: List[Dict[str, Any]],
        category: Optional[str],
    ) -> List[Dict[str, Any]]:
        if not recommendations:
            return recommendations

        cat_key = self._category_for_memory(category)
        if cat_key == "general":
            return recommendations

        state = self.memory.get(cat_key)
        recent_entries = getattr(state, "recent_products", []) or []
        if not recent_entries:
            return recommendations

        recent_skus: List[str] = []
        for entry in recent_entries:
            sku = (
                entry.product.get("sku")
                or entry.product.get("SKU")
                or entry.product.get("product_id")
                or entry.product.get("id")
            )
            if not sku:
                continue
            sku_str = str(sku).strip().lower()
            if sku_str and sku_str not in recent_skus:
                recent_skus.append(sku_str)
            if len(recent_skus) >= 8:
                break

        if not recent_skus:
            return recommendations

        reordered: List[Dict[str, Any]] = []
        seen_ids: Set[int] = set()

        def sku_key(rec: Dict[str, Any]) -> Optional[str]:
            value = (
                rec.get("sku")
                or rec.get("SKU")
                or rec.get("product_id")
                or rec.get("id")
            )
            if not value:
                return None
            return str(value).strip().lower()

        for rec in recommendations:
            key = sku_key(rec)
            if key and key in recent_skus:
                continue
            rec_id = id(rec)
            if rec_id in seen_ids:
                continue
            seen_ids.add(rec_id)
            reordered.append(rec)

        for rec in recommendations:
            rec_id = id(rec)
            if rec_id in seen_ids:
                continue
            seen_ids.add(rec_id)
            reordered.append(rec)

        return reordered

    def _filter_seen_recommendations(
        self,
        recommendations: List[Dict[str, Any]],
        category: Optional[str],
        *,
        preserve_first: bool = False,
    ) -> List[Dict[str, Any]]:
        if not recommendations:
            return recommendations

        cat_key = self._category_for_memory(category)
        if cat_key == "general":
            return recommendations

        seen_skus = self.memory.get_seen_skus(cat_key)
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

        # allow at least first unseen if everything filtered; pick next after removing duplicates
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

    def _missing_required_topics(self, category: Optional[str]) -> List[str]:
        cat_key = self._category_for_memory(category)
        if cat_key == "general":
            return []
        templates = self.clarification_templates.get(cat_key, [])
        preferences = self.memory.get_preferences(cat_key)
        missing: List[str] = []
        for template in templates:
            topic = template.get("topic")
            if not topic or not template.get("required", True):
                continue
            value = preferences.get(topic)
            if value:
                continue
            missing.append(topic)
        return missing

    def _get_text_embedding(self, text: str) -> Optional[np.ndarray]:
        if not text:
            return None
        cached = self.option_embedding_cache.get(text)
        if cached is not None:
            return cached

        vec = embed_text(text)
        if vec is None and openai_client is not None:
            try:
                res = openai_client.embeddings.create(input=[text], model=MODEL_EMBED)
                vec = res.data[0].embedding
            except Exception:
                vec = None

        if vec is None:
            return None
        arr = np.array(vec, dtype=np.float32)
        self.option_embedding_cache[text] = arr
        return arr

    def _semantic_option_match(
        self,
        source_text: str,
        options: List[str],
        min_similarity: float = 0.40,
    ) -> Optional[str]:
        if not source_text or not options:
            return None

        source_emb = self._get_text_embedding(source_text)
        if source_emb is None:
            return None

        best_option: Optional[str] = None
        best_score = min_similarity

        for option in options:
            opt_emb = self._get_text_embedding(option)
            if opt_emb is None:
                continue
            score = cosine(source_emb, opt_emb)
            if score > best_score:
                best_score = score
                best_option = option

        return best_option

    def _should_accept_value(
        self,
        topic: str,
        value: str,
        token_set: Set[str],
        informative_tokens: Set[str],
    ) -> bool:
        lowered_value_tokens = {
            token
            for token in re.findall(r"[a-zA-Z]+", value.lower())
            if len(token) > 2
        }
        if not lowered_value_tokens:
            return False

        if topic == "product_focus":
            if not informative_tokens:
                return False
            if lowered_value_tokens & informative_tokens:
                return True
            return False

        if lowered_value_tokens & informative_tokens:
            return True
        if lowered_value_tokens & token_set:
            return True

        return not topic.startswith("skin_")

    def _extract_text_segments(self, text: str) -> List[str]:
        cleaned = (text or "").strip().lower()
        if not cleaned:
            return []
        segments: List[str] = [cleaned]
        tokens = re.findall(r"[a-zA-Z]+", cleaned)
        max_window = min(4, len(tokens))
        for window in range(1, max_window + 1):
            for i in range(len(tokens) - window + 1):
                phrase = " ".join(tokens[i:i + window])
                if len(phrase) >= 3:
                    segments.append(phrase)
        seen: List[str] = []
        for seg in segments:
            if seg not in seen:
                seen.append(seg)
        return seen

    def _build_display_props(self, recommendations: List[Dict[str, Any]]) -> Dict[str, Any]:
        props: Dict[str, Any] = {}
        if not recommendations:
            return props

        highlighted: List[Dict[str, Any]] = []
        section_id: Optional[str] = None
        for rec in recommendations:
            sku_raw = rec.get("sku") or rec.get("SKU") or rec.get("product_id")
            if not sku_raw:
                continue
            sku = str(sku_raw)
            placement = self.placement_index.get(sku)
            if not placement:
                continue
            section_id = placement.get("section_id") or section_id
            highlighted.append(
                {
                    "sku": sku,
                    "position": placement.get("position"),
                    "label": placement.get("position_label"),
                }
            )

        if section_id:
            props["section_id"] = section_id
        if highlighted:
            props["highlighted"] = highlighted

        return props

    def _augment_canvas_spec(
        self,
        canvas_spec: Optional[Dict[str, Any]],
        recommendations: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(canvas_spec, dict):
            return canvas_spec

        component = canvas_spec.get("component")
        props = canvas_spec.setdefault("props", {})
        if not isinstance(props, dict):
            props = {}
            canvas_spec["props"] = props

        if component == "Display":
            display_props = self._build_display_props(recommendations)
            for key, value in display_props.items():
                if key not in props or not props[key]:
                    props[key] = value
        elif component == "Options":
            flow = self.active_clarification
            if "category" not in props and isinstance(flow, ClarificationFlowState):
                props["category"] = flow.category

            active_question: Optional[ClarificationQuestion] = None
            if isinstance(flow, ClarificationFlowState):
                if flow.awaiting_index is not None and 0 <= flow.awaiting_index < len(flow.questions):
                    active_question = flow.questions[flow.awaiting_index]
                elif flow.current_index > 0 and flow.current_index - 1 < len(flow.questions):
                    active_question = flow.questions[flow.current_index - 1]
                elif flow.questions:
                    active_question = flow.questions[0]

            questions_payload = props.get("questions")
            if not isinstance(questions_payload, list) or not questions_payload:
                if isinstance(flow, ClarificationFlowState) and active_question:
                    props["questions"] = self._build_canvas_clarification_questions(flow, active_question.topic)
                else:
                    props["questions"] = []

            if "active_question_id" not in props and active_question is not None:
                props["active_question_id"] = active_question.id

            progress = props.get("progress")
            if not isinstance(progress, dict) and isinstance(flow, ClarificationFlowState):
                current_position = len(flow.answers) + 1
                total_questions = len(flow.questions)
                if current_position > total_questions:
                    current_position = total_questions
                props["progress"] = {
                    "current": current_position,
                    "total": total_questions,
                }

        return canvas_spec

    def _auto_fill_preferences(self, cat_key: str, user_q: str) -> List[str]:
        """Infer obvious preferences from the raw user utterance to avoid redundant questions."""

        if not user_q:
            return []

        existing = self.memory.get_preferences(cat_key)
        added: List[str] = []

        if cat_key == "general":
            return []

        matchers = self.preference_matchers.get(cat_key)
        if not matchers:
            return []

        raw_tokens = [token.lower() for token in re.findall(r"[a-zA-Z]+", user_q)]
        token_set = {token for token in raw_tokens if len(token) > 2}
        informative_tokens = {token for token in token_set if token not in NON_INFORMATIVE_TOKENS}

        def assign(topic: str, value: str, *, source: str = "heuristic") -> None:
            if not value:
                return
            if topic in existing or topic in added:
                return
            if len(existing) + len(added) >= MAX_CLARIFICATION_QUESTIONS:
                return
            cleaned = value.strip()
            if not cleaned:
                return
            if not self._should_accept_value(topic, cleaned, token_set, informative_tokens):
                logger.debug(
                    "clarification: rejected %s=%s via %s (insufficient lexical evidence)",
                    topic,
                    cleaned,
                    source,
                )
                return
            self.memory.set_preference(cat_key, topic, cleaned)
            existing[topic] = cleaned
            added.append(topic)
            logger.debug("clarification: inferred %s=%s via %s", topic, cleaned, source)

        if informative_tokens:
            for topic, cfg in matchers.items():
                if topic in existing or topic in added:
                    continue
                for value, phrases in cfg.get("phrases", {}).items():
                    if any((phrase in informative_tokens) for phrase in phrases if len(phrase) > 2):
                        assign(topic, value, source="lexical")
                        break
                if len(existing) + len(added) >= MAX_CLARIFICATION_QUESTIONS:
                    break

        if len(existing) + len(added) >= MAX_CLARIFICATION_QUESTIONS:
            return added

        if not informative_tokens:
            return added

        segments = self._extract_text_segments(user_q)
        segment_embeddings: List[Tuple[str, np.ndarray]] = []
        for segment in segments:
            emb = self._get_text_embedding(segment)
            if emb is not None:
                segment_embeddings.append((segment, emb))

        if not segment_embeddings:
            return []

        for topic, cfg in matchers.items():
            if topic in existing or topic in added:
                continue
            threshold = cfg.get("threshold", DEFAULT_OPTION_THRESHOLD)
            best_value: Optional[str] = None
            best_score = threshold

            for value, phrases in cfg.get("phrases", {}).items():
                for phrase in phrases:
                    phrase_emb = self._get_text_embedding(phrase)
                    if phrase_emb is None:
                        continue
                    for _, seg_emb in segment_embeddings:
                        score = cosine(seg_emb, phrase_emb)
                        if score > best_score:
                            best_score = score
                            best_value = value
            if best_value:
                margin = 0.12 if topic == "product_focus" else 0.08
                if best_score >= threshold + margin:
                    assign(topic, best_value, source="embedding")

        if len(existing) + len(added) < MAX_CLARIFICATION_QUESTIONS:
            templates = self.clarification_templates.get(cat_key, [])
            for template in templates:
                topic = template.get("topic")
                if not topic or topic in existing or topic in added:
                    continue
                options = template.get("options") or []
                if not options:
                    continue
                guess = self._semantic_option_match(user_q, options, min_similarity=0.60)
                if guess:
                    assign(topic, guess, source="semantic-fallback")
                if len(existing) + len(added) >= MAX_CLARIFICATION_QUESTIONS:
                    break

        return added

    
    
    def _existing_preference_responses(self, category: str) -> List[Dict[str, str]]:
        responses: List[Dict[str, str]] = []
        preferences = self.memory.get_preferences(category)
        for topic, value in preferences.items():
            responses.append({"topic": topic, "answer": value})
        return responses

    def _looks_like_new_request(self, text: str) -> bool:
        lowered = text.strip().lower()
        if not lowered:
            return False
        keywords = [
            "show me",
            "recommend",
            "i want",
            "i need",
            "i'm looking",
            "looking for",
            "need a",
            "can you find",
            "find me",
            "suggest",
            "tell me about",
            "give me",
            "search for",
        ]
        if any(keyword in lowered for keyword in keywords):
            return True
        if self._looks_like_direct_product_request(lowered):
            return True
        return lowered.endswith("?") or (len(lowered.split()) >= 7 and "product" in lowered)

    def _wants_alternative(self, user_q: str) -> bool:
        lowered = user_q.strip().lower()
        if not lowered:
            return False
        alt_phrases = [
            "another option",
            "another one",
            "something else",
            "someone else",
            "other than this",
            "other than that",
            "different one",
            "different option",
            "more options",
            "more option",
            "more products",  # Added
            "similar products",  # Added
            "similar product",  # Added
            "any similar",  # Added
            "more similar",  # Added
            "show me more",  # Added
            "anything else",
            "else instead",
            "else you have",
            "else can i get",
            "else do you have",
            "show me others",
            "other options",
            "other products",
            "other conditioner",
            "other shampoo",
        ]
        if any(phrase in lowered for phrase in alt_phrases):
            return True
        if "more" in lowered and "option" in lowered:
            return True
        if "other" in lowered and ("this" in lowered or "one" in lowered):
            return True
        return False

    def _get_product_types(self) -> Dict[str, str]:
        """Build a dynamic map of available product types from store_json.

        Returns mapping of lowercased type -> original type string.
        """
        if getattr(self, "_product_types_map", None):
            return self._product_types_map  # type: ignore[attr-defined]

        types_map: Dict[str, str] = {}
        data = self.store_json
        items: List[Dict[str, Any]] = []
        if isinstance(data, list):
            items = [x for x in data if isinstance(x, dict)]
        elif isinstance(data, dict):
            # Common shapes: {"products": [...]}
            for key in ("products", "items", "data"):
                arr = data.get(key)
                if isinstance(arr, list):
                    items = [x for x in arr if isinstance(x, dict)]
                    break

        for it in items:
            t = it.get("product_type")
            if isinstance(t, str) and t.strip():
                lower = t.strip().lower()
                types_map.setdefault(lower, t.strip())

        # Cache
        self._product_types_map = types_map  # type: ignore[attr-defined]
        return types_map

    def _infer_product_type(self, user_q: str) -> Optional[str]:
        """Infer product type from user query using product.json types (no hardcoding)."""
        q = (user_q or "").strip().lower()
        if not q:
            return None
        types_map = self._get_product_types()
        if not types_map:
            return None
        # Prefer longest phrases first
        sorted_types = sorted(types_map.keys(), key=len, reverse=True)
        for t in sorted_types:
            if t in q:
                return types_map[t]
        return None

    def _filter_by_product_type(self, recs: List[Dict[str, Any]], product_type: Optional[str]) -> List[Dict[str, Any]]:
        if not isinstance(recs, list) or not product_type:
            return recs
        pt_lower = product_type.lower()
        filtered: List[Dict[str, Any]] = []
        for r in recs:
            rtype = str(r.get("product_type") or r.get("type") or "").lower()
            title = str(r.get("title") or "").lower()
            if pt_lower in rtype or pt_lower in title:
                filtered.append(r)
        return filtered

    def _is_no_results_answer(self, answer: Optional[str]) -> bool:
        if not answer:
            return False
        a = answer.strip().lower()
        patterns = (
            "no product",
            "couldn't find",
            "could not find",
            "not available",
            "none found",
            "don't have",
            "do not have",
        )
        return any(p in a for p in patterns)

    def _clarification_question_payload(self, question: ClarificationQuestion) -> Dict[str, Any]:
        return {
            "id": question.id,
            "topic": question.topic,
            "text": question.text,
            "options": question.options,
            "required": question.required,
            "source": question.source,
        }

    def _clarification_state_payload(
        self, flow: ClarificationFlowState, pending_question: ClarificationQuestion
    ) -> Dict[str, Any]:
        gathered = []
        for topic, answer in flow.answers.items():
            question = flow.question_lookup.get(topic)
            gathered.append(
                {
                    "topic": topic,
                    "answer": answer,
                    "question": question.text if question else "",
                }
            )

        total_questions = len(flow.questions)
        current_index = len(flow.answers) + 1
        return {
            "needs_clarification": True,
            "current_question_index": current_index,
            "total_questions": total_questions,
            "progress": f"{current_index}/{total_questions}",
            "gathered_responses": gathered,
            "original_query": flow.original_query,
            "questions": [self._clarification_question_payload(question) for question in flow.questions],
            "pending_question": self._clarification_question_payload(pending_question),
            "pending_options": list(pending_question.options),
            "pending_topics": [question.topic for question in flow.questions if question.topic not in flow.answers],
            "category": flow.category,
            "intent": flow.intent,
            "metrics": flow.metrics,
            "max_questions": MAX_CLARIFICATION_QUESTIONS,
        }

    def _build_canvas_clarification_questions(
        self,
        flow: ClarificationFlowState,
        active_topic: str,
    ) -> List[Dict[str, Any]]:
        questions_payload: List[Dict[str, Any]] = []
        for question in flow.questions:
            if not question:
                continue
            status = "upcoming"
            if question.topic in flow.answers:
                status = "answered"
            elif question.topic == active_topic:
                status = "active"
            entry: Dict[str, Any] = {
                "id": question.id,
                "topic": question.topic,
                "title": question.text,
                "text": question.text,
                "required": question.required,
                "status": status,
                "options": [
                    {"title": option, "value": option}
                    for option in (question.options or [])
                ],
            }
            if question.topic in flow.answers:
                entry["answer"] = flow.answers[question.topic]
            questions_payload.append(entry)
        return questions_payload

    def _ask_next_clarification_question(
        self,
        flow: ClarificationFlowState,
        request_id: str,
        t_start: float,
        stream_callback: Optional[Callable[[str], None]],
    ) -> Optional[Dict[str, Any]]:
        if flow.current_index >= len(flow.questions):
            return None

        question = flow.questions[flow.current_index]
        flow.awaiting_index = flow.current_index
        flow.current_index += 1

        message = question.text

        if stream_callback:
            stream_callback(message)

        questions_payload = self._build_canvas_clarification_questions(flow, question.topic)

        logger.info(
            "req_id=%s event=clarification_question index=%d/%d category=%s topic=%s",
            request_id,
            len(flow.answers) + 1,
            len(flow.questions),
            flow.category,
            question.topic,
        )
        return {
            "category": flow.category,
            "intent": "clarification",
            "cached": False,
            "answer": message,
            "spoken_response": message,
            "recommendations": [],
            "timings_ms": {"e2e_ms": (time.perf_counter() - t_start) * 1000},
            "context_inherited": False,
            "recent_category": flow.category,
            "nlp_metrics": flow.metrics,
            "tools_used": [],
            "tool_results": [],
            "answer_stream": [message],
            "canvas_spec": {
                "component": "Options",
                "props": {
                    "category": flow.category,
                    "questions": questions_payload,
                    "active_question_id": question.id,
                    "progress": {
                        "current": len(flow.answers) + 1,
                        "total": len(flow.questions),
                    },
                },
            },
            "clarification_options": question.options or [],
            "clarification_state": self._clarification_state_payload(flow, question),
        }

    def _cancel_active_clarification(self) -> None:
        if self.active_clarification:
            logger.debug(
                "clarification: cancelling active flow category=%s pending_index=%s",
                self.active_clarification.category,
                self.active_clarification.awaiting_index,
            )
            if (
                self.active_clarification.awaiting_index is not None
                and self.active_clarification.awaiting_index > 0
            ):
                self.active_clarification.current_index = len(self.active_clarification.questions)
        self.active_clarification = None

    def _handle_active_clarification_answer(
        self,
        user_q: str,
        request_id: str,
        t_start: float,
        stream_callback: Optional[Callable[[str], None]],
    ) -> ClarificationAnswerResult:
        if not self.active_clarification:
            return ClarificationAnswerResult(new_query=user_q)

        flow = self.active_clarification
        if flow.awaiting_index is None or flow.awaiting_index >= len(flow.questions):
            logger.debug("clarification: unexpected state, no question awaiting answer")
            self._cancel_active_clarification()
            return ClarificationAnswerResult(new_query=user_q)

        last_user_category = self.memory.get_last_user_category()
        candidate_cat, candidate_conf, candidate_metrics = classify_category_nlp(
            user_q, self.memory, last_user_category
        )

        if self._looks_like_new_request(user_q) or (
            candidate_conf >= 0.6 and candidate_cat and candidate_cat != flow.category
        ):
            logger.info(
                "req_id=%s event=clarification_cancelled reason=new_request category=%s",
                request_id,
                candidate_cat,
            )
            self._cancel_active_clarification()
            return ClarificationAnswerResult(
                response=None,
                new_query=user_q,
                classification_override=(candidate_cat, candidate_conf, candidate_metrics),
                resume_category=candidate_cat,
            )

        question = flow.questions[flow.awaiting_index]
        answer_clean = user_q.strip()

        if not answer_clean:
            logger.debug(
                "clarification: blank response for topic=%s, re-asking question", question.topic
            )
            flow.current_index = flow.awaiting_index
            flow.awaiting_index = None
            response = self._ask_next_clarification_question(flow, request_id, t_start, stream_callback)
            return ClarificationAnswerResult(response=response)

        skip_preference_store = False
        if question.topic == "candidate_product_confirm":
            candidate_product = flow.metrics.get("candidate_product_info")
            normalized_answer = answer_clean.lower()
            positive_tokens = {"yes", "y", "yeah", "yep", "sure", "correct", "affirmative"}
            negative_tokens = {"no", "n", "nope", "nah", "negative"}
            answer_first_word = normalized_answer.split()[0] if normalized_answer else ""
            positive_hit = normalized_answer in positive_tokens or answer_first_word in positive_tokens
            negative_hit = normalized_answer in negative_tokens or answer_first_word in negative_tokens
            if candidate_product and positive_hit:
                target_cat = self._category_for_memory(candidate_product.get("category")) or flow.category
                flow.metrics["direct_product_match"] = True
                flow.metrics["direct_product_info"] = candidate_product
                if target_cat and target_cat != "general":
                    flow.metrics["direct_product_category"] = target_cat
                flow.metrics["clarification_completed"] = True
                flow.metrics.pop("candidate_product_info", None)
                flow.metrics.pop("candidate_product_score", None)
                flow.metrics.pop("candidate_product_category", None)
                flow.answers[question.topic] = answer_clean
                flow.awaiting_index = None
                flow.current_index = len(flow.questions)
                self._cancel_active_clarification()
                logger.info(
                    "req_id=%s clarification: candidate confirmed category=%s",
                    request_id,
                    target_cat,
                )
                return ClarificationAnswerResult(
                    new_query=flow.original_query,
                    classification_override=(target_cat, 0.95, flow.metrics.copy()),
                    resume_category=target_cat,
                    preference_summary=None,
                )
            elif negative_hit:
                flow.metrics.pop("candidate_product_info", None)
                flow.metrics.pop("candidate_product_score", None)
                flow.metrics.pop("candidate_product_category", None)
            skip_preference_store = True

        if not skip_preference_store:
            self.memory.set_preference(flow.category, question.topic, answer_clean)
        flow.answers[question.topic] = answer_clean
        flow.awaiting_index = None
        if not skip_preference_store:
            topics = flow.metrics.setdefault("preference_topics", [])
            if question.topic not in topics:
                topics.append(question.topic)

        logger.debug(
            "clarification: captured answer topic=%s value=%s category=%s",
            question.topic,
            answer_clean,
            flow.category,
        )

        if flow.current_index < len(flow.questions):
            response = self._ask_next_clarification_question(flow, request_id, t_start, stream_callback)
            return ClarificationAnswerResult(response=response, resume_category=flow.category)

        preference_summary = self._format_preference_summary(flow.category)
        enriched_query = self._enrich_query_with_preferences(flow.category, flow.original_query)
        logger.info(
            "req_id=%s event=clarification_complete category=%s questions=%d",
            request_id,
            flow.category,
            len(flow.questions),
        )
        flow.metrics["clarification_completed"] = True
        self._cancel_active_clarification()
        return ClarificationAnswerResult(
            new_query=enriched_query,
            classification_override=(flow.category, 0.95, flow.metrics.copy()),
            resume_category=flow.category,
            preference_summary=preference_summary if preference_summary else None,
        )

    def _maybe_begin_clarification_flow(
        self,
        category: Optional[str],
        user_q: str,
        intent: str,
        metrics: Dict[str, Any],
        confidence: float,
        request_id: str,
        t_start: float,
        stream_callback: Optional[Callable[[str], None]],
    ) -> Optional[Dict[str, Any]]:
        if self.active_clarification is not None:
            return None

        cat_key = self._category_for_memory(category)
        existing_preferences = {
            topic: value
            for topic, value in self.memory.get_preferences(cat_key).items()
            if value
        }
        metrics.setdefault("preference_topics", list(existing_preferences.keys()))
        if len(existing_preferences) >= MAX_CLARIFICATION_QUESTIONS:
            logger.debug(
                "clarification: skipping (preferences_saturated) category=%s count=%d",
                cat_key,
                len(existing_preferences),
            )
            return None

        structured_questions = self._structured_questions_for_category(cat_key)
        existing_responses = self._existing_preference_responses(cat_key)

        questions: List[ClarificationQuestion] = list(structured_questions)
        existing_topics = {question.topic for question in questions}

        should_clarify = self._should_clarify(category, confidence, user_q, metrics)

        if metrics.get("direct_product_match"):
            logger.debug("clarification: skipping (direct_product_match)")
            return None

        if should_clarify:
            dynamic_questions = self._generate_clarifying_questions(
                user_q, category, confidence, metrics, existing_responses
            )
            for question in dynamic_questions:
                if question.topic in existing_topics:
                    continue
                if self.memory.has_preference(cat_key, question.topic):
                    continue
                questions.append(question)
                existing_topics.add(question.topic)

        if questions:
            required_questions = [q for q in questions if q.required]
            optional_questions = [q for q in questions if not q.required]

            selected_topics: List[str] = []
            for q in required_questions:
                if q.topic in selected_topics:
                    continue
                if len(existing_preferences) + len(selected_topics) >= MAX_CLARIFICATION_QUESTIONS:
                    break
                selected_topics.append(q.topic)
                if len(selected_topics) >= MAX_CLARIFICATION_QUESTIONS:
                    break

            if len(selected_topics) < MAX_CLARIFICATION_QUESTIONS:
                for q in optional_questions:
                    if q.topic in selected_topics:
                        continue
                    if len(existing_preferences) + len(selected_topics) >= MAX_CLARIFICATION_QUESTIONS:
                        break
                    selected_topics.append(q.topic)
                    if len(selected_topics) >= MAX_CLARIFICATION_QUESTIONS:
                        break

            questions = [q for q in questions if q.topic in selected_topics]

            questions.sort(key=lambda q: (0 if q.required else 1, q.priority))

        if not questions:
            return None

        flow = ClarificationFlowState(
            category=cat_key,
            original_query=user_q,
            intent=intent,
            metrics=metrics,
            questions=questions,
        )
        metrics["clarification_question_count"] = len(questions)
        self.active_clarification = flow
        logger.info(
            "req_id=%s event=clarification_start category=%s questions=%d",
            request_id,
            cat_key,
            len(questions),
        )
        return self._ask_next_clarification_question(flow, request_id, t_start, stream_callback)

    def _format_price(self, price: Any) -> Optional[str]:
        try:
            value = float(price)
            if value <= 0:
                return None
            text = f"${value:,.2f}"
            if text.endswith(".00"):
                text = text[:-3]
            return text
        except (TypeError, ValueError):
            if isinstance(price, str):
                stripped = price.strip()
                return stripped or None
        return None

    def _build_offline_answer(
        self,
        category: Optional[str],
        user_q: str,
        recommendations: List[Dict[str, Any]],
        metrics: Dict[str, Any],
    ) -> str:
        if not recommendations:
            if user_q.strip():
                return (
                    "Thanks for the details! I could not match anything yet, "
                    "but you can tweak the description or ask about another item."
                )
            return "Let me know what you have in mind and I'll try to find a match."

        friendly_category = (category or "products").replace("_", " ")
        pref_summary = metrics.get("preference_summary")
        if pref_summary:
            intro = f"Here are some {friendly_category} picks that match {pref_summary}:"
        else:
            intro = f"Here are a few {friendly_category} options that might fit:"

        lines = [intro]
        for rec in recommendations[:3]:

            title = rec.get("title") or rec.get("name") or rec.get("sku") or "Product"
            brand = rec.get("brand")
            label = title
            if brand and brand.lower() not in title.lower():
                label = f"{brand} {title}"

            detail_parts: List[str] = []
            price_text = self._format_price(rec.get("price"))
            if price_text:
                detail_parts.append(price_text)

            benefits = rec.get("benefits")
            if isinstance(benefits, list) and benefits:
                detail_parts.append(benefits[0])

            rating = rec.get("rating")
            try:
                if rating:
                    r_value = float(rating)
                    if r_value > 0:
                        detail_parts.append(f"Rated {r_value:.1f}/5")
            except (TypeError, ValueError):
                pass

            if detail_parts:
                lines.append(f"- {label}: {', '.join(detail_parts)}")
            else:
                lines.append(f"- {label}")

        return "\n".join(lines)

    def _format_preference_summary(self, category: str) -> str:
        preferences = self.memory.get_preferences(category)
        if not preferences:
            return ""
        parts: List[str] = []
        for topic, value in preferences.items():
            if not value:
                continue
            label = self.preference_labels.get(topic, topic.replace("_", " ").title())
            parts.append(f"{label}: {value}")
        return "; ".join(parts)

    def _enrich_query_with_preferences(self, category: str, original_query: str) -> str:
        summary = self._format_preference_summary(category)
        if not summary:
            return original_query
        base = original_query.strip()
        if base and base[-1] not in ".?!":
            base = f"{base}."
        if not base:
            return f"Preferences -> {summary}"
        return f"{base} Preferences -> {summary}"

    def _should_clarify(
        self,
        category: Optional[str],
        confidence: float,
        user_q: str,
        metrics: Dict[str, Any],
    ) -> bool:
        """Determine if clarification is needed based on confidence and query characteristics."""

        if self.active_clarification is not None:
            return False

        missing_required_topics = metrics.get("missing_required_topics") or []
        if not isinstance(missing_required_topics, list):
            missing_required_topics = []
        if metrics.get("direct_product_match") and not missing_required_topics:
            logger.debug("clarification: skipping (direct_product_match existing)")
            return False
        if metrics.get("likely_followup_query") and not missing_required_topics:
            logger.debug("clarification: skipping (likely_followup_query)")
            return False

        preference_topics = metrics.get("preference_topics") or []
        if (
            not missing_required_topics
            and isinstance(preference_topics, list)
            and len(preference_topics) >= MAX_CLARIFICATION_QUESTIONS
        ):
            logger.debug("clarification: skipping (preferences already collected)")
            return False

        if metrics.get("clarification_completed") and not missing_required_topics:
            logger.debug("clarification: skipping (already completed for this query)")
            return False

        # Don't clarify for follow-up queries (they inherit context)
        continuation_score = metrics.get("continuation_score", 0.0)
        if continuation_score > 0.20:
            logger.debug("clarification: skipping (continuation_score=%.2f)", continuation_score)
            return False
        
        # Don't clarify if context was inherited from recent interaction
        if metrics.get("context_inherited", False):
            logger.debug("clarification: skipping (context_inherited=True)")
            return False
        
        query_words = user_q.strip().split()
        if not query_words:
            logger.debug("clarification: skipping (empty query)")
            return False

        informative_tokens = [
            tok
            for tok in re.findall(r"[a-z0-9]+", user_q.lower())
            if tok not in NON_INFORMATIVE_TOKENS
        ]
        if not informative_tokens:
            logger.debug("clarification: needed (no_informative_tokens)")
            return True
        if self._looks_like_direct_product_request(user_q):
            logger.debug("clarification: skipping (specific_direct_request_detected)")
            return False

        if missing_required_topics:
            logger.debug(
                "clarification: needed (missing_required_topics=%s)",
                ",".join(missing_required_topics),
            )
            return True

        # Default behaviour: gather clarifications for any fresh product request.
        logger.debug(
            "clarification: proceeding (default) words=%d confidence=%.2f category=%s",
            len(query_words),
            confidence,
            category,
        )
        return True

    def _generate_clarifying_questions(
        self,
        user_q: str,
        category: Optional[str],
        confidence: float,
        metrics: Dict[str, Any],
        previous_responses: List[Dict[str, str]],
    ) -> List[ClarificationQuestion]:
        """Generate 3-4 adaptive clarifying questions to narrow down product search."""

        questions: List[ClarificationQuestion] = []
        query_lower = user_q.lower()
        answered_topics: Set[str] = {
            resp.get("topic") for resp in previous_responses if resp.get("topic")
        }

        candidate_product = metrics.get("candidate_product_info")
        candidate_score = metrics.get("candidate_product_score", 0.0)
        candidate_category = metrics.get("candidate_product_category")
        normalized_cat = self._category_for_memory(category)
        if (
            candidate_product
            and candidate_score >= DIRECT_MATCH_MEDIUM_SCORE
            and candidate_category
            and normalized_cat
            and normalized_cat != "general"
            and candidate_category == normalized_cat
            and "candidate_product_confirm" not in answered_topics
        ):
            title = candidate_product.get("title") or candidate_product.get("name") or candidate_product.get("sku") or "this product"
            brand = candidate_product.get("brand")
            if brand and brand.lower() not in title.lower():
                title = f"{brand} {title}"
            questions.append(
                ClarificationQuestion(
                    id="candidate_product_confirm",
                    topic="candidate_product_confirm",
                    text=f"Just to confirm, were you asking about {title}?",
                    options=["Yes", "No"],
                    required=True,
                    priority=0,
                    source="direct_match_candidate",
                )
            )
        
        # Detect generic queries (category/product type only) to force clarifications
        query_tokens = [tok for tok in re.findall(r"[a-z0-9]+", query_lower) if tok]
        is_generic_query = self._is_generic_query_tokens(query_tokens)

        if any(keyword in query_lower for keyword in ("serum", "essence")):
            answered_topics.add("product_focus")
        if "skin type" in query_lower or "dry skin" in query_lower or "oily skin" in query_lower:
            answered_topics.add("skin_type")
        if "hydration" in query_lower or "hydrate" in query_lower or "moisture" in query_lower:
            answered_topics.add("skin_goal")
        if "dry" in query_lower:
            answered_topics.add("skin_type")

        if "category" not in answered_topics and (not category or confidence < 0.3):
            questions.append(
                ClarificationQuestion(
                    id="dynamic_category",
                    topic="category",
                    text="What type of product are you looking for? For example, skincare, makeup, fragrance, or haircare?",
                    options=[],
                    required=True,
                    priority=1,
                    source="dynamic",
                )
            )

        concern_keywords = [
            "dry",
            "oily",
            "sensitive",
            "acne",
            "aging",
            "wrinkle",
            "dark spot",
            "dull",
            "hydrat",
            "brighten",
            "firm",
        ]
        has_concern = any(keyword in query_lower for keyword in concern_keywords)
        
        # FIX Issue 2: For generic queries, make concern/specificity questions REQUIRED
        concern_required = is_generic_query

        if "concern" not in answered_topics and not has_concern:
            if category in ["skincare", None]:
                questions.append(
                    ClarificationQuestion(
                        id="dynamic_skin_concern",
                        topic="concern",
                        text="What is your main skin concern? For example, dryness, oiliness, acne, aging, or brightening?",
                        options=[],
                        required=concern_required,
                        priority=1 if concern_required else 2,
                        source="dynamic",
                    )
                )
            elif category == "haircare":
                questions.append(
                    ClarificationQuestion(
                        id="dynamic_hair_concern",
                        topic="concern",
                        text="What is your main hair concern? For example, dryness, damage, frizz, or hair fall?",
                        options=[],
                        required=concern_required,
                        priority=1 if concern_required else 2,
                        source="dynamic",
                    )
                )
            elif category == "makeup":
                questions.append(
                    ClarificationQuestion(
                        id="dynamic_makeup_type",
                        topic="concern",
                        text="What type of makeup are you interested in? For example, foundation, lipstick, eyeshadow, or mascara?",
                        options=[],
                        required=concern_required,
                        priority=1 if concern_required else 2,
                        source="dynamic",
                    )
                )

        if "budget" not in answered_topics:
            brand_keywords = ["brand", "expensive", "cheap", "affordable", "luxury", "budget"]
            has_budget_info = any(keyword in query_lower for keyword in brand_keywords)
            if not has_budget_info and len(questions) < 3:
                questions.append(
                    ClarificationQuestion(
                        id="dynamic_budget",
                        topic="budget",
                        text="Do you have a preferred brand or budget range? For example, affordable, mid-range, or luxury?",
                        options=[],
                        required=False,
                        priority=3,
                        source="dynamic",
                    )
                )

        if "usage" not in answered_topics and len(questions) < 4:
            usage_keywords = ["daily", "night", "morning", "occasion", "work", "party"]
            has_usage_info = any(keyword in query_lower for keyword in usage_keywords)
            if not has_usage_info:
                questions.append(
                    ClarificationQuestion(
                        id="dynamic_usage",
                        topic="usage",
                        text="When or how do you plan to use this? For example, daily routine, special occasions, or specific times?",
                        options=[],
                        required=False,
                        priority=4,
                        source="dynamic",
                    )
                )

        # FIX Issue 2: Ensure generic queries always get at least one clarification question
        if is_generic_query and not questions:
            # Fallback: add a generic product specificity question
            questions.append(
                ClarificationQuestion(
                    id="dynamic_specificity",
                    topic="specificity",
                    text="What specific features or benefits are you looking for?",
                    options=[],
                    required=True,
                    priority=1,
                    source="dynamic",
                )
            )

        questions.sort(key=lambda question: question.priority)
        return questions[:4]

    def _select_reusable_context(
        self, query_emb: np.ndarray, query_text: str, recent_category: Optional[str] = None,
        continuation_score: float = 0.0, classified_category: Optional[str] = None
    ) -> Optional[Tuple[str, Any, float, float]]:
        """
        Check if any cached tool context is reusable based on similarity.
        Uses adaptive threshold based on query length and continuation signals.
        Returns: (category, cached_context, similarity, age_seconds) or None
        """
        from .utils import cosine

        all_contexts = self.memory.get_all_recent_tool_contexts()
        if not all_contexts:
            logger.debug("context_reuse: none available")
            return None

        logger.info("context_reuse: inspecting %d cached contexts", len(all_contexts))
        current_time = time.time()
        best_match = None
        best_similarity = 0.0

        # Adaptive threshold based on query characteristics
        query_words = query_text.lower().split()
        query_lower = query_text.lower()
        is_short_query = len(query_words) <= 8

        new_product_signals = [
            'looking for',
            'want',
            'need',
            'suggest',
            'recommend',
            'show me',
            'find',
            'get me',
            'give me',
            'i am looking',
            'what about',
        ]
        is_new_request = any(signal in query_lower for signal in new_product_signals)

        adaptive_threshold = CONTEXT_REUSE_SIM_THRESHOLD
        if is_new_request:
            adaptive_threshold = CONTEXT_REUSE_SIM_THRESHOLD
            logger.debug("context_reuse: new request -> threshold %.2f", adaptive_threshold)
        elif is_short_query and continuation_score > 0.10:
            adaptive_threshold = 0.10
            logger.debug("context_reuse: short follow-up -> threshold %.2f", adaptive_threshold)
        elif continuation_score > 0.25:
            adaptive_threshold = 0.40
            logger.debug("context_reuse: continuation -> threshold %.2f", adaptive_threshold)

        for ctx in all_contexts:
            age = current_time - ctx.timestamp
            if age > CONTEXT_REUSE_RECENCY_SECONDS:
                logger.debug("context_reuse: skipping category=%s age=%.1fs", ctx.category, age)
                continue

            cached_query_emb = np.array(ctx.query_embedding, dtype=np.float32)
            similarity = cosine(query_emb, cached_query_emb)

            query_lower = query_text.lower()
            ctx_category_lower = ctx.category.lower()
            ctx_query_lower = ctx.query.lower()

            product_keywords = ['shampoo', 'serum', 'fragrance', 'perfume', 'lipstick', 'blush',
                              'cream', 'lotion', 'oil', 'shoe', 'mascara', 'foundation']

            keyword_matched = False
            for keyword in product_keywords:
                if keyword in query_lower and keyword in ctx_query_lower:
                    keyword_boost = 0.30
                    original_sim = similarity
                    similarity = min(1.0, similarity + keyword_boost)
                    logger.debug(
                        "context_reuse: keyword boost '%s' %.3f -> %.3f",
                        keyword,
                        original_sim,
                        similarity,
                    )
                    keyword_matched = True
                    break

            if classified_category and ctx.category != classified_category and not keyword_matched:
                if len(query_words) <= 3:
                    logger.debug(
                        "context_reuse: skipping cross-category match for short query category=%s classified=%s",
                        ctx.category,
                        classified_category,
                    )
                    continue
                similarity *= 0.3
                logger.debug(
                    "context_reuse: cross-category penalty cached=%s classified=%s sim=%.3f",
                    ctx.category,
                    classified_category,
                    similarity,
                )

            if recent_category and ctx.category == recent_category and is_short_query:
                similarity_boost = 0.15
                original_sim = similarity
                similarity = min(1.0, similarity + similarity_boost)
                logger.debug(
                    "context_reuse: recent category boost %.3f -> %.3f",
                    original_sim,
                    similarity,
                )

            logger.debug(
                "context_reuse: similarity %.3f threshold %.3f query='%s'",
                similarity,
                adaptive_threshold,
                ctx.query[:50],
            )

            if similarity > best_similarity and similarity >= adaptive_threshold:
                best_similarity = similarity
                best_match = (ctx.category, ctx, similarity, age)

        if best_match:
            logger.debug("context_reuse: match sim=%.3f", best_similarity)
        else:
            logger.debug("context_reuse: no match >= %.3f", adaptive_threshold)

        return best_match

    def _prepare_followup_context(
        self,
        category: Optional[str],
        metrics: Dict[str, Any],
        confidence: float,
        request_id: str,
        user_query: str,
    ) -> Tuple[Optional[str], Optional[Tuple[str, CachedToolContext, float, float]], Optional[CachedToolContext], float]:
        """Populate direct-product context or cached tool context for follow-up queries."""

        if not metrics.get("likely_followup_query"):
            return category, None, None, confidence

        normalized_current = self._category_for_memory(category)
        entry_current: Optional["ProductMemoryEntry"] = None
        if normalized_current and normalized_current != "general":
            entry_current = self.memory.get_last_product_entry(
                normalized_current, min_confidence=RECENT_PRODUCT_MIN_CONFIDENCE
            )

        followup_context: Optional[CachedToolContext] = None
        reuse_decision: Optional[Tuple[str, CachedToolContext, float, float]] = None

        direct_info = metrics.get("direct_product_info")
        if isinstance(direct_info, dict):
            inferred_cat = (
                metrics.get("direct_product_category")
                or self._category_for_memory(direct_info.get("category"))
            )
            if inferred_cat and inferred_cat != "general":
                metrics["direct_product_category"] = inferred_cat
                metrics["recent_category"] = inferred_cat
                category = inferred_cat
            metrics["direct_product_match"] = True
            metrics["context_inherited"] = True
            return category, None, None, confidence

        if entry_current:
            product = dict(entry_current.product)
            metrics["direct_product_match"] = True
            metrics["direct_product_info"] = product
            metrics["direct_product_category"] = normalized_current
            metrics["recent_category"] = normalized_current
            metrics["direct_product_confidence"] = entry_current.confidence
            metrics["context_inherited"] = True
            category = normalized_current
            confidence = max(confidence, entry_current.confidence)
            logger.debug(
                "req_id=%s stage=context_followup_last_product category=%s sku=%s confidence=%.2f",
                request_id,
                normalized_current,
                product.get("sku"),
                entry_current.confidence,
            )
            return category, None, None, confidence

        # No direct info available; reset any stale references.
        metrics["direct_product_match"] = False
        metrics.pop("direct_product_info", None)
        metrics.pop("direct_product_category", None)

        most_recent: Optional[Tuple[str, "ProductMemoryEntry"]] = None
        detail_followup = self._is_detail_followup_query(user_query)
        for cat_key, state in self.memory.by_cat.items():
            if not getattr(state, "recent_products", None):
                continue
            for entry in state.recent_products:
                if most_recent is None or entry.timestamp > most_recent[1].timestamp:
                    most_recent = (cat_key, entry)
                break

        if detail_followup and most_recent:
            recent_cat, recent_entry = most_recent
            if recent_cat and recent_cat != "general" and recent_entry:
                product_copy = dict(recent_entry.product)
                metrics["controller_direct_candidate"] = metrics.get("controller_direct_candidate", False)
                cat, confidence = self._apply_direct_product_selection(
                    product_copy,
                    recent_cat,
                    recent_entry.confidence,
                    metrics,
                    recent_cat,
                    require_confirmation=False,
                    source="memory_followup",
                )
                metrics["context_inherited"] = True
                metrics["recent_category"] = recent_cat
                return cat, None, None, max(confidence, recent_entry.confidence)

        candidate_cats: List[Optional[str]] = []

        def add_candidate(value: Optional[str]) -> None:
            norm = self._category_for_memory(value)
            if norm and norm != "general" and norm not in candidate_cats:
                candidate_cats.append(norm)

        add_candidate(self.memory.get_last_user_category())
        add_candidate(metrics.get("recent_category"))
        add_candidate(metrics.get("direct_product_category"))
        add_candidate(normalized_current)
        for cat_key in self.memory.by_cat.keys():
            add_candidate(cat_key)

        deduped_candidates: List[str] = []
        seen: Set[str] = set()
        for candidate in candidate_cats:
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)
            deduped_candidates.append(candidate)

        best_candidate: Optional[Tuple[str, "ProductMemoryEntry"]] = None
        for candidate in deduped_candidates:
            entry = self.memory.get_last_product_entry(
                candidate, min_confidence=0.0
            )
            if not entry:
                continue
            if (entry.confidence >= RECENT_PRODUCT_MIN_CONFIDENCE or best_candidate is None) and (
                best_candidate is None or entry.timestamp > best_candidate[1].timestamp
            ):
                best_candidate = (candidate, entry)

        if best_candidate:
            candidate, entry = best_candidate
            product = dict(entry.product)
            metrics["direct_product_match"] = True
            metrics["direct_product_info"] = product
            metrics["direct_product_category"] = candidate
            metrics["recent_category"] = candidate
            metrics["direct_product_confidence"] = entry.confidence
            metrics["context_inherited"] = True
            category = candidate
            confidence = max(confidence, entry.confidence, 0.85)
            self.memory.set_last_product(
                candidate,
                product,
                confidence=entry.confidence,
                source="followup_memory",
            )
            logger.debug(
                "req_id=%s stage=context_followup_memory category=%s sku=%s confidence=%.2f",
                request_id,
                candidate,
                product.get("sku"),
                entry.confidence,
            )
            return category, None, None, confidence

        followup_context = self._get_followup_context(deduped_candidates)
        if followup_context:
            category = followup_context.category
            metrics["context_inherited"] = True
            metrics["recent_category"] = followup_context.category
            metrics["reuse_similarity"] = 0.99
            reuse_decision = (
                followup_context.category,
                followup_context,
                0.99,
                time.time() - followup_context.timestamp,
            )
            normalized_followup = self._category_for_memory(followup_context.category)
            if (
                normalized_followup
                and normalized_followup != "general"
                and followup_context.recommendations
            ):
                self.memory.set_last_product(
                    normalized_followup,
                    followup_context.recommendations[0],
                    confidence=0.75,
                    source="followup_tool",
                )
            logger.debug(
                "req_id=%s stage=context_followup_forced category=%s products=%d",
                request_id,
                followup_context.category,
                len(followup_context.recommendations),
            )
            return category, reuse_decision, followup_context, confidence

        if normalized_current and normalized_current != "general":
            metrics["recent_category"] = normalized_current
            metrics["context_inherited"] = True
            logger.debug(
                "req_id=%s stage=context_followup_text_only category=%s",
                request_id,
                normalized_current,
            )
            return normalized_current, None, None, confidence

        return category, None, None, confidence

    def _prefetch_primary_tool(self, category: Optional[str], user_query: str) -> Optional[Dict[str, Any]]:
        """Execute the primary recommendation tool ahead of the main LLM call.

        Returns the tool result dict if successful, otherwise None.
        """

        tool = tool_registry.get_tool("product_knowledge_base_retriever")
        if not tool:
            return None

        params: Dict[str, Any] = {"query": user_query}
        if category:
            params["category_hint"] = category

        # Log the query passed to the recommendation tool
        logger.info(
            "req_id=%s tool=product_knowledge_base_retriever query=%r category_hint=%r",
            # request_id not in scope; log without it to avoid changing signature
            "n/a",
            user_query,
            category,
        )

        exec_result = tool_executor.execute_tool(tool, params)
        result_payload = exec_result.get("result")
        if not exec_result.get("success") or not isinstance(result_payload, dict):
            return None

        result_payload.setdefault("cached", exec_result.get("cached", False))
        result_payload.setdefault("from_cache", False)

        return {
            "tool_name": tool.name,
            "result": result_payload,
            "success": result_payload.get("success", True),
        }

    @staticmethod
    def _is_followup_query(user_q: str, continuation_score: float) -> bool:
        lowered = user_q.strip().lower()
        if not lowered:
            return False
        pronoun_terms = (
            "it",
            "that",
            "this",
            "those",
            "them",
            "there",
        )
        pronoun_phrases = (
            "what is the name of it",
            "what's the name of it",
            "what is the name of that",
            "what's the name of that",
            "what is it called",
            "what's it called",
            "what is that called",
            "what's that called",
            "what is the price of it",
            "what's the price of it",
            "how much is it",
            "tell me the name",
            "name of it",
            "name of that",
        )
        phrases = (
            "yes",
            "yeah",
            "yup",
            "sure",
            "please",
            "tell me more",
            "more about",
            "more details",
            "details",
            "description",
            "describe",
            "desc",
            "this product",
            "that product",
            "this item",
            "that item",
            "about it",
            "about that",
            "same one",
            "the one",
            "remind",
            "which serum",
            "what about it",
            "price",
            "price for it",
            "price for that",
            "price of it",
            "price of that",
            "how much",
            "how much is it",
            "how much is that",
            "what's the price",
            "what is the price",
            "cost",
            "cost of it",
            "cost of that",
            "review",
            "reviews",
            "any more",
            "any other",
            "more suggestions",
            "more recommendation",
            "more recommendations",
            "more ideas",
            "more products",
            "other options",
            "anything else",
            "show me more",
            "show more",
            "more choices",
        )
        if any(phrase in lowered for phrase in phrases):
            return True
        if any(phrase in lowered for phrase in pronoun_phrases):
            return True
        if len(lowered.split()) <= 6 and any(token in pronoun_terms for token in lowered.split()):
            return True
        return continuation_score >= 0.15

    def _get_followup_context(self, categories: List[Optional[str]]) -> Optional[CachedToolContext]:
        for cat in [c for c in categories if c]:
            ctx = self.memory.get_latest_tool_context(cat)
            if ctx:
                return ctx
        return None

    def handle(
        self, 
        user_q: str, 
        stream_callback: Optional[Callable[[str], None]] = None,
        clarification_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Main pipeline handler with clarification support.
        
        Args:
            user_q: User query text
            stream_callback: Optional callback for streaming responses
            clarification_context: Context from previous clarification round
                
        Returns:
            Dict with spoken_response containing either clarifying question or answer
        """
        timings: Dict[str, float] = {}
        t_start = time.perf_counter()
        answer_tokens: List[str] = []
        request_id = f"req-{int(t_start * 1000)}"

        def log_stage(stage: str, start_time: float, **extra: Any) -> float:
            duration_ms = (time.perf_counter() - start_time) * 1000
            meta = " ".join(f"{k}={v}" for k, v in extra.items() if v is not None)
            logger.info(
                "req_id=%s stage=%s duration_ms=%.2f%s",
                request_id,
                stage,
                duration_ms,
                f" {meta}" if meta else "",
            )
            return duration_ms

        logger.info("req_id=%s event=request_start query=%r clarification=%s", 
                   request_id, user_q, bool(clarification_context))

        def emit(token: str) -> None:
            if not token:
                return
            answer_tokens.append(token)
            if stream_callback:
                stream_callback(token)

        preference_summary_from_flow: Optional[str] = None
        clarification_result: Optional[ClarificationAnswerResult] = None
        classification_override: Optional[Tuple[str, float, Dict[str, Any]]] = None
        resumed_category: Optional[str] = None

        if clarification_context:
            logger.debug(
                "req_id=%s note=legacy_clarification_context_ignored", request_id
            )

        if self.active_clarification and clarification_context is None:
            clarification_result = self._handle_active_clarification_answer(
                user_q, request_id, t_start, emit
            )
            if clarification_result.response is not None:
                return clarification_result.response
            if clarification_result.new_query is not None:
                user_q = clarification_result.new_query
            if clarification_result.classification_override is not None:
                classification_override = clarification_result.classification_override
            if clarification_result.resume_category:
                resumed_category = clarification_result.resume_category
        if clarification_result and clarification_result.preference_summary:
            preference_summary_from_flow = clarification_result.preference_summary

        controller_payload: Optional[Dict[str, Any]] = None
        controller_timings: Dict[str, float] = {}
        controller_preferences: Dict[str, str] = {}
        controller_followup = False
        controller_meta: Dict[str, Any] = {}
        intent_override: Optional[str] = None
        controller_confidence: Optional[float] = None
        controller_direct_candidate = False
        controller_direct_confidence: Optional[float] = None
        controller_direct_signals: Dict[str, Any] = {}
        controller_needs_clarification: Optional[bool] = None
        if self.unified_classifier:
            summary = self._controller_conversation_summary()
            pref_snapshot = self._controller_preference_snapshot()
            recent_category_hint = self.memory.get_last_user_category()
            product_titles = self._controller_recent_product_titles()
            payload, controller_timings = self.unified_classifier.analyze(
                user_q,
                conversation_summary=summary,
                recent_preferences=pref_snapshot,
                recent_category=recent_category_hint,
                last_product_titles=product_titles,
                request_id=request_id,
            )
            timings.update(controller_timings)
            if isinstance(payload, dict):
                controller_payload = payload
                intent_override = payload.get("intent")
                controller_category = payload.get("category")
                controller_confidence = payload.get("category_confidence")
                controller_followup = bool(payload.get("is_followup"))
                controller_preferences = payload.get("preferences") or {}
                controller_direct_candidate = bool(payload.get("direct_product_candidate"))
                controller_direct_confidence = payload.get("direct_product_confidence")
                controller_direct_signals = payload.get("direct_product_signals") or {}
                controller_needs_clarification = payload.get("needs_clarification")
                if controller_needs_clarification is None:
                    controller_needs_clarification = payload.get("clarification_needed")
                if controller_direct_confidence is not None:
                    try:
                        controller_direct_confidence = float(controller_direct_confidence)
                    except (TypeError, ValueError):
                        controller_direct_confidence = None
                controller_meta.update(
                    {
                        "controller_used": True,
                        "controller_followup_reason": payload.get("followup_reason"),
                        "controller_direct_candidate": controller_direct_candidate,
                    }
                )
                if controller_confidence is not None:
                    try:
                        controller_confidence = float(controller_confidence)
                    except (TypeError, ValueError):
                        controller_confidence = None
                    controller_meta["controller_category_confidence"] = controller_confidence
                if controller_needs_clarification:
                    controller_meta["controller_requested_clarification"] = True
                    controller_meta["controller_clarification_topics"] = payload.get("clarification_topics") or []
                if controller_category and classification_override is None:
                    classification_override = (
                        controller_category,
                        controller_confidence if controller_confidence is not None else 0.0,
                        {"controller": True, "controller_payload": payload},
                    )

        # Classification
        t0 = time.perf_counter()
        true_recent_category = self.memory.get_last_user_category()
        intent = intent_override or classify_intent(user_q)

        if classification_override is not None:
            cat, confidence, metrics = classification_override
            metrics = metrics or {}
            confidence_value = confidence if confidence is not None else 0.0
            timings["classification_ms"] = log_stage(
                "classification",
                t0,
                category=cat,
                confidence=f"{confidence_value:.2f}",
                intent=intent,
                recent=true_recent_category,
            )
        else:
            cat, confidence, metrics = classify_category_nlp(user_q, self.memory, true_recent_category)
            timings["classification_ms"] = log_stage(
                "classification",
                t0,
                category=cat,
                confidence=f"{confidence:.2f}",
                intent=intent,
                recent=true_recent_category,
            )

        keyword_category_overrides = [
            ("skincare", [
                "moisturizer",
                "moisturiser",
                "serum",
                "face cream",
                "cleanser",
                "toner",
                "essence",
                "mask",
                "sheet mask",
                "eye cream",
                "hydrating mist",
                "lotion",
            ]),
            ("haircare", [
                "shampoo",
                "conditioner",
                "hair mask",
                "hair oil",
                "heat protectant",
                "styling cream",
                "hair serum",
                "leave-in",
            ]),
            ("makeup", [
                "makeup",
                "make up",
                "cosmetics",
                "lip balm",
                "lip mask"
                "lipstick",
                "lip stain",
                "lipstain",
                "lip gloss",
                "mascara",
                "foundation",
                "concealer",
                "blush",
                "eyeshadow",
                "highlighter",
                "contour",
                "setting powder",
                "setting spray",
            ]),
            ("fragrance", [
                "perfume",
                "cologne",
                "fragrance",
                "eau de parfum",
                "body mist",
                "scent",
                "edp",
            ]),
        ]

        lowered_query = user_q.lower()
        # for target_category, keywords in keyword_category_overrides:
        #     if any(keyword in lowered_query for keyword in keywords):
        #         if cat != target_category:
        #             metrics.setdefault("keyword_override", True)
        #             metrics["original_category"] = cat
        #             cat = target_category
        #             confidence = max(confidence or 0.0, 0.92)
        #         break

        if resumed_category and (cat is None or cat == "general"):
            cat = resumed_category

        if preference_summary_from_flow:
            metrics["preference_summary"] = preference_summary_from_flow

        if controller_meta:
            for key, value in controller_meta.items():
                if value is not None:
                    metrics[key] = value

        normalized_cat = self._category_for_memory(cat)
        if controller_preferences and normalized_cat and normalized_cat != "general":
            metrics.setdefault("controller_preferences", {})
            metrics["controller_preferences"].update(controller_preferences)
            for topic, value in controller_preferences.items():
                if value:
                    self.memory.set_preference(normalized_cat, topic, value)
        inferred_topics = self._auto_fill_preferences(normalized_cat, user_q)
        if inferred_topics:
            pref_topics = metrics.setdefault("preference_topics", [])
            for topic in inferred_topics:
                if topic not in pref_topics:
                    pref_topics.append(topic)

        current_preferences = self.memory.get_preferences(normalized_cat)
        if normalized_cat:
            missing_required_topics = self._missing_required_topics(normalized_cat)
            if missing_required_topics:
                metrics["missing_required_topics"] = missing_required_topics
            else:
                metrics.pop("missing_required_topics", None)
        if current_preferences:
            pref_topics = metrics.setdefault("preference_topics", [])
            for topic in current_preferences.keys():
                if topic not in pref_topics:
                    pref_topics.append(topic)
            metrics["preference_summary"] = self._format_preference_summary(normalized_cat)

        if controller_direct_candidate and not metrics.get("direct_product_match"):
            resolved_product = self._resolve_direct_product(
                controller_direct_signals,
                user_q,
                controller_category,
            )
            if resolved_product:
                direct_conf = controller_direct_confidence
                if direct_conf is None:
                    direct_conf = controller_confidence if controller_confidence is not None else 0.0
                metrics["controller_direct_candidate"] = True
                cat, confidence = self._apply_direct_product_selection(
                    resolved_product,
                    controller_category,
                    direct_conf,
                    metrics,
                    cat,
                    require_confirmation=bool(controller_needs_clarification),
                    source="controller",
                )
                if controller_needs_clarification:
                    controller_meta["controller_requested_confirmation"] = True
                    controller_meta.setdefault("controller_requested_clarification", True)

        fallback_direct_request = self._looks_like_direct_product_request(user_q)
        if (
            fallback_direct_request
            and not metrics.get("direct_product_match")
            and not metrics.get("candidate_product_info")
        ):
            fallback_product = self._resolve_direct_product({}, user_q, cat)
            if fallback_product:
                cat, confidence = self._apply_direct_product_selection(
                    fallback_product,
                    cat,
                    0.8,
                    metrics,
                    cat,
                    require_confirmation=False,
                    source="fallback",
                )

        lowered_affirm = user_q.strip().lower()
        affirmative_tokens = {
            "yes",
            "yeah",
            "yep",
            "sure",
            "okay",
            "ok",
            "please do",
            "please",
            "sounds good",
            "go ahead",
        }
        if lowered_affirm in affirmative_tokens and true_recent_category:
            normalized_recent = self._category_for_memory(true_recent_category)
            if normalized_recent:
                cat = true_recent_category
                metrics["recent_category"] = true_recent_category
                metrics["context_inherited"] = True
                pref_topics = metrics.setdefault("preference_topics", [])
                stored_preferences = self.memory.get_preferences(normalized_recent)
                for topic in stored_preferences.keys():
                    if topic not in pref_topics:
                        pref_topics.append(topic)
                metrics["preference_summary"] = self._format_preference_summary(normalized_recent)

        continuation_score = metrics.get("continuation_score", 0.0)
        if controller_payload is not None:
            likely_followup_query = controller_followup
        else:
            likely_followup_query = self._is_followup_query(user_q, continuation_score)
        metrics["likely_followup_query"] = likely_followup_query

        followup_context: Optional[CachedToolContext] = None
        reuse_decision: Optional[Tuple[str, Any, float, float]] = None
        confidence = float(confidence or 0.0)
        if likely_followup_query:
            cat, reuse_decision, followup_context, confidence = self._prepare_followup_context(
                cat,
                metrics,
                confidence,
                request_id,
                user_q,
            )
        else:
            direct_product_category = metrics.get("direct_product_category")
            if direct_product_category and direct_product_category != cat:
                logger.debug(
                    "req_id=%s stage=direct_product_category_override from=%s to=%s",
                    request_id,
                    cat,
                    direct_product_category,
                )
                cat = direct_product_category
                confidence = max(confidence, 0.95)
                metrics["context_inherited"] = False
                metrics["recent_category"] = direct_product_category
            else:
                normalized_cat = self._category_for_memory(cat)
                last_entry = self.memory.get_last_product_entry(normalized_cat, min_confidence=0.6)
                lowered_q = user_q.strip().lower()
                pronoun_tokens = {"it", "that", "this", "them", "those"}
                if last_entry and len(lowered_q.split()) <= 6 and any(tok in pronoun_tokens for tok in lowered_q.split()):
                    metrics["direct_product_match"] = True
                    metrics["direct_product_info"] = dict(last_entry.product)
                    metrics["direct_product_category"] = normalized_cat
                    metrics["direct_product_confidence"] = last_entry.confidence
                    direct_product = True
                    cat = normalized_cat
                    confidence = max(confidence, last_entry.confidence)
                    logger.debug(
                        "req_id=%s followup_pronoun_shortcut sku=%s confidence=%.2f",
                        request_id,
                        last_entry.product.get("sku"),
                        last_entry.confidence,
                    )

        if not cat:
            cat = "general"

        clarification_response = self._maybe_begin_clarification_flow(
            cat,
            user_q,
            intent,
            metrics,
            confidence,
            request_id,
            t_start,
            emit,
        )
        if clarification_response is not None:
            return clarification_response

        if followup_context and reuse_decision:
            intent = "RAG"
        elif likely_followup_query and metrics.get("context_inherited"):
            intent = "RAG"

        direct_product = bool(metrics.get("direct_product_match"))

        # Continue with normal flow
        context_inherited = metrics.get("context_inherited", False)
        recent_category = metrics.get("recent_category")

        t0 = time.perf_counter()
        q_emb = embed_text(user_q)
        if q_emb is not None:
            q_emb = np.array(q_emb, dtype=np.float32)
        else:
            res = openai_client.embeddings.create(input=[user_q], model=MODEL_EMBED)
            q_emb = np.array(res.data[0].embedding, dtype=np.float32)
        timings["embed_ms"] = log_stage("embedding", t0, category=cat, intent=intent, shape=q_emb.shape)

        if direct_product:
            continuation_score = 0.0
            metrics["continuation_score"] = 0.0
            metrics["context_inherited"] = False
            metrics["reuse_similarity"] = 0.0
        
        # Skip context reuse if clarification just completed - force fresh search with new preferences
        clarification_just_completed = metrics.get("clarification_completed", False)
        if clarification_just_completed:
            logger.debug("req_id=%s stage=context_reuse_skipped reason=clarification_completed category=%s", 
                        request_id, cat)
            continuation_score = 0.0
            metrics["context_inherited"] = False
            metrics["reuse_similarity"] = 0.0
            reuse_decision = None
        
        classification_confidence = confidence if confidence is not None else 0.0
        if reuse_decision is None and not direct_product and not clarification_just_completed:
            reuse_decision = self._select_reusable_context(
                q_emb, user_q, true_recent_category, continuation_score, cat
            )

        if reuse_decision:
            reuse_category, _, reuse_similarity, reuse_age = reuse_decision
            if (
                reuse_category != cat
                and cat
                and cat != "general"
                and classification_confidence >= 0.8
            ):
                logger.debug(
                    "req_id=%s stage=context_reuse_skipped reason=strong_classification classified=%s reuse=%s conf=%.2f sim=%.3f age=%.1fs",
                    request_id,
                    cat,
                    reuse_category,
                    classification_confidence,
                    reuse_similarity,
                    reuse_age,
                )
                reuse_decision = None
            else:
                logger.debug(
                    "req_id=%s stage=context_reuse category=%s similarity=%.3f age=%.1fs",
                    request_id,
                    reuse_category,
                    reuse_similarity,
                    reuse_age,
                )
                cat = reuse_category
                metrics["context_inherited"] = True
                metrics["recent_category"] = reuse_category
                metrics["reuse_similarity"] = reuse_similarity
        if not reuse_decision:
            metrics["reuse_similarity"] = 0.0
            if (
                not direct_product
                and self._is_followup_query(user_q, continuation_score)
                and (
                    classification_confidence < 0.8 or not cat or cat == "general"
                )
            ):
                preferred_categories: List[Optional[str]] = [
                    metrics.get("recent_category"),
                    recent_category,
                    self.memory.get_last_user_category(),
                    cat,
                ]
                followup_context = self._get_followup_context(preferred_categories)
                if followup_context:
                    cat = followup_context.category
                    reuse_decision = (
                        followup_context.category,
                        followup_context,
                        0.99,
                        time.time() - followup_context.timestamp,
                    )
                    metrics["context_inherited"] = True
                    metrics["recent_category"] = followup_context.category
                    metrics["reuse_similarity"] = reuse_decision[2]
                    intent = "RAG"
                    logger.debug(
                        "req_id=%s stage=context_followup category=%s products=%d",
                        request_id,
                        followup_context.category,
                        len(followup_context.recommendations),
                    )

        t0 = time.perf_counter()
        cached = None
        if not (direct_product or likely_followup_query):
            cached = self.cache.lookup(cat, q_emb)
        timings["cache_lookup_ms"] = log_stage("cache_lookup", t0, category=cat, hit=bool(cached))
        if cached:
            t_end = time.perf_counter()
            e2e_ms = (t_end - t_start) * 1000
            timings["tool_execution_ms"] = 0.0
            timings["first_token_overall_ms"] = e2e_ms
            log_stage(
                "final_response",
                t_start,
                category=cat,
                intent=intent,
                cached=True,
            )
            return {
                "category": cat,
                "intent": intent,
                "cached": True,
                "answer": cached,
                "spoken_response": cached,
                "recommendations": [],
                "timings_ms": {**timings, "e2e_ms": e2e_ms},
                "context_inherited": context_inherited,
                "recent_category": recent_category,
                "nlp_metrics": metrics,
                "tools_used": [],
                "tool_results": [],
                "answer_stream": [cached],
                "canvas_spec": None,
            }

        st = self.memory.get(cat)
        self.memory.append_user(cat, user_q, None)

        t0 = time.perf_counter()
        last_k = self.memory.last_k_text(cat, RAW_TURNS_KEPT)
        full = self.memory.full_text(cat)
        full_tokens = token_count(full)
        turn_count = min(len(st.turns), RAW_TURNS_KEPT)
        use_summary = full_tokens >= SUMMARIZE_THRESHOLD_TOKENS or (st.rolling_summary is not None)

        summary_time_ms = 0.0
        if use_summary and not st.rolling_summary:
            st.rolling_summary, dt = summarize_text(full, budget_tokens=120, request_id=f"{request_id}-summary")
            summary_time_ms = dt * 1000
            logger.debug(
                "req_id=%s stage=summary_build category=%s summary_len=%d duration_ms=%.2f",
                request_id,
                cat,
                len(st.rolling_summary),
                summary_time_ms,
            )
        timings["summarizer_ms"] = summary_time_ms
        timings["context_build_ms"] = log_stage(
            "context_build",
            t0,
            category=cat,
            use_summary=use_summary,
            summary_present=st.rolling_summary is not None,
            turns=turn_count,
            tokens=full_tokens,
        )

        if intent == "chitchat" and direct_product:
            logger.debug(
                "req_id=%s intent_override=direct_product categories=%s",
                request_id,
                cat,
            )
            intent = "RAG"

        if intent == "chitchat":
            system = get_professional_system_prompt(cat)
            prompt = build_professional_answer_prompt(st.rolling_summary, last_k, user_q)
            llm_start = time.perf_counter()
            answer, gen_dt, first_latency = llm_generate(
                MODEL_SMALL,
                system,
                prompt,
                max_tokens=256,
                is_main_llm=False,
                stream_callback=emit,
                conversation_turns=st.turns,
                request_id=f"{request_id}-chitchat",
            )
            self.memory.append_assistant(cat, answer)
            self.cache.write(cat, q_emb, user_q, answer)

            gen_dt = gen_dt if gen_dt is not None else 0.0
            first_latency = first_latency if first_latency is not None else 0.0
            timings["chitchat_first_token_ms"] = first_latency * 1000
            timings["chitchat_ms"] = max(gen_dt - first_latency, 0.0) * 1000
            timings["first_token_overall_ms"] = ((llm_start - t_start) + first_latency) * 1000
            timings["e2e_ms"] = (time.perf_counter() - t_start) * 1000
            timings.setdefault("tool_execution_ms", 0.0)
            log_stage(
                "llm_call",
                llm_start,
                model=MODEL_SMALL,
                enable_tools=False,
                tool_count=0,
                first_token_ms=round(first_latency * 1000, 1),
                generation_ms=round(timings["chitchat_ms"], 1),
                prompt_chars=len(prompt),
            )
            log_stage(
                "final_response",
                t_start,
                category=cat,
                intent=intent,
                cached=False,
            )
            return {
                "category": cat,
                "intent": intent,
                "cached": False,
                "answer": answer,
                "spoken_response": answer,
                "recommendations": [],
                "timings_ms": timings,
                "context_inherited": context_inherited,
                "recent_category": recent_category,
                "nlp_metrics": metrics,
                "tools_used": [],
                "tool_results": [],
                "answer_stream": answer_tokens or [answer],
                "canvas_spec": None,
            }

        allow_direct_answer = False
        top_recommendations: List[Dict[str, Any]] = []
        forced_tool_result: Optional[Dict[str, Any]] = None
        enable_tools = True
        wants_alternative = self._wants_alternative(user_q)

        direct_product_info = metrics.get("direct_product_info")
        if isinstance(direct_product_info, dict):
            direct_category = direct_product_info.get("category") or cat
            if direct_category:
                direct_product_info["category"] = direct_category
            prefetch_query_parts: List[str] = []
            for key in ("title", "brand", "product_type"):
                value = direct_product_info.get(key)
                if value:
                    prefetch_query_parts.append(str(value))
            prefetch_query = " ".join(prefetch_query_parts) or user_q
            acknowledgement_only = self._is_acknowledgement(user_q)
            prefetched = None
            cached_flag = None
            if not acknowledgement_only:
                prefetch_start = time.perf_counter()
                logger.info(
                    "req_id=%s stage=tool_prefetch_call reason=direct_product query=%r category_hint=%r",
                    request_id,
                    prefetch_query,
                    direct_category,
                )
                prefetched = self._prefetch_primary_tool(direct_category, prefetch_query)
                if prefetched:
                    cached_flag = prefetched.get("result", {}).get("cached")
                timings["tool_execution_ms"] = log_stage(
                    "tool_prefetch",
                    prefetch_start,
                    success=bool(prefetched),
                    cached=cached_flag,
                )
            else:
                timings.setdefault("tool_execution_ms", 0.0)

            if prefetched:
                forced_tool_result = prefetched
                payload = prefetched.get("result", {}) or {}
                recs = payload.get("recommendations") or payload.get("products") or []
                if isinstance(recs, list) and recs:
                    matched_sku = str(direct_product_info.get("sku") or "").strip()
                    prioritized: List[Dict[str, Any]] = []
                    others: List[Dict[str, Any]] = []
                    for rec in recs:
                        rec_sku = str(
                            rec.get("sku")
                            or rec.get("SKU")
                            or rec.get("product_id")
                            or rec.get("id")
                            or ""
                        ).strip()
                        if matched_sku and rec_sku == matched_sku:
                            prioritized.append(rec)
                        else:
                            others.append(rec)
                    if not prioritized:
                        prioritized.append(direct_product_info)
                    top_recommendations = prioritized + others
                else:
                    top_recommendations = [direct_product_info]
            else:
                top_recommendations = [direct_product_info]

            allow_direct_answer = True
            metrics["direct_product_served"] = True
        elif reuse_decision:
            _, reuse_context, reuse_similarity, _ = reuse_decision
            allow_direct_answer = True
            top_recommendations = reuse_context.recommendations
            enable_tools = False
            timings["tool_execution_ms"] = 0.0
            logger.debug(
                "req_id=%s stage=reuse_cached_context category=%s similarity=%.3f products=%d",
                request_id,
                cat,
                reuse_similarity,
                len(top_recommendations),
            )
        else:
            if wants_alternative and forced_tool_result is None:
                cat_key = self._category_for_memory(cat)
                logger.info(
                    "req_id=%s stage=tool_prefetch_call reason=alternatives query=%r category_hint=%r",
                    request_id,
                    user_q,
                    cat,
                )
                prefetch_alt = self._prefetch_primary_tool(cat, user_q)
                if prefetch_alt:
                    payload = prefetch_alt.get("result", {}) or {}
                    recs = payload.get("recommendations") or payload.get("products") or []
                    filtered = self._filter_seen_recommendations(recs, cat_key, preserve_first=False)
                    # Enforce product-type filter if query includes a strong type
                    req_type = self._infer_product_type(user_q)
                    if req_type:
                        filtered = self._filter_by_product_type(filtered, req_type)
                    if filtered:
                        payload["recommendations"] = filtered
                        prefetch_alt["result"] = payload
                        forced_tool_result = prefetch_alt
                        top_recommendations = filtered
                        enable_tools = False
                        metrics["requested_alternative"] = True
            continuation_score = metrics.get("continuation_score", 0.0)
            user_lower = user_q.lower()
            followup_signals = (
                "more about",
                "tell me more",
                "more details",
                "more detail",
                "about it",
                "about that",
                "the one",
                "same one",
                "which you",
            )
            is_followup_query = continuation_score >= 0.2 or any(sig in user_lower for sig in followup_signals)

            fallback_category = metrics.get("recent_category") or recent_category
            fallback_context = None
            if is_followup_query and fallback_category:
                fallback_context = self.memory.get_latest_tool_context(fallback_category)
                if fallback_context is None and fallback_category != cat:
                    fallback_context = self.memory.get_latest_tool_context(cat)

            if fallback_context:
                allow_direct_answer = True
                top_recommendations = fallback_context.recommendations
                enable_tools = False
                cat = fallback_context.category
                timings["tool_execution_ms"] = 0.0
                metrics["context_inherited"] = True
                metrics["recent_category"] = fallback_context.category
                logger.debug(
                    "req_id=%s stage=reuse_fallback category=%s products=%d continuation_score=%.2f",
                    request_id,
                    fallback_context.category,
                    len(top_recommendations),
                    continuation_score,
                )
            else:
                if forced_tool_result is not None:
                    timings.setdefault("tool_execution_ms", 0.0)
                else:
                    prefetch_start = time.perf_counter()
                    logger.info(
                        "req_id=%s stage=tool_prefetch_call reason=default query=%r category_hint=%r",
                        request_id,
                        user_q,
                        cat,
                    )
                    prefetched = self._prefetch_primary_tool(cat, user_q)
                    cached_flag = None
                    if prefetched:
                        cached_flag = prefetched.get("result", {}).get("cached")
                    timings["tool_execution_ms"] = log_stage(
                        "tool_prefetch",
                        prefetch_start,
                        success=bool(prefetched),
                        cached=cached_flag,
                    )
                    if prefetched:
                        forced_tool_result = prefetched
                        enable_tools = False
                        payload = prefetched.get("result", {}) or {}
                        recs = payload.get("recommendations") or []
                        if recs:
                            # Enforce product-type filter if applicable
                            req_type = self._infer_product_type(user_q)
                            if req_type:
                                recs = self._filter_by_product_type(recs, req_type)
                                payload["recommendations"] = recs
                                forced_tool_result["result"] = payload
                            top_recommendations = recs
                            allow_direct_answer = True

        system = get_professional_system_prompt(cat, allow_direct_answer=allow_direct_answer)

        prompt = build_professional_answer_prompt(
            st.rolling_summary,
            last_k,
            user_q,
            product_contexts=top_recommendations if top_recommendations else None,
        )
        logger.debug(
            "req_id=%s stage=prompt_build category=%s prompt_len=%d system_len=%d",
            request_id,
            cat,
            len(prompt),
            len(system),
        )

        max_tokens = 1024

        effective_enable_tools = enable_tools and openai_client is not None
        response_model = MODEL_MAIN if effective_enable_tools else MODEL_SMALL
        llm_start = time.perf_counter()
        tool_results: List[Dict[str, Any]] = []
        total_latency: float = 0.0
        first_latency: float = 0.0
        answer = ""

        if openai_client is None:
            offline_tool_result = forced_tool_result
            if offline_tool_result is None and not top_recommendations:
                tool = tool_registry.get_tool("product_knowledge_base_retriever")
                if tool:
                    params: Dict[str, Any] = {"query": user_q}
                    if cat:
                        params["category_hint"] = cat
                    exec_result = tool_executor.execute_tool(tool, params)
                    if isinstance(exec_result, dict):
                        payload = exec_result.get("result")
                    else:
                        payload = None
                    if isinstance(exec_result, dict) and exec_result.get("success") and isinstance(payload, dict):
                        offline_tool_result = {
                            "tool_name": tool.name,
                            "result": payload,
                            "success": payload.get("success", True),
                        }
                        recs = payload.get("recommendations")
                        if isinstance(recs, list) and recs:
                            top_recommendations = recs
            if offline_tool_result:
                tool_results.append(offline_tool_result)
                result_payload = offline_tool_result.get("result", {}) or {}
                recs = result_payload.get("recommendations")
                if isinstance(recs, list) and recs and not top_recommendations:
                    top_recommendations = recs

            answer = self._build_offline_answer(cat, user_q, top_recommendations, metrics)
            emit(answer)
            llm_used_identifier = "offline-fallback"
        else:
            if forced_tool_result is None:
                answer, tool_results, total_latency, first_latency = llm_generate_with_tools(
                    response_model,
                    system,
                    prompt,
                    max_tokens=max_tokens,
                    is_main_llm=effective_enable_tools,
                    category=cat,
                    stream_callback=emit,
                    enable_tools=effective_enable_tools,
                    conversation_turns=st.turns,
                    request_id=request_id,
                )
            else:
                answer, tool_results, total_latency, first_latency = llm_generate_with_tools(
                    response_model,
                    system,
                    prompt,
                    max_tokens=max_tokens,
                    is_main_llm=effective_enable_tools,
                    category=cat,
                    stream_callback=emit,
                    enable_tools=effective_enable_tools,
                    forced_tool_result=forced_tool_result,
                    conversation_turns=st.turns,
                    request_id=request_id,
                )
            llm_used_identifier = response_model

        logger.debug(
            "req_id=%s stage=main_llm_call category=%s tools=%d",
            request_id,
            cat,
            len(tool_results),
        )

        canvas_payload: Optional[Dict[str, Any]] = None
        knowledge_results: List[Dict[str, Any]] = []
        if effective_enable_tools and tool_results:
            logger.debug("req_id=%s processing %d tool_results", request_id, len(tool_results))
            for entry in tool_results:
                if not isinstance(entry, dict):
                    continue
                tool_name = entry.get("tool_name")
                if "result" in entry:
                    knowledge_results.append(entry)
                    logger.debug("req_id=%s found knowledge result from tool=%s", request_id, tool_name)
                elif tool_name == "canvas_payload":
                    # Extract canvas_payload from the tool call arguments
                    payload_args = entry.get("arguments")
                    if isinstance(payload_args, dict):
                        canvas_payload = payload_args
                        logger.info("req_id=%s canvas_payload extracted from LLM tool call: component=%s", 
                                   request_id, payload_args.get("component"))
                    elif isinstance(entry.get("result"), dict):
                        canvas_payload = entry["result"]
                        logger.info("req_id=%s canvas_payload extracted from tool result", request_id)

        if knowledge_results:
            tool_output = knowledge_results[0].get("result", {}) or {}
            recommendations = tool_output.get("recommendations")
            if isinstance(recommendations, list) and tool_output.get("success") and not tool_output.get("from_cache"):
                self.memory.store_tool_context(
                    cat,
                    user_q,
                    q_emb.tolist(),
                    recommendations,
                    max_entries=3,
                )
                logger.debug(
                    "req_id=%s stage=store_tool_context category=%s products=%d",
                    request_id,
                    cat,
                    len(recommendations),
                )

        if top_recommendations:
            top_recommendations = self._rank_products_by_name_similarity(user_q, top_recommendations, metrics)
            normalized_cat = self._category_for_memory(cat)
            if normalized_cat and normalized_cat != "general" and top_recommendations:
                self.memory.set_last_product(
                    normalized_cat,
                    top_recommendations[0],
                    confidence=0.75,
                    source="prefetch_result",
                )
            self.memory.store_tool_context(
                normalized_cat or cat,
                user_q,
                q_emb.tolist(),
                top_recommendations,
                max_entries=3,
            )

        self.memory.append_assistant(cat, answer)
        direct_product_served = metrics.get("direct_product_served", False)
        if not (direct_product or direct_product_served or likely_followup_query):
            self.cache.write(cat, q_emb, user_q, answer)
        logger.debug("req_id=%s stage=tool_results count=%d", request_id, len(tool_results))
        total_latency = total_latency if total_latency is not None else 0.0
        first_latency = first_latency if first_latency is not None else 0.0
        timings["main_llm_first_token_ms"] = first_latency * 1000
        timings["main_llm_ms"] = max(total_latency - first_latency, 0.0) * 1000
        timings["first_token_overall_ms"] = ((llm_start - t_start) + first_latency) * 1000
        timings["e2e_ms"] = (time.perf_counter() - t_start) * 1000

        log_stage(
            "llm_call",
            llm_start,
            model=llm_used_identifier,
            enable_tools=effective_enable_tools,
            tool_count=len(tool_results),
            first_token_ms=round(first_latency * 1000, 1),
            generation_ms=round(timings["main_llm_ms"], 1),
            prompt_chars=len(prompt),
        )
        log_stage(
            "final_response",
            t_start,
            category=cat,
            intent=intent,
            tool_count=len(tool_results),
        )
        primary_tool_payload: Dict[str, Any] = {}
        if tool_results:
            primary_tool_payload = tool_results[0].get("result", {}) or {}

        recommendations: List[Dict[str, Any]] = []
        if direct_product:
            direct_info = metrics.get("direct_product_info")
            if isinstance(direct_info, dict):
                recommendations = [direct_info]
        if not recommendations and primary_tool_payload:
            nested_result = primary_tool_payload.get("result", {}) or {}
            recs = nested_result.get("recommendations") or primary_tool_payload.get("recommendations")
            if isinstance(recs, list):
                recommendations = recs
        if not recommendations:
            recommendations = top_recommendations or []
        canvas_start = time.perf_counter()
        normalized_cat = self._category_for_memory(cat)
        pref_count = len(self.memory.get_preferences(normalized_cat)) if normalized_cat else 0
        enforce_rich_canvas = bool(
            (metrics.get("clarification_completed") or pref_count > 0 or metrics.get("context_inherited"))
            and not direct_product
        )
        if direct_product:
            minimum_cards = 1
        elif wants_alternative:
            # User asking for more/similar products - show at least 7 so canvas agent can pick 5+
            minimum_cards = 7
        elif enforce_rich_canvas:
            minimum_cards = 5
        else:
            minimum_cards = 3
        if minimum_cards > len(recommendations) and not direct_product:
            recommendations = self._ensure_recommendation_coverage(
                recommendations,
                user_q,
                cat,
                minimum_cards,
            )
        # IMPORTANT: Preserve original recommendations BEFORE any ranking/filtering for canvas agent
        # Canvas agent needs the same recommendations the LLM used for spoken response
        recommendations_for_canvas = recommendations[:] if recommendations else []
        
        # Process recommendations for memory and ranking
        if recommendations:
            ranked_recommendations = (
                self._rank_products_by_name_similarity(user_q, recommendations, metrics)
                if not direct_product
                else recommendations
            )
            recommendations = ranked_recommendations
            if not direct_product:
                recommendations = self._reprioritize_by_focus(recommendations, cat)
                if wants_alternative and "requested_alternative" not in metrics:
                    metrics["requested_alternative"] = True
                cat_key = normalized_cat or self._category_for_memory(cat)
                if wants_alternative:
                    recommendations = self._deprioritize_recent_products(recommendations, cat_key)
                    if recommendations:
                        offset = self.memory.get_recommendation_offset(cat_key) % len(recommendations)
                        if offset <= 0:
                            offset = 1 % len(recommendations)
                        if offset > 0:
                            recommendations = recommendations[offset:] + recommendations[:offset]
                        next_offset = (offset + 1) % len(recommendations)
                        self.memory.set_recommendation_offset(cat_key, next_offset)
                else:
                    self.memory.set_recommendation_offset(cat_key, 1 if recommendations else 0)
            if normalized_cat and normalized_cat != "general" and recommendations:
                self.memory.set_last_product(
                    normalized_cat,
                    recommendations[0],
                    confidence=0.8,
                    source="final_recommendation",
                )
        
        # Generate canvas spec using separate canvas agent for better latency
        # Pass the ORIGINAL recommendations (before ranking) and spoken response to ensure sync
        canvas_spec: Optional[Dict[str, Any]] = None
        if canvas_payload:
            # If LLM provided canvas_payload (rare), use it
            canvas_spec = canvas_payload
            metrics["canvas_payload_from_llm"] = True
            logger.info("req_id=%s canvas_spec source=llm_tool_call component=%s", 
                       request_id, canvas_payload.get("component"))
            if isinstance(canvas_spec, dict):
                canvas_spec.pop("speak", None)
        elif recommendations_for_canvas:
            # If spoken answer indicates no results, return Options to keep in sync
            if self._is_no_results_answer(answer):
                canvas_spec = {
                    "component": "Options",
                    "props": {"category": cat or metrics.get("recent_category") or "general"},
                }
                logger.info("req_id=%s canvas_spec source=no_results_sync component=Options", request_id)
            else:
                # Use separate canvas agent with SAME recommendations LLM saw
                canvas_recommendations = recommendations_for_canvas[:minimum_cards]
            canvas_input = {
                    "recommendations": canvas_recommendations,
                "category": cat,
                "intent": intent,
            }
            canvas_spec = generate_canvas_spec(
                store_json=self.store_json,
                user_journey=self.memory.conversation_history,
                history=self.memory.conversation_history,
                visible_products=[],
                rag_output=canvas_input,
                user_query=user_q,
                    spoken_response=answer,  # CRITICAL: Pass spoken response to match products
            )
                logger.info("req_id=%s canvas_spec source=canvas_agent component=%s", 
                           request_id, canvas_spec.get("component") if canvas_spec else None)
            if isinstance(canvas_spec, dict):
                canvas_spec.pop("speak", None)
        
        # Apply minimal post-processing
        if canvas_spec and isinstance(canvas_spec, dict):
            canvas_recommendations = recommendations_for_canvas[:minimum_cards] if recommendations_for_canvas else []
            
            if enforce_rich_canvas:
                canvas_spec = self._enforce_display_canvas(canvas_spec, canvas_recommendations, normalized_cat or cat)
            
            # Only override to Product component if it's a direct product request 
            # AND user is NOT asking for alternatives/more products
            if direct_product and canvas_recommendations and not wants_alternative:
                primary = canvas_recommendations[0]
                sku_value = primary.get("sku") or primary.get("SKU") or primary.get("product_id") or primary.get("id")
                if sku_value:
                    canvas_spec = {
                        "component": "Product",
                        "props": {
                            "products": [
                                {"sku": str(sku_value)}
                            ]
                        },
                    }
                    logger.debug("req_id=%s Overriding canvas to Product (direct_product)", request_id)
            elif wants_alternative:
                # User wants alternatives - ensure Display component with multiple products
                logger.debug("req_id=%s User wants alternatives - preserving Display component", request_id)
            
            canvas_spec = self._augment_canvas_spec(canvas_spec, canvas_recommendations)
        canvas_component = canvas_spec.get("component") if isinstance(canvas_spec, dict) else None
        log_stage("canvas_spec", canvas_start, canvas_payload=canvas_spec)
        final_result = {
            "category": cat,
            "intent": intent,
            "cached": False,
            "answer": answer,
            "spoken_response": answer,
            "recommendations": recommendations,
            "timings_ms": timings,
            "context_inherited": context_inherited,
            "recent_category": recent_category,
            "nlp_metrics": metrics,
            "tools_used": [result["tool_name"] for result in tool_results if result.get("success")],
            "tool_results": tool_results,
            "answer_stream": answer_tokens or [answer],
            "canvas_spec": canvas_spec,
        }

        performance_profiler.record_query(user_q, final_result, model_config.get_provider(), model_config.get_main_model())

        return final_result


def _load_knowledge_base() -> tuple[List[ProductDoc], str]:
    product_json_path = os.path.join(os.path.dirname(__file__), "..", "product.json")
    product_json_path = os.path.abspath(product_json_path)
    product_docs = load_product_docs_from_json(product_json_path)
    kb_source = os.path.basename(product_json_path)
    if not product_docs:
        product_docs = create_comprehensive_knowledge_base()
        kb_source = "built-in demo dataset"
    return product_docs, kb_source


def demo():
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  Warning: OpenAI API key not found!")
        print("   System will run with Ollama only (local processing)")
        print("   To enable OpenAI features: export OPENAI_API_KEY='your-api-key-here'")
        print("   Continuing with Ollama-powered operation...\n")

    index = EnhancedVectorIndex(MODEL_EMBED)
    product_docs, kb_source = _load_knowledge_base()
    index.add_product_docs(product_docs)
    index.build()

    cache = SemanticCache()
    memory = Memory()
    pipeline = EnhancedPipeline(index, cache, memory)

    print("\n" + "=" * 80)
    print("🚀 Enhanced RAG Chat - AI Sales Assistant")
    print("=" * 80)
    config_info = model_config.get_info()
    print(f"🤖 Main LLM: {config_info['current_model']} ({config_info['provider'].upper()})")
    print(f"🔍 Embeddings: {MODEL_EMBED} (OpenAI)")
    print(f"⚡ Small Tasks: {MODEL_SMALL} (OpenAI)")
    print(f"📚 Knowledge Base: {len(product_docs)} documents from {kb_source}")
    sample_titles = ", ".join(doc.title for doc in product_docs[:3])
    if sample_titles:
        print(f"🛍️ Sample products: {sample_titles}")
    print("\nCommands:")
    print("  'quit' - exit")
    print("  'help' - show examples")
    print("  'stats' - system info")
    print("  'model info' - show current model configuration")
    print("  'tools' - show available tools")
    print("  'report' - generate performance report")
    print("  'export json' - export detailed data as JSON")
    print("  'export csv' - export detailed data as CSV")
    print("  'export html' - generate HTML report file")
    print("=" * 80 + "\n")

    total_queries = 0
    total_time = 0.0
    scenarios= []


    while True:
        try:
            if scenarios:
                user_input = scenarios.pop(0)
                print(f"💬 You: {user_input}")
            else:
                user_input = input("💬 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in {"quit", "exit"}:
            print("👋 Goodbye!")
            break
        if cmd == "help":
            print("Examples:\n - Recommend a running shoe for daily training\n - Compare Nike Pegasus 40 vs Adidas Boston 12\n - Do you have a serum for oily skin?\n - Check inventory for size 10")
            continue
        if cmd == "stats":
            info = model_config.get_info()
            print(f"🤖 Main LLM: {info['current_model']} ({info['provider']})")
            print(f"🔍 KB documents: {len(product_docs)}")
            continue
        if cmd.startswith("switch openai"):
            print("Model switching is disabled in this version.")
            continue
        if cmd.startswith("switch ollama"):
            print("Model switching is disabled in this version.")
            continue
        if cmd == "model info":
            print(model_config.get_info())
            continue
        if cmd == "tools":
            available = tool_registry.get_all_tools()
            print("🔧 Available tools:")
            for tool in available:
                schema = tool.get_schema()["function"]
                print(f" - {schema['name']}: {schema['description']}")
            continue
        if cmd.startswith("export "):
            export_format = cmd.split(maxsplit=1)[1]
            data = performance_profiler.export_detailed_data(export_format)
            filename = f"pipeline_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{export_format}"
            try:
                with open(filename, "w", encoding="utf-8") as f:
                    f.write(data)
                print(f"✅ Exported {export_format.upper()} data to {filename}")
            except Exception as exc:
                print(f"❌ Export failed: {exc}")
            continue
        if cmd == "report":
            report = performance_profiler.generate_performance_report()
            if "error" in report:
                print(f"❌ {report['error']}")
                continue
            summary = report["executive_summary"]
            print(f"📊 Processed {summary['total_queries_processed']} queries")
            print(f"✅ Success rate: {summary['success_rate_percent']}% | Cache hit rate: {summary['cache_hit_rate_percent']}%")
            print(f"⚡ Avg response time: {summary['average_response_time_ms']}ms")
            html_content = performance_profiler.generate_html_report(report)
            filename = f"final_rag_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
            with open(filename, "w", encoding="utf-8") as f:
                f.write(html_content)
            print(f"📝 Saved HTML report to {filename}")
            continue

        t0 = time.perf_counter()
        out = pipeline.handle(user_input)
        total_time += (time.perf_counter() - t0) * 1000
        total_queries += 1

        timings = out.get("timings_ms", {})
        provider = model_config.get_provider()
        model_name = model_config.get_main_model()

        print("=" * 80)
        print(f"🔍 Processing: {user_input}")
        print(f"-- Category: {out.get('category')} | Intent: {out.get('intent')} | Cached: {out.get('cached')} | NLP: conf={out.get('nlp_metrics', {}).get('confidence', 0):.2f}")
        if "tools_used" in out:
            print(f"-- Tools Used: {out['tools_used']}")
        if "answer_stream" in out:
            print(f"-- Answer Stream: {out['answer_stream']}")

        print()
        print(f"🤖 Assistant: {out.get('answer')}")
        print()
        if "canvas_spec" in out:
            print("🎨 Canvas Specification:")
            print(json.dumps(out["canvas_spec"], indent=2))
        print()
        print("⏱️  Timing Breakdown:")
        for key, value in timings.items():
            print(f"   {key:22s} {value:7.1f} ms")
        print("=" * 80)

        performance_profiler.record_query(user_input, out, provider, model_name)

    if total_queries:
        print("\n📈 Session Summary:")
        print(f"   Queries processed: {total_queries}")
        print(f"   Avg latency: {total_time / total_queries:.1f} ms")


__all__ = ["EnhancedPipeline", "demo"]
