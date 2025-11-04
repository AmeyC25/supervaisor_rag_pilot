from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple, Set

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
    "shampoo",
    "conditioner",
    "serum",
    "cleanser",
    "moisturizer",
    "moisturiser",
    "lotion",
    "cream",
    "mask",
    "toner",
    "essence",
    "oil",
    "spray",
    "mist",
    "scrub",
    "lipstick",
    "concealer",
    "foundation",
    "palette",
    "primer",
    "something",
    "anything",
    "thing",
    "items",
    "item",
    "please",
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
        self.product_lookup_entries = self._build_product_lookup_entries()
        self.clarification_templates = self._build_clarification_templates()
        self.preference_labels = self._build_preference_labels()
        self.active_clarification: Optional[ClarificationFlowState] = None
        self.option_embedding_cache: Dict[str, np.ndarray] = {}
        self.preference_matchers = self._prepare_preference_matchers()
        self.placement_index = self._build_placement_index()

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

        for product in products:
            cat_key = self._category_for_memory(product.get("category"))
            if cat_key == "general" or cat_key not in matchers:
                continue

            descriptors = self._extract_product_phrases(product)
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

    def _tokenize_lookup(self, text: Any) -> Set[str]:
        tokens: Set[str] = set()
        if not text:
            return tokens
        raw = str(text).lower()
        for token in re.findall(r"[a-z0-9]+", raw):
            if token and token not in self.query_stopwords:
                tokens.add(token)
        return tokens

    def _build_product_lookup_entries(self) -> List[Dict[str, Any]]:
        products = (self.store_json or {}).get("products", [])
        entries: List[Dict[str, Any]] = []
        for product in products:
            if not isinstance(product, dict):
                continue
            brand_raw = product.get("brand")
            product_type_raw = product.get("product_type")
            title_raw = product.get("title")
            brand = str(brand_raw or "").strip().lower()
            product_type = str(product_type_raw or "").strip().lower()
            title = str(title_raw or "").strip().lower()
            searchable_parts: List[str] = []
            for field_value in (title_raw, brand_raw, product_type_raw):
                if field_value:
                    searchable_parts.append(str(field_value))
            phrases: Set[str] = set()
            if title:
                phrases.add(re.sub(r"\s+", " ", title))
            if brand and product_type:
                phrases.add(f"{brand} {product_type}")
            if brand and title:
                phrases.add(f"{brand} {title}")
            tokens = set()
            tokens.update(self._tokenize_lookup(title))
            tokens.update(self._tokenize_lookup(brand))
            tokens.update(self._tokenize_lookup(product_type))
            tags = product.get("tags") or []
            for tag in tags:
                if tag:
                    searchable_parts.append(str(tag))
                    tokens.update(self._tokenize_lookup(tag))
            metadata = product.get("metadata") or {}
            for field in ("features", "benefits"):
                values = metadata.get(field) or []
                for value in values:
                    searchable_parts.append(str(value))
                    tokens.update(self._tokenize_lookup(value))
            description = product.get("description")
            if description:
                searchable_parts.append(str(description))
            tokens.update(self._tokenize_lookup(product.get("category")))
            meta_keywords = product.get("meta_keywords")
            if meta_keywords:
                searchable_parts.append(str(meta_keywords))
                tokens.update(self._tokenize_lookup(meta_keywords))
            haystack = re.sub(r"\s+", " ", " ".join(str(part) for part in searchable_parts).lower())
            entries.append(
                {
                    "product": product,
                    "brand": brand,
                    "product_type": product_type,
                    "title": title,
                    "tokens": tokens,
                    "phrases": {phrase for phrase in phrases if phrase},
                    "haystack": haystack,
                }
            )
        return entries

    def _extract_product_phrases(self, product: Dict[str, Any]) -> Set[str]:
        phrases: Set[str] = set()

        def add(text: Any) -> None:
            if not text:
                return
            raw = str(text).lower()
            for fragment in re.split(r"[\n,;/|]+", raw):
                fragment = fragment.strip()
                if not fragment:
                    continue
                normalized = re.sub(r"[^a-z0-9 ]+", " ", fragment).strip()
                if not normalized:
                    continue
                words = normalized.split()
                if 0 < len(words) <= 6:
                    phrases.add(normalized)
                for word in words:
                    if len(word) >= 3:
                        phrases.add(word)

        add(product.get("title"))
        add(product.get("product_type"))
        add(product.get("category"))
        add(product.get("brand"))
        for tag in product.get("tags") or []:
            add(tag)
        for feature in product.get("features") or []:
            add(feature)
        for benefit in product.get("benefits") or []:
            add(benefit)
        meta_keywords = product.get("meta_keywords")
        if meta_keywords:
            add(meta_keywords)

        return {phrase for phrase in phrases if phrase}

    def _find_direct_product_match(self, query: str) -> Optional[Tuple[Dict[str, Any], float]]:
        """
        Return the best matching product together with a relevance score.
        Higher scores represent stronger evidence that the user asked for that product.
        """
        if not query:
            return None

        if not self.product_lookup_entries:
            return None

        normalized = re.sub(r"[^a-z0-9\s]+", " ", query.lower())
        tokens = [token for token in normalized.split() if token]
        if not tokens:
            return None

        keywords = [
            tok
            for tok in tokens
            if tok not in self.query_stopwords and tok not in NON_INFORMATIVE_TOKENS
        ]
        if len(keywords) < 1:
            return self._fallback_direct_product_match(normalized, tokens)

        keyword_set = set(keywords)
        normalized_query_text = re.sub(r"\s+", " ", normalized).strip()
        best_entry: Optional[Dict[str, Any]] = None
        best_score = 0.0

        for entry in self.product_lookup_entries:
            tokens = entry.get("tokens") or set()
            if not tokens:
                continue

            token_hits = len(tokens.intersection(keyword_set))
            brand = entry.get("brand")
            product_type = entry.get("product_type")
            score = token_hits * 2.0

            if brand and brand in keyword_set:
                score += 3.0
            if product_type and product_type in keyword_set:
                score += 2.0

            phrases = entry.get("phrases") or set()
            phrase_hits = 0
            for phrase in phrases:
                if phrase and phrase in normalized_query_text:
                    phrase_hits += 1
                    score += max(4.0, len(phrase.split()) * 1.5)

            haystack = entry.get("haystack", "")
            if haystack:
                joined_query = " ".join(keywords)
                is_specific_query = len(keywords) > 1 or (joined_query and len(joined_query) > 10)
                if is_specific_query and joined_query and joined_query in haystack:
                    score += max(5.0, len(joined_query.split()))
                else:
                    match_count = sum(1 for token in keyword_set if token in haystack)
                    score += match_count * 0.5

            if brand and token_hits == 0 and phrase_hits == 0 and brand not in keyword_set:
                continue

            if score > best_score:
                best_score = score
                best_entry = entry

        threshold = max(4.0, len(keywords) + 1.0)
        if best_entry and best_score >= threshold:
            match = dict(best_entry["product"])
            match["_match_reason"] = match.get("_match_reason") or f"lookup_score:{best_score:.2f}"
            match["_match_score"] = best_score
            return match, best_score

        return self._fallback_direct_product_match(normalized_query_text, tokens)

    def _fallback_direct_product_match(
        self,
        normalized_query_text: str,
        tokens: List[str],
    ) -> Optional[Tuple[Dict[str, Any], float]]:
        """Attempt a looser match when meaningful keywords are absent."""
        query = normalized_query_text.strip()
        if not query:
            return None

        best_entry: Optional[Dict[str, Any]] = None
        best_score = 0.0

        for entry in self.product_lookup_entries:
            brand = entry.get("brand") or ""
            product_type = entry.get("product_type") or ""
            title = entry.get("title") or ""
            haystack = entry.get("haystack") or ""

            score = 0.0
            if title and query in title:
                score += max(5.0, len(query.split()))
            if brand and brand in query:
                score += 3.0
            if product_type and product_type in query:
                score += 2.0

            if haystack and query in haystack:
                score += max(4.0, len(query.split()) * 1.5)
            else:
                match_count = sum(1 for token in tokens if token and token in haystack)
                score += match_count * 0.5

            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry and best_score >= 3.5:
            match = dict(best_entry["product"])
            match["_match_reason"] = match.get("_match_reason") or f"fallback_score:{best_score:.2f}"
            match["_match_score"] = best_score
            return match, best_score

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
            questions_payload = props.get("questions")
            if questions_payload is None:
                props["questions"] = []
            elif not isinstance(questions_payload, list):
                props["questions"] = []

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
        return lowered.endswith("?") or (len(lowered.split()) >= 7 and "product" in lowered)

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

        pending_questions_payload: List[Dict[str, Any]] = [
            {
                "title": question.text,
                "options": [
                    {"title": option}
                    for option in (question.options or [])
                ],
            }
        ]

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
                    "questions": pending_questions_payload,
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

        self.memory.set_preference(flow.category, question.topic, answer_clean)
        flow.answers[question.topic] = answer_clean
        flow.awaiting_index = None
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
        metrics.pop("direct_product_match", None)
        metrics.pop("direct_product_info", None)
        metrics.pop("direct_product_category", None)
        metrics.pop("direct_product_score", None)

        normalized_query = user_q.lower()
        meaningful_tokens = [
            tok
            for tok in re.findall(r"[a-z0-9]+", normalized_query)
            if tok not in NON_INFORMATIVE_TOKENS
        ]

        direct_match: Optional[Tuple[Dict[str, Any], float]] = None
        if meaningful_tokens:
            direct_match = self._find_direct_product_match(user_q)
        else:
            logger.debug("clarification: no direct match (query lacks informative tokens)")
        if direct_match:
            direct_product, direct_score = direct_match
            metrics["direct_product_score"] = direct_score
            if direct_score >= DIRECT_MATCH_HIGH_SCORE:
                metrics["direct_product_match"] = True
                metrics["direct_product_info"] = direct_product
                product_category = self._category_for_memory(direct_product.get("category"))
                if product_category and product_category != "general":
                    metrics["direct_product_category"] = product_category
                target_cat = product_category or self._category_for_memory(category)
                if target_cat:
                    self.memory.set_last_product(
                        target_cat,
                        direct_product,
                        confidence=self._score_to_confidence(direct_score),
                        source="direct_match",
                    )
                logger.debug(
                    "clarification: skipping (direct_product_match title=%s score=%.2f)",
                    direct_product.get("title"),
                    direct_score,
                )
                return False
            else:
                metrics["candidate_product_info"] = direct_product
                metrics["candidate_product_score"] = direct_score
                logger.debug(
                    "clarification: candidate product match title=%s score=%.2f (below threshold)",
                    direct_product.get("title"),
                    direct_score,
                )

        preference_topics = metrics.get("preference_topics") or []
        if isinstance(preference_topics, list) and len(preference_topics) >= MAX_CLARIFICATION_QUESTIONS:
            logger.debug("clarification: skipping (preferences already collected)")
            return False

        if metrics.get("clarification_completed"):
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

        if not meaningful_tokens:
            logger.debug("clarification: needed (no_informative_tokens)")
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
        if candidate_product and "candidate_product_confirm" not in answered_topics:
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
        
        # FIX Issue 2: Check if query is a generic single-word category term
        # These should always generate specific clarification questions
        generic_category_terms = {
            "shampoo", "conditioner", "serum", "cream", "lotion", "moisturizer",
            "cleanser", "toner", "mask", "scrub", "oil", "essence", "spray",
            "foundation", "lipstick", "eyeshadow", "mascara", "blush", "bronzer",
            "perfume", "fragrance", "cologne", "makeup", "skincare", "haircare"
        }
        
        # Normalize query to check if it's just a generic term (allowing for typos/variations)
        query_tokens = [tok for tok in re.findall(r"[a-z0-9]+", query_lower) if tok]
        is_generic_query = (
            len(query_tokens) == 1 
            and any(generic in query_tokens[0] or query_tokens[0] in generic for generic in generic_category_terms)
        )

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
            "reviews"
        )
        if any(phrase in lowered for phrase in phrases):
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
            if clarification_result.preference_summary:
                preference_summary_from_flow = clarification_result.preference_summary

        # Classification
        t0 = time.perf_counter()
        true_recent_category = self.memory.get_last_user_category()
        intent = classify_intent(user_q)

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
        for target_category, keywords in keyword_category_overrides:
            if any(keyword in lowered_query for keyword in keywords):
                if cat != target_category:
                    metrics.setdefault("keyword_override", True)
                    metrics["original_category"] = cat
                    cat = target_category
                    confidence = max(confidence or 0.0, 0.92)
                break

        if resumed_category and (cat is None or cat == "general"):
            cat = resumed_category

        if preference_summary_from_flow:
            metrics["preference_summary"] = preference_summary_from_flow

        normalized_cat = self._category_for_memory(cat)
        inferred_topics = self._auto_fill_preferences(normalized_cat, user_q)
        if inferred_topics:
            pref_topics = metrics.setdefault("preference_topics", [])
            for topic in inferred_topics:
                if topic not in pref_topics:
                    pref_topics.append(topic)

        current_preferences = self.memory.get_preferences(normalized_cat)
        if current_preferences:
            pref_topics = metrics.setdefault("preference_topics", [])
            for topic in current_preferences.keys():
                if topic not in pref_topics:
                    pref_topics.append(topic)
            metrics["preference_summary"] = self._format_preference_summary(normalized_cat)

        lowered_query = user_q.strip().lower()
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
        if lowered_query in affirmative_tokens and true_recent_category:
            normalized_cat = self._category_for_memory(true_recent_category)
            cat = true_recent_category
            metrics["recent_category"] = true_recent_category
            metrics["context_inherited"] = True
            metrics.setdefault("preference_topics", [])
            for topic in self.memory.get_preferences(normalized_cat).keys():
                if topic not in metrics["preference_topics"]:
                    metrics["preference_topics"].append(topic)
            metrics["preference_summary"] = self._format_preference_summary(normalized_cat)

        clarification_response = self._maybe_begin_clarification_flow(
            cat,
            user_q,
            intent,
            metrics,
            confidence if confidence is not None else 0.0,
            request_id,
            t_start,
            emit,
        )
        if clarification_response is not None:
            return clarification_response

        if (
            not metrics.get("direct_product_info")
            and metrics.get("likely_followup_query")
        ):
            candidate_cats: List[str] = []
            if cat:
                normalized_cat = self._category_for_memory(cat)
                if normalized_cat and normalized_cat != "general":
                    candidate_cats.append(normalized_cat)
            recent_category = metrics.get("recent_category")
            if recent_category:
                normalized_recent = self._category_for_memory(recent_category)
                if normalized_recent and normalized_recent != "general":
                    candidate_cats.append(normalized_recent)
            last_user_cat = self.memory.get_last_user_category()
            if last_user_cat:
                normalized_last = self._category_for_memory(last_user_cat)
                if normalized_last and normalized_last != "general":
                    candidate_cats.append(normalized_last)

            seen_cats: Set[str] = set()
            fallback_product: Optional[Dict[str, Any]] = None
            fallback_category: Optional[str] = None
            for candidate in candidate_cats:
                if not candidate or candidate in seen_cats:
                    continue
                seen_cats.add(candidate)
                entry = self.memory.get_last_product_entry(
                    candidate, min_confidence=RECENT_PRODUCT_MIN_CONFIDENCE
                )
                if entry:
                    fallback_product = dict(entry.product)
                    fallback_category = candidate
                    break

            if fallback_product:
                metrics["direct_product_info"] = fallback_product
                metrics["direct_product_match"] = True
                metrics.setdefault("direct_product_category", fallback_category)
                cat = fallback_category or cat
                confidence = max(confidence or 0.0, 0.85)
                if fallback_category:
                    self.memory.set_last_product(
                        fallback_category,
                        fallback_product,
                        confidence=max(RECENT_PRODUCT_MIN_CONFIDENCE, 0.8),
                        source="followup_seed",
                    )

        if not cat:
            cat = "general"

        continuation_score = metrics.get("continuation_score", 0.0)
        likely_followup_query = self._is_followup_query(user_q, continuation_score)
        metrics["likely_followup_query"] = likely_followup_query

        if not likely_followup_query:
            direct_product_category = metrics.get("direct_product_category")
            if direct_product_category and direct_product_category != cat:
                logger.debug(
                    "req_id=%s stage=direct_product_category_override from=%s to=%s",
                    request_id,
                    cat,
                    direct_product_category,
                )
                cat = direct_product_category
                confidence = max(confidence or 0.0, 0.95)
                metrics["context_inherited"] = False
                metrics["recent_category"] = direct_product_category

        followup_context: Optional[CachedToolContext] = None
        reuse_decision: Optional[Tuple[str, Any, float, float]] = None
        if likely_followup_query:
            metrics["direct_product_match"] = False
            metrics.pop("direct_product_info", None)
            metrics.pop("direct_product_category", None)
            normalized_current = self._category_for_memory(cat)
            entry_current = None
            if normalized_current and normalized_current != "general":
                entry_current = self.memory.get_last_product_entry(
                    normalized_current,
                    min_confidence=RECENT_PRODUCT_MIN_CONFIDENCE,
                )

            if entry_current:
                product = dict(entry_current.product)
                metrics["direct_product_match"] = True
                metrics["direct_product_info"] = product
                metrics["direct_product_category"] = normalized_current
                metrics["recent_category"] = normalized_current
                metrics["direct_product_confidence"] = entry_current.confidence
                metrics["context_inherited"] = True
                cat = normalized_current
                logger.debug(
                    "req_id=%s stage=context_followup_last_product category=%s sku=%s confidence=%.2f",
                    request_id,
                    normalized_current,
                    product.get("sku"),
                    entry_current.confidence,
                )
            else:
                candidate_cats: List[Optional[str]] = []
                if normalized_current and normalized_current != "general":
                    candidate_cats.append(normalized_current)
                direct_cat_hint = self._category_for_memory(metrics.get("direct_product_category"))
                if direct_cat_hint and direct_cat_hint != "general" and direct_cat_hint not in candidate_cats:
                    candidate_cats.append(direct_cat_hint)
                recent_cat_metric = self._category_for_memory(metrics.get("recent_category"))
                if recent_cat_metric and recent_cat_metric != "general" and recent_cat_metric not in candidate_cats:
                    candidate_cats.append(recent_cat_metric)
                for cat_key in self.memory.by_cat.keys():
                    if cat_key and cat_key != "general" and cat_key not in candidate_cats:
                        candidate_cats.append(cat_key)

                found_entry: Optional["ProductMemoryEntry"] = None
                found_category: Optional[str] = None
                for candidate_cat in candidate_cats:
                    entry = self.memory.get_last_product_entry(
                        candidate_cat,
                        min_confidence=RECENT_PRODUCT_MIN_CONFIDENCE,
                    )
                    if entry:
                        found_entry = entry
                        found_category = candidate_cat
                        break

                if found_entry and found_category:
                    product = dict(found_entry.product)
                    metrics["direct_product_match"] = True
                    metrics["direct_product_info"] = product
                    metrics["direct_product_category"] = found_category
                    metrics["recent_category"] = found_category
                    metrics["direct_product_confidence"] = found_entry.confidence
                    metrics["context_inherited"] = True
                    cat = found_category
                    self.memory.set_last_product(
                        found_category,
                        product,
                        confidence=found_entry.confidence,
                        source="followup_memory",
                    )
                    logger.debug(
                        "req_id=%s stage=context_followup_memory category=%s sku=%s confidence=%.2f",
                        request_id,
                        found_category,
                        product.get("sku"),
                        found_entry.confidence,
                    )
                else:
                    followup_context = self._get_followup_context(candidate_cats)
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
                        metrics["reuse_similarity"] = 0.99
                        intent = "RAG"
                        normalized_followup = self._category_for_memory(cat)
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
                    elif normalized_current and normalized_current != "general":
                        metrics["recent_category"] = normalized_current
                        metrics["context_inherited"] = True
                        logger.debug(
                            "req_id=%s stage=context_followup_text_only category=%s",
                            request_id,
                            normalized_current,
                        )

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
        classification_confidence = confidence if confidence is not None else 0.0
        if reuse_decision is None and not direct_product:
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
            prefetch_start = time.perf_counter()
            prefetched = self._prefetch_primary_tool(direct_category, prefetch_query)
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
            enable_tools = False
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
                prefetch_start = time.perf_counter()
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

        if effective_enable_tools and tool_results:
            tool_output = tool_results[0].get("result", {})
            recommendations = tool_output.get("recommendations")
            if tool_output.get("success") and recommendations and not tool_output.get("from_cache"):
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
        if primary_tool_payload:
            # allow both nested {result: {recommendations: [...]}} and flat recommendations key
            nested_result = primary_tool_payload.get("result", {}) or {}
            recs = nested_result.get("recommendations") or primary_tool_payload.get("recommendations")
            if isinstance(recs, list):
                recommendations = recs
        canvas_start = time.perf_counter()
        if not recommendations:
            recommendations = top_recommendations or []
        canvas_spec: Optional[Dict[str, Any]] = None
        if recommendations:
            recommendations = self._rank_products_by_name_similarity(user_q, recommendations, metrics)
            normalized_cat = self._category_for_memory(cat)
            if normalized_cat and normalized_cat != "general" and recommendations:
                self.memory.set_last_product(
                    normalized_cat,
                    recommendations[0],
                    confidence=0.8,
                    source="final_recommendation",
                )
            canvas_input = {
                "recommendations": recommendations,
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
                spoken_response=answer,
            )
            print("Canvas SPEC>>>>>>>=================",canvas_spec)
            if isinstance(canvas_spec, dict):
                canvas_spec.pop("speak", None)
            canvas_spec = self._augment_canvas_spec(canvas_spec, recommendations)
        canvas_component = canvas_spec.get("component") if isinstance(canvas_spec, dict) else None
        log_stage("canvas_spec", canvas_start, component=canvas_component)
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
