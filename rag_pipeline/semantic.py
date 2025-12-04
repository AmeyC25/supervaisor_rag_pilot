"""Semantic classification utilities using embeddings and heuristics."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
import hashlib
import pickle
import time
from typing import Any, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

import numpy as np

from .config import MODEL_EMBED
from .knowledge import load_product_docs_from_json
from .local_embeddings import embed_text
from .providers import openai_client
from .utils import cosine

if TYPE_CHECKING:  # pragma: no cover
    from .memory import Memory


class SemanticContextManager:
    """Advanced NLP-based context management using embeddings and semantic similarity."""

    def __init__(self, embed_model: str = MODEL_EMBED):
        self.embed_model = embed_model

        self.category_keywords: Dict[str, set] = {}
        self.category_exemplars = self._build_category_exemplars()
        self.continuation_exemplars = [
            "what about others?",
            "tell me more",
            "any alternatives?",
            "how about different options?",
            "what else do you have?",
            "show me more details",
            "others?",
            "more info please",
            "expand on that",
            "give me other choices",
            "give me only a yes/no first",
            "now explain why in one sentence",
            "make it shorter",
            "be more specific",
            "give me details",
            "explain that",
            "clarify this",
            "go deeper",
            "summarize it",
            "break it down",
            "why is that?",
            "how so?",
            "what do you mean?",
            "can you elaborate?",
            "tell me why",
            "explain further",
        ]

        self.topic_switch_exemplars = [
            "let's talk about shoes instead",
            "switch to hair care products",
            "tell me about Nike shoes",
            "I want to ask about shampoo",
            "forget about that, show me sneakers",
            "change topic to running gear",
            "different subject - hair products",
        ]

        self.embedding_cache: Dict[str, np.ndarray] = {}
        self.category_embeddings: Optional[Dict[str, np.ndarray]] = None
        self.continuation_embeddings: Optional[np.ndarray] = None
        self.topic_switch_embeddings: Optional[np.ndarray] = None

        self._initialize_embeddings()

    def _build_category_exemplars(self) -> Dict[str, List[str]]:
        base_examples = {
            
            "general": [
                "Hello how are you?",
                "Thank you for your help",
                "Can you help me?",
                "How does this system work?",
                "What can you do for me?",
                "Thanks for the info",
                "Tell me a fun fact",
            ],
        }

        self.category_keywords = {
    
            "general": set(),
        }

        dynamic_examples: Dict[str, set] = {cat: set(examples) for cat, examples in base_examples.items()}
        product_json_path = os.path.join(os.path.dirname(__file__), "..", "product.json")
        product_json_path = os.path.abspath(product_json_path)
        product_docs = load_product_docs_from_json(product_json_path, verbose=False)

        def tokenize(text: str) -> List[str]:
            return [tok for tok in re.findall(r"[a-zA-Z]+", (text or "").lower()) if tok]

        def add_example(examples: set, text: str, max_examples: int = 25) -> None:
            if len(examples) < max_examples and text:
                examples.add(text.strip())

        for doc in product_docs:
            cat = (doc.category or "general").strip().lower() or "general"
            examples = dynamic_examples.setdefault(cat, set())
            keywords = self.category_keywords.setdefault(cat, set())

            friendly_cat = cat.replace("_", " ")
            title = doc.title.strip() if doc.title else ""
            brand = (doc.brand or "").strip()
            price = getattr(doc, "price", 0.0)
            rating = getattr(doc, "rating", 0.0)
            metadata = doc.metadata or {}
            product_type = (metadata.get("product_type") or "").replace("_", " ").strip()
            tags = doc.tags or []
            features = metadata.get("features", [])
            benefits = metadata.get("benefits", [])
            sizes = metadata.get("sizes_available", [])
            store_location = ""
            if metadata:
                store_location = metadata.get("store_location") or metadata.get("store_floor") or ""

            add_example(examples, f"Tell me about {title}.")
            add_example(examples, f"Do you carry {brand} products in {cat}?")
            if product_type:
                add_example(examples, f"I'm interested in {product_type} options.")
                add_example(examples, f"Compare {title} with other {product_type} items.")
            else:
                add_example(examples, f"Compare {title} with other {cat} items.")

            if price:
                price_str = f"{price:.0f}" if price >= 100 else f"{price:.2f}"
                add_example(examples, f"What is the price of {title}? It was around ${price_str}, right?")

            add_example(examples, f"Which {product_type or cat} from {brand} is best for daily use?")

            if features:
                top_features = ", ".join(features[:2])
                add_example(examples, f"What are the key features of {title}? I heard about {top_features}.")

            if benefits:
                add_example(examples, f"Explain the benefits of {title}, especially {benefits[0]}.")

            if sizes:
                add_example(examples, f"What sizes does {title} come in? I need {sizes[0]}.")

            if rating:
                rating_str = f"{rating:.1f}".rstrip("0").rstrip(".")
                add_example(examples, f"Is {title} rated well? What's the customer rating (~{rating_str}/5)?")

            if tags:
                add_example(examples, f"Do you have something for {tags[0]} in {product_type or cat}?")

            if store_location:
                add_example(examples, f"Where in the store can I find {title}? I think it's near {store_location}.")

            add_example(examples, f"I need a recommendation for {product_type or cat} that fits {brand if brand else 'a trusted brand'}.")

            for part in [doc.title, product_type, doc.brand, doc.model, friendly_cat]:
                for token in tokenize(part or ""):
                    keywords.add(token)
            for tag in doc.tags or []:
                for token in tokenize(tag):
                    keywords.add(token)
            for feature in metadata.get("features", []):
                for token in tokenize(feature):
                    keywords.add(token)
            for benefit in metadata.get("benefits", []):
                for token in tokenize(benefit):
                    keywords.add(token)
            for token in tokenize(doc.content):
                if token in {"serum", "mask", "cream", "cleanser", "moisturizer"}:
                    keywords.add(token)

            if store_location:
                for token in tokenize(store_location):
                    keywords.add(token)

        return {cat: sorted(examples) for cat, examples in dynamic_examples.items()}

    def _initialize_embeddings(self):
        print("🧠 Initializing semantic context manager...")
        try:
            # Build a robust cache key based on model and exemplar content
            cache_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "cache"))
            os.makedirs(cache_dir, exist_ok=True)

            parts = [f"model:{self.embed_model}"]
            for cat in sorted(self.category_exemplars.keys()):
                examples = ",".join(self.category_exemplars[cat])
                parts.append(f"cat:{cat}:{examples}")
            parts.append("cont:" + ",".join(self.continuation_exemplars))
            parts.append("switch:" + ",".join(self.topic_switch_exemplars))
            key_str = "||".join(parts)
            key_hash = hashlib.md5(key_str.encode("utf-8")).hexdigest()
            cache_path = os.path.join(cache_dir, f"semantic_{key_hash}.embeddings.pkl")

            loaded_from_cache = False
            if os.path.exists(cache_path):
                try:
                    with open(cache_path, "rb") as f:
                        cached = pickle.load(f)
                    if cached.get("model") == self.embed_model:
                        self.category_embeddings = {
                            k: np.array(v, dtype=np.float32) for k, v in cached.get("category_embeddings", {}).items()
                        }
                        cont = cached.get("continuation_embeddings")
                        self.continuation_embeddings = np.array(cont, dtype=np.float32) if cont is not None else None
                        ts = cached.get("topic_switch_embeddings")
                        self.topic_switch_embeddings = np.array(ts, dtype=np.float32) if ts is not None else None
                        loaded_from_cache = True
                        print(f"📦 Reused semantic embeddings cache: semantic_{key_hash[:8]}.embeddings.pkl")
                except Exception as e:
                    print(f"⚠️ Failed to load semantic cache: {e}")

            if not loaded_from_cache:
                t0 = time.perf_counter()
                self.category_embeddings = {}
                for category, examples in self.category_exemplars.items():
                    embeddings = []
                    for example in examples:
                        emb = self._get_embedding(example)
                        if emb is not None:
                            embeddings.append(emb)
                    if embeddings:
                        self.category_embeddings[category] = np.mean(embeddings, axis=0)

                cont_embeddings = []
                for example in self.continuation_exemplars:
                    emb = self._get_embedding(example)
                    if emb is not None:
                        cont_embeddings.append(emb)
                if cont_embeddings:
                    self.continuation_embeddings = np.mean(cont_embeddings, axis=0)

                switch_embeddings = []
                for example in self.topic_switch_exemplars:
                    emb = self._get_embedding(example)
                    if emb is not None:
                        switch_embeddings.append(emb)
                if switch_embeddings:
                    self.topic_switch_embeddings = np.mean(switch_embeddings, axis=0)

                # Persist cache
                try:
                    payload = {
                        "model": self.embed_model,
                        "category_embeddings": {k: v.tolist() for k, v in (self.category_embeddings or {}).items()},
                        "continuation_embeddings": None if self.continuation_embeddings is None else self.continuation_embeddings.tolist(),
                        "topic_switch_embeddings": None if self.topic_switch_embeddings is None else self.topic_switch_embeddings.tolist(),
                    }
                    with open(cache_path, "wb") as f:
                        pickle.dump(payload, f)
                    elapsed = (time.perf_counter() - t0) * 1000
                    print(f"💾 Saved semantic embeddings cache in {elapsed:.1f} ms -> semantic_{key_hash[:8]}.embeddings.pkl")
                except Exception as e:
                    print(f"⚠️ Failed to save semantic cache: {e}")

            print(f"✅ Semantic context manager ready with {len(self.category_embeddings)} categories")

        except Exception as exc:  # pragma: no cover - defensive logging
            print(f"⚠️ Error initializing semantic context manager: {exc}")
            print("Falling back to keyword-based classification")

    def _get_embedding(self, text: str) -> Optional[np.ndarray]:
        cached = self.embedding_cache.get(text)
        if cached is not None:
            return cached

        local_vec = embed_text(text)
        if local_vec is not None:
            self.embedding_cache[text] = local_vec
            return local_vec

        try:
            result = openai_client.embeddings.create(input=[text], model=self.embed_model)
            embedding = np.array(result.data[0].embedding, dtype=np.float32)
            self.embedding_cache[text] = embedding
            return embedding
        except Exception as exc:  # pragma: no cover - defensive logging
            print(f"⚠️ Error getting embedding for '{text}': {exc}")
            return None

    def classify_category_semantic(
        self,
        text: str,
        recent_category: Optional[str] = None,
        context_strength: float = 0.7,
    ) -> Tuple[str, float]:
        # print("self.category_embeddings>>>>>>>>>>>.",self.category_embeddings)
        if not self.category_embeddings:
            return self._classify_category_fallback(text), 0.5

        text_lower = text.lower().strip()
        
        # CRITICAL: Detect ambiguous follow-up queries that should inherit recent_category
        # These queries don't have explicit category keywords and must use context
        followup_patterns = [
            'similar', 'more', 'other', 'alternative', 'another', 'different',
            'any more', 'show me more', 'more options', 'other options',
            'cheaper', 'expensive', 'affordable', 'price', 'cost',
            'any other', 'something else', 'what else'
        ]
        
        # Check if this is a short follow-up query without explicit category mention
        is_followup_query = any(pattern in text_lower for pattern in followup_patterns)
        has_explicit_category = any(cat in text_lower for cat in ['haircare', 'hair', 'skincare', 'skin', 'makeup', 'fragrance', 'perfume'])
        
        # If it's a follow-up query without explicit category AND we have recent_category
        # Return recent_category with high confidence
        if is_followup_query and not has_explicit_category and recent_category and recent_category != "general":
            # Verify recent_category is valid
            if recent_category in self.category_embeddings or recent_category in ['haircare', 'skincare', 'makeup', 'fragrance']:
                return recent_category, 0.95

        # EXPLICIT KEYWORD OVERRIDES for common misclassifications
        # (text_lower already defined above)
        
        # Makeup products (often confused with skincare)
        makeup_keywords = [
            'makeup',
            'make up',
            'cosmetics',
            'lipstick',
            'blush',
            'mascara',
            'eyeliner',
            'eyeshadow',
            'foundation',
            'concealer',
            'powder',
            'bronzer',
            'highlighter',
            'lip stain',
            'lip mask',
            'lipstain',
            'lip gloss',
            'lip liner',
            'lip oil',  # Added: lip oil is makeup
            'lip balm',  # Added: lip balm is makeup
            'lip color',  # Added
            'eye makeup',
            'face makeup',
        ]
        if any(keyword in text_lower for keyword in makeup_keywords):
            if 'makeup' in self.category_embeddings:
                return 'makeup', 0.95

        # Haircare products (should not be confused with other categories)
        haircare_keywords = ['shampoo', 'conditioner', 'hair mask', 'hair oil', 
                            'hair spray', 'hair serum', 'hair treatment']
        if any(keyword in text_lower for keyword in haircare_keywords):
            if 'haircare' in self.category_embeddings:
                return 'haircare', 0.95

        # Fragrance products
        fragrance_keywords = ['perfume', 'cologne', 'fragrance', 'scent', 'eau de']
        if any(keyword in text_lower for keyword in fragrance_keywords):
            if 'fragrance' in self.category_embeddings:
                return 'fragrance', 0.95

        skincare_keywords = [
            'skincare', 'skin care', 'serum', 'moisturizer', 'moisturiser', 'dry skin',
            'hydrating', 'hydration', 'cream', 'lotion', 'cleanser', 'toner', 'essence',
        ]
        if any(keyword in text_lower for keyword in skincare_keywords):
            if 'skincare' in self.category_embeddings:
                return 'skincare', 0.95

        text_emb = self._get_embedding(text)
        if text_emb is None:
            return self._classify_category_fallback(text), 0.5

        similarities = {}
        for category, cat_emb in self.category_embeddings.items():
            sim = cosine(text_emb, cat_emb)
            similarities[category] = sim

        best_category = max(similarities, key=similarities.get)
        best_score = similarities[best_category]

        if recent_category and recent_category in similarities:
            recent_score = similarities[recent_category]
            continuation_score = self.detect_continuation_semantic(text)
            if continuation_score > 0.3:
                if continuation_score > 0.4:
                    return recent_category, recent_score * 1.4
                if recent_score > best_score * 0.4:
                    return recent_category, recent_score * 1.2

        return best_category, best_score

    def detect_continuation_semantic(self, text: str) -> float:
        if self.continuation_embeddings is None:
            return 0.0
        text_emb = self._get_embedding(text)
        if text_emb is None:
            return 0.0
        continuation_sim = cosine(text_emb, self.continuation_embeddings)
        topic_switch_sim = 0.0
        if self.topic_switch_embeddings is not None:
            topic_switch_sim = cosine(text_emb, self.topic_switch_embeddings)
        
        score = max(0.0, continuation_sim - topic_switch_sim * 0.5)
        if is_anaphoric(text):
            score = max(score, 0.8)
        return score

    def detect_topic_switch_semantic(self, text: str) -> float:
        if self.topic_switch_embeddings is None:
            return 0.0
        text_emb = self._get_embedding(text)
        if text_emb is None:
            return 0.0
        return cosine(text_emb, self.topic_switch_embeddings)

    def _classify_category_fallback(self, text: str) -> str:
        t = text.lower()
        best_category = "general"
        best_score = 0
        for category, keywords in self.category_keywords.items():
            score = sum(1 for kw in keywords if kw in t)
            if score > best_score:
                best_category = category
                best_score = score
        return best_category if best_score > 0 else "general"


semantic_context_manager = SemanticContextManager()


def classify_category_nlp(
    text: str,
    memory: Optional["Memory"] = None,
    recent_category: Optional[str] = None,
) -> Tuple[str, float, Dict[str, Any]]:
    if not recent_category and memory:
        recent_category = getattr(memory, "last_used_category", None)

    category, confidence = semantic_context_manager.classify_category_semantic(text, recent_category)

    continuation_score = semantic_context_manager.detect_continuation_semantic(text)
    topic_switch_score = semantic_context_manager.detect_topic_switch_semantic(text)

    context_inherited = (
        recent_category
        and category == recent_category
        and category != "general"
        and continuation_score > 0.5
    )

    metrics = {
        "confidence": confidence,
        "continuation_score": continuation_score,
        "topic_switch_score": topic_switch_score,
        "context_inherited": context_inherited,
        "recent_category": recent_category,
        "method": "semantic_nlp",
    }

    return category, confidence, metrics


def is_anaphoric(text: str) -> bool:
    """Detect if a query is anaphoric (e.g., uses pronouns like 'it', 'that')."""
    text = text.lower().strip().replace("?", "")
    tokens = text.split()
    if len(tokens) > 6:
        return False
    pronouns = {"it", "its", "they", "their", "them", "that", "this", "those", "these"}
    return any(p in tokens for p in pronouns)


def is_continuation_request(text: str, use_semantic: bool = True) -> bool:
    if use_semantic:
        continuation_score = semantic_context_manager.detect_continuation_semantic(text)
        if continuation_score > 0.5:
            return True

    t = text.lower().strip()
    if len(t.split()) <= 2:
        return True

    continuation_patterns = [
        r"\b(shorter|longer|brief|concise|detailed|expand|summarize|condense|compress)\b",
        r"\b(make it|keep it|give me)\s+(short|brief|long|detailed)\b",
        r"\b(again|repeat|remind|recall|tell me|show me|go over|review)\b",
        r"\b(once more|one more time|say that again)\b",
        r"\b(explain|clarify|elaborate|more about|details|specifics|breakdown)\b",
        r"\b(what do you mean|can you|could you|would you)\b",
        r"\b(also|additionally|furthermore|moreover|what about|how about|besides)\b",
        r"\b(and|plus|along with|in addition)\b",
        r"^(what about|how about)\s+(others?|them|more|alternatives?)\b",
        r"^(others?|alternatives?|more options?)\??$",
        r"^(what|how|why|which|when|where)\s+(about|if|when|is|was|are|were)\b",
        r"\b(compare|versus|vs|difference|similar|contrast|against)\b",
        r"^(give|show|tell|list|describe|mention)\b",
        r"\b(change|modify|adjust|update|revise)\b",
    ]
    for pattern in continuation_patterns:
        if re.search(pattern, t):
            return True
    return False


def is_topic_switch(text: str) -> bool:
    t = text.lower().strip()
    switch_patterns = [
        r"\b(switch|change|different|new|another|instead)\s+(topic|subject)\b",
        r"\b(forget|ignore|nevermind|different topic)\b",
        r"\b(let's talk about|tell me about)\s+(shoes?|shampoo|hair|nike|adidas|something else)\b",
        r"\b(fine|ok|okay)\.?\s+(switch|change)\s+topic\b",
    ]
    for pattern in switch_patterns:
        if re.search(pattern, t):
            return True
    return False


def classify_category(text: str, memory: Optional["Memory"] = None, recent_category: Optional[str] = None) -> str:
    t = text.lower()

    if is_topic_switch(text):
        return "general"
    if recent_category and recent_category != "general" and is_continuation_request(text):
        return recent_category
    if recent_category and recent_category != "general" and len(t.split()) <= 5:
        ambiguous_patterns = [
            r"\b(it|that|this|they|those|these)\b",
            r"\b(good|bad|better|worse|best|worst)\b",
            r"\b(yes|no|ok|sure|fine|great|cool)\b",
            r"^(why|how|when|where|what|which)\b",
        ]
        for pattern in ambiguous_patterns:
            if re.search(pattern, t):
                return recent_category
    return "general"


class IntentClassifier:
    """Small-footprint intent classifier using heuristics with embedding fallback."""

    def __init__(self, embed_model: str = MODEL_EMBED):
        self.embed_model = embed_model
        self.intent_exemplars: Dict[str, List[str]] = {
            "chitchat": [
                "hi there",
                "hello!",
                "thanks so much",
                "cool, appreciate it",
                "good morning",
                "good evening",
                "nice talking to you",
                "hey, how's it going",
                "that's awesome, thank you",
                "lol that's funny",
            ],
            "RAG": [
                "what is the price of the nike pegasus 40",
                "compare adidas boston 12 versus nike pegasus 40",
                "recommend a shampoo for dry hair",
                "how does the outsole perform on wet roads",
                "which size should I buy for a marathon shoe",
                "check inventory for size 10",
                "does this work for color treated hair",
                "what's the cushioning like on the pegasus 40",
                "list the key features of nike pegasus",
            ],
        }

        self.greeting_prefixes: Tuple[str, ...] = (
            "hi",
            "hello",
            "hey",
            "hola",
            "yo",
            "good morning",
            "good afternoon",
            "good evening",
        )
        self.short_acknowledgements: Set[str] = {
            "thanks",
            "thank you",
            "thank u",
            "thx",
            "cool",
            "great",
            "awesome",
            "nice",
            "sweet",
            "ok",
            "okay",
            "ok thanks",
            "sure",
            "yep",
            "yup",
            "yep thanks",
            "alright",
            "sounds good",
            "makes sense",
            "got it",
            "understood",
            "appreciate it",
            "cheers",
        }
        self.check_in_starters: Set[str] = {
            "yes",
            "no",
            "maybe",
            "hmm",
            "huh",
            "hmmm",
            "hahaha",
            "haha",
            "lol",
            "cool",
            "thanks",
            "ok",
            "okay",
            "sure",
            "great",
            "awesome",
        }
        self.question_triggers: Set[str] = {
            "what",
            "how",
            "why",
            "when",
            "where",
            "which",
            "who",
            "does",
            "do",
            "is",
            "are",
            "can",
            "could",
            "would",
            "should",
            "will",
            "did",
            "list",
        }
        self.command_triggers: Set[str] = {
            "give",
            "show",
            "tell",
            "list",
            "describe",
            "recommend",
            "compare",
            "summarize",
            "explain",
            "suggest",
            "find",
            "search",
            "check",
            "analyze",
            "estimate",
            "provide",
            "share",
        }
        self.intent_embeddings: Dict[str, np.ndarray] = {}
        self.embedding_cache: Dict[str, np.ndarray] = {}

        self._initialize_embeddings()

    def _initialize_embeddings(self) -> None:
        try:
            for intent, examples in self.intent_exemplars.items():
                embeddings = []
                for example in examples:
                    emb = self._get_embedding(example)
                    if emb is not None:
                        embeddings.append(emb)
                if embeddings:
                    self.intent_embeddings[intent] = np.mean(embeddings, axis=0)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"⚠️ Intent classifier initialization failed: {exc}")
            self.intent_embeddings = {}

    def _get_embedding(self, text: str) -> Optional[np.ndarray]:
        key = text.strip().lower()
        if not key:
            return None
        if key in self.embedding_cache:
            return self.embedding_cache[key]

        local_vec = embed_text(text)
        if local_vec is not None:
            self.embedding_cache[key] = local_vec
            return local_vec

        try:
            result = openai_client.embeddings.create(input=[text], model=self.embed_model)
            embedding = np.array(result.data[0].embedding, dtype=np.float32)
            self.embedding_cache[key] = embedding
            return embedding
        except Exception as exc:  # pragma: no cover - defensive
            print(f"⚠️ Intent embedding error: {exc}")
            return None

    def _heuristic_intent(self, text: str) -> Optional[str]:
        stripped = text.strip()
        if not stripped:
            return "chitchat"

        lowered = stripped.lower()
        normalized = re.sub(r"[.!?\s]+$", "", lowered)
        tokens = [tok for tok in re.findall(r"[a-zA-Z']+", lowered)]

        # Strong product/action keywords - always RAG
        # product_action_keywords = ['suggest', 'recommend', 'show', 'find', 'search', 
        #                            'looking for', 'want', 'need', 'get me', 'give me',
        #                            'compare', 'which', 'what', 'how']
        # if any(keyword in lowered for keyword in product_action_keywords):
        #     return "RAG"

        if normalized in self.short_acknowledgements:
            return "chitchat"

        if tokens and tokens[0] in self.question_triggers:
            return "RAG"

        if "?" in stripped:
            return "RAG"

        if tokens and tokens[0] in self.command_triggers:
            return "RAG"

        if len(tokens) <= 3 and tokens and tokens[0] in self.check_in_starters:
            # Very short acknowledgements or follow-ups
            return "chitchat"

        # Greeting-based detection with short remainder
        for prefix in self.greeting_prefixes:
            if lowered.startswith(prefix):
                remainder = lowered[len(prefix):].strip(" ,.!?")
                if not remainder:
                    return "chitchat"
                if remainder in self.short_acknowledgements:
                    return "chitchat"
                remainder_tokens = remainder.split()
                if remainder_tokens and remainder_tokens[0] in self.question_triggers:
                    return "RAG"
                if len(remainder_tokens) <= 3 and not any(
                    token in self.command_triggers or token in self.question_triggers for token in remainder_tokens
                ):
                    return "chitchat"
                break

        # Detect if the first few tokens clearly contain an information request.
        if any(token in self.question_triggers for token in tokens[1:4]):
            return "RAG"

        return None

    def predict(self, text: str) -> str:
        heuristic = self._heuristic_intent(text)
        if heuristic:
            return heuristic

        if not self.intent_embeddings:
            return "RAG"

        query_embedding = self._get_embedding(text)
        if query_embedding is None:
            return "RAG"

        scores = {
            intent: float(cosine(query_embedding, centroid))
            for intent, centroid in self.intent_embeddings.items()
            if centroid is not None
        }
        if not scores:
            return "RAG"

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best_intent, best_score = ranked[0]

        if best_intent == "chitchat":
            rag_score = scores.get("RAG", -1.0)
            if best_score < 0.25:
                return "RAG"
            if rag_score >= best_score - 0.05 and ("?" in text or len(text.split()) > 4):
                return "RAG"

        elif best_score < 0.15:
            return "RAG"

        return best_intent


intent_classifier = IntentClassifier()


def classify_intent(text: str) -> str:
    """Classify a user utterance as chitchat vs. knowledge-seeking (RAG)."""
    try:
        return intent_classifier.predict(text)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"⚠️ Intent classification fallback due to error: {exc}")
        return "RAG"


@dataclass
class EntityEntry:
    doc_id: str
    name: str
    brand: str
    category: str
    product_type: str
    model: str
    tags: List[str]
    metadata: Dict[str, Any]
    aliases: List[str]
    token_sets: List[Set[str]]
    brand_tokens: Set[str]


GENERIC_ENTITY_TOKENS = {
    "price",
    "cost",
    "size",
    "rating",
    "ratings",
    "review",
    "reviews",
    "details",
    "info",
    "information",
    "compare",
    "versus",
    "vs",
    "difference",
    "this",
    "that",
    "it",
    "they",
    "them",
    "item",
    "product",
    "products",
    "thing",
    "stuff",
    "option",
    "options",
}


class EntityResolver:
    """Lightweight entity matcher leveraging product.json metadata."""

    def __init__(self):
        product_json_path = os.path.join(os.path.dirname(__file__), "..", "product.json")
        product_json_path = os.path.abspath(product_json_path)
        self.by_category: Dict[str, List[EntityEntry]] = {}
        self.brand_lookup: Dict[str, Set[str]] = {}
        self.by_id: Dict[str, EntityEntry] = {}
        self._load_entities(product_json_path)

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

    @staticmethod
    def _tokenize(text: str) -> Set[str]:
        return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if token}

    def _load_entities(self, json_path: str) -> None:
        product_docs = load_product_docs_from_json(json_path, verbose=False)
        for doc in product_docs:
            category = (doc.category or "general").strip().lower() or "general"
            aliases: List[str] = []
            brand = (doc.brand or "").strip()
            title = (doc.title or doc.model or doc.id).strip()
            aliases.append(title)
            model = (doc.model or "").strip()
            if model and model.lower() not in {a.lower() for a in aliases}:
                aliases.append(model)

            product_type = (
                doc.metadata.get("product_type")
                or getattr(doc, "subcategory", "")
                or getattr(doc, "product_type", "")
                or ""
            ).replace("_", " ").strip()
            if product_type:
                aliases.append(product_type)

            if brand:
                aliases.append(f"{brand} {product_type}".strip())

            metadata = doc.metadata or {}

            for tag in doc.tags or []:
                clean_tag = tag.replace("_", " ").strip()
                if clean_tag and clean_tag.lower() not in {a.lower() for a in aliases}:
                    aliases.append(clean_tag)

            for key in ["features", "benefits", "sizes_available", "meta_keywords"]:
                values = metadata.get(key)
                if isinstance(values, list):
                    for value in values:
                        clean_value = str(value).replace("_", " ").strip()
                        if clean_value and len(clean_value.split()) <= 6:
                            aliases.append(clean_value)
                elif isinstance(values, str):
                    parts = [segment.strip() for segment in values.split(",") if segment.strip()]
                    for part in parts:
                        if part and len(part.split()) <= 6:
                            aliases.append(part)

            unique_aliases: List[str] = []
            seen = set()
            for alias in aliases:
                norm = alias.lower()
                if norm and norm not in seen:
                    seen.add(norm)
                    unique_aliases.append(alias)

            token_sets = [self._tokenize(alias) for alias in unique_aliases]
            brand_tokens = self._tokenize(brand) if brand else set()

            entry = EntityEntry(
                doc_id=doc.id,
                name=title,
                brand=brand,
                category=category,
                product_type=product_type,
                model=(doc.model or ""),
                tags=list(doc.tags or []),
                metadata=dict(metadata),
                aliases=unique_aliases,
                token_sets=token_sets,
                brand_tokens=brand_tokens,
            )

            self.by_category.setdefault(category, []).append(entry)
            if brand_tokens:
                brand_key = " ".join(sorted(brand_tokens))
                self.brand_lookup.setdefault(brand_key, set()).add(category)
            self.by_id[entry.doc_id] = entry

    def match(self, text: str, category: str) -> Optional[EntityEntry]:
        t = self._normalize(text)
        if not t:
            return None

        tokens = self._tokenize(t)
        filtered_query_tokens = tokens - GENERIC_ENTITY_TOKENS
        candidates = list(self.by_category.get(category, []))
        if not candidates:
            for entries in self.by_category.values():
                candidates.extend(entries)
            if not candidates:
                return None

        best_entry: Optional[EntityEntry] = None
        best_score = 0.0

        for entry in candidates:
            # Exact alias substring check
            for alias in entry.aliases:
                norm_alias = self._normalize(alias)
                alias_tokens = self._tokenize(alias)
                if norm_alias and norm_alias in t and alias_tokens - GENERIC_ENTITY_TOKENS:
                    return entry

            # Token overlap scoring
            for token_set in entry.token_sets:
                if not token_set:
                    continue
                candidate_tokens = token_set - GENERIC_ENTITY_TOKENS
                if not candidate_tokens:
                    continue
                query_tokens = filtered_query_tokens or tokens
                overlap = len(query_tokens & candidate_tokens)
                if overlap == 0:
                    continue
                precision = overlap / len(candidate_tokens)
                recall = overlap / len(query_tokens)
                score = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
                if score > best_score:
                    best_score = score
                    best_entry = entry

            # Brand-only fallback
            if entry.brand_tokens and entry.brand_tokens.issubset(tokens):
                if best_score < 0.2:
                    best_entry = entry
                    best_score = 0.2

        if best_entry and best_score >= 0.25:
            return best_entry

        return None

    def detect(self, text: str, category: str) -> Optional[str]:
        entry = self.match(text, category)
        return entry.name if entry else None

    def infer_brand(self, text: str, category: Optional[str] = None) -> Optional[str]:
        normalized = self._normalize(text)
        if not normalized:
            return None
        tokens = self._tokenize(normalized)
        candidate_entries: List[EntityEntry] = []
        if category and category in self.by_category:
            candidate_entries.extend(self.by_category[category])
        else:
            for entries in self.by_category.values():
                candidate_entries.extend(entries)

        best_brand: Optional[str] = None
        best_score = 0
        for entry in candidate_entries:
            if not entry.brand or not entry.brand_tokens:
                continue
            if entry.brand_tokens.issubset(tokens):
                score = len(entry.brand_tokens)
                if score > best_score:
                    best_brand = entry.brand
                    best_score = score
        return best_brand

    def get_by_id(self, doc_id: Optional[str]) -> Optional[EntityEntry]:
        if not doc_id:
            return None
        return self.by_id.get(doc_id)


entity_resolver = EntityResolver()


def resolve_entity(text: str, category: str) -> Optional[EntityEntry]:
    """Return the detailed entity match (if any) for downstream use."""
    try:
        normalized_category = category.lower() if category else "general"
        return entity_resolver.match(text, normalized_category)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"⚠️ Entity resolution error: {exc}")
        return None


def detect_entity(text: str, category: str) -> Optional[str]:
    """Resolve entities using metadata-driven matching."""
    try:
        return entity_resolver.detect(text, category.lower() if category else "general")
    except Exception as exc:  # pragma: no cover - defensive
        print(f"⚠️ Entity detection fallback due to error: {exc}")
        return None


def infer_brand(text: str, category: Optional[str] = None) -> Optional[str]:
    """Infer brand mention from free-form text."""
    try:
        normalized_category = category.lower() if category else None
        return entity_resolver.infer_brand(text, normalized_category)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"⚠️ Brand inference error: {exc}")
        return None


def get_entity_by_id(doc_id: Optional[str]) -> Optional[EntityEntry]:
    return entity_resolver.get_by_id(doc_id)


__all__ = [
    "SemanticContextManager",
    "semantic_context_manager",
    "IntentClassifier",
    "intent_classifier",
    "EntityEntry",
    "EntityResolver",
    "entity_resolver",
    "resolve_entity",
    "infer_brand",
    "get_entity_by_id",
    "classify_category_nlp",
    "classify_category",
    "classify_intent",
    "detect_entity",
    "is_continuation_request",
    "is_topic_switch",
]
