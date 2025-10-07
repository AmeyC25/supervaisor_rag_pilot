"""Semantic classification utilities using embeddings and heuristics."""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

from .config import MODEL_EMBED
from .knowledge import load_product_docs_from_json
from .providers import ollama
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
            "shoe": [
                "Tell me about Nike running shoes",
                "What's the heel drop on these sneakers?",
                "How do Adidas shoes fit?",
                "Compare running shoe cushioning",
                "Which shoes are best for marathon training?",
                "Show me the outsole design",
                "What's the stack height of these runners?",
            ],
            "shampoo": [
                "What shampoo is good for dry hair?",
                "Tell me about sulfate-free hair products",
                "Which conditioner works for color-treated hair?",
                "Help me find dandruff shampoo",
                "What's the best scalp treatment?",
                "Show me gentle hair care products",
                "Which Head & Shoulders product should I use?",
            ],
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
            "shoe": {"shoe", "sneaker", "running", "pegasus", "boston", "nike", "adidas", "trainer"},
            "shampoo": {"hair", "shampoo", "conditioner", "scalp", "dandruff", "sulfate", "head", "supreme"},
            "general": set(),
        }

        dynamic_examples: Dict[str, set] = {cat: set(examples) for cat, examples in base_examples.items()}
        product_json_path = os.path.join(os.path.dirname(__file__), "..", "product.json")
        product_json_path = os.path.abspath(product_json_path)
        product_docs = load_product_docs_from_json(product_json_path, verbose=False)

        def tokenize(text: str) -> List[str]:
            return [tok for tok in re.findall(r"[a-zA-Z]+", (text or "").lower()) if tok]

        for doc in product_docs:
            cat = (doc.category or "general").strip().lower() or "general"

            examples = dynamic_examples.setdefault(cat, set())
            keywords = self.category_keywords.setdefault(cat, set())

            friendly_subcat = doc.subcategory.replace("_", " ").strip() if doc.subcategory else ""
            if friendly_subcat and len(examples) < 12:
                examples.add(f"I'm looking for a {friendly_subcat}")
                examples.add(f"Recommend a {friendly_subcat} for me")
            if len(examples) < 12:
                examples.add(f"Tell me about {doc.title}")
            if doc.tags and len(examples) < 12:
                examples.add(f"Do you have something for {doc.tags[0]}?")

            for part in [doc.title, doc.subcategory, doc.brand, doc.model]:
                for token in tokenize(part):
                    keywords.add(token)
            for tag in doc.tags:
                for token in tokenize(tag):
                    keywords.add(token)
            for feature in doc.metadata.get("features", []):
                for token in tokenize(feature):
                    keywords.add(token)
            for benefit in doc.metadata.get("benefits", []):
                for token in tokenize(benefit):
                    keywords.add(token)
            for token in tokenize(doc.content):
                if token in {"serum", "mask", "cream", "cleanser", "moisturizer"}:
                    keywords.add(token)

        return {cat: list(examples) for cat, examples in dynamic_examples.items()}

    def _initialize_embeddings(self):
        print("🧠 Initializing semantic context manager...")
        try:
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

            print(f"✅ Semantic context manager ready with {len(self.category_embeddings)} categories")

        except Exception as exc:  # pragma: no cover - defensive logging
            print(f"⚠️ Error initializing semantic context manager: {exc}")
            print("Falling back to keyword-based classification")

    def _get_embedding(self, text: str) -> Optional[np.ndarray]:
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        try:
            result = ollama.embeddings(
                model=self.embed_model,
                prompt=text,
                keep_alive="30m",
                options={"num_gpu_layers": 9999},
            )
            embedding = np.array(result["embedding"], dtype=np.float32)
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
        if not self.category_embeddings:
            return self._classify_category_fallback(text), 0.5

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
        return max(0.0, continuation_sim - topic_switch_sim * 0.5)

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
    shoe_keywords = [
        "shoe",
        "sneaker",
        "runner",
        "running",
        "pegasus",
        "boston",
        "nike",
        "adidas",
        "sizing",
        "fit",
        "cushioning",
        "drop",
        "heel",
        "stack",
        "outsole",
        "midsole",
        "training",
        "tempo",
        "race",
        "marathon",
    ]
    hair_keywords = [
        "shampoo",
        "conditioner",
        "hair",
        "scalp",
        "dandruff",
        "head & shoulders",
        "supreme",
        "color-treated",
        "sulfate",
        "dry hair",
        "oily hair",
    ]

    shoe_score = sum(1 for kw in shoe_keywords if kw in t)
    hair_score = sum(1 for kw in hair_keywords if kw in t)

    if shoe_score > hair_score:
        return "shoe"
    if hair_score > 0:
        return "shampoo"
    if is_topic_switch(text):
        return "general"
    if recent_category and recent_category != "general" and is_continuation_request(text):
        return recent_category
    if recent_category and recent_category != "general" and len(t.split()) <= 5 and shoe_score == 0 and hair_score == 0:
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


def classify_intent(text: str) -> str:
    t = text.strip().lower()
    chitchat_patterns = ["hi", "hello", "hey", "thanks", "thank you", "ok", "okay", "cool", "great", "awesome"]
    if len(t) <= 5 or any(t.startswith(p) for p in chitchat_patterns):
        return "chitchat"
    question_patterns = [
        "what",
        "how",
        "why",
        "when",
        "where",
        "which",
        "compare",
        "vs",
        "versus",
        "recommend",
        "suggest",
        "best",
        "price",
        "cost",
        "size",
        "fit",
    ]
    if any(pattern in t for pattern in question_patterns):
        return "RAG"
    return "RAG"


def detect_entity(text: str, category: str) -> Optional[str]:
    t = text.lower()
    if category == "shoe":
        for model in ["pegasus 40", "boston 12", "pegasus", "boston"]:
            if model in t:
                return model
        for brand in ["nike", "adidas"]:
            if brand in t:
                return brand
    elif category == "shampoo":
        for product in ["head & shoulders supreme", "supreme", "head & shoulders", "classic clean"]:
            if product in t:
                return product
    return None


__all__ = [
    "SemanticContextManager",
    "semantic_context_manager",
    "classify_category_nlp",
    "classify_category",
    "classify_intent",
    "detect_entity",
    "is_continuation_request",
    "is_topic_switch",
]
