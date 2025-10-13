import json
import os
import logging
import time
import hashlib
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from openai import OpenAI

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - fallback when dependency missing
    SentenceTransformer = None  # type: ignore

# Configure logging once per module
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PRODUCT_FORM_TERMS: Dict[str, set[str]] = {
    "oil": {"oil", "oils"},
    "serum": {"serum", "serums"},
    "shampoo": {"shampoo", "shampoos"},
    "conditioner": {"conditioner", "conditioners"},
    "mask": {"mask", "masks"},
    "cream": {"cream", "creams"},
    "lotion": {"lotion", "lotions"},
    "balm": {"balm", "balms"},
    "spray": {"spray", "sprays", "mist", "mists"},
    "toner": {"toner", "toners"},
    "cleanser": {"cleanser", "cleansers", "wash"},
    "moisturizer": {"moisturizer", "moisturizers", "moisturizing"},
    "gel": {"gel", "gels"},
    "primer": {"primer", "primers"},
    "foundation": {"foundation", "foundations"},
    "lipstick": {"lipstick", "lipsticks"},
    "gloss": {"gloss", "glosses"},
    "palette": {"palette", "palettes"},
    "mascara": {"mascara", "mascaras"},
}

# Initialize OpenAI client lazily (only when needed)
_client = None

def get_openai_client():
    """Get or initialize OpenAI client lazily."""
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            _client = OpenAI(api_key=api_key)
        else:
            logger.warning("OPENAI_API_KEY not set - AI mode will not work")
    return _client

class ProductRecommendationSystem:
    def __init__(self, openai_api_key: str, products_file_path: str, keyword_mappings_path: str = None):
        """Initialize the recommendation system.

        The updated pipeline favours a fast, local semantic search path backed by
        SentenceTransformer embeddings and metadata-aware scoring. Optional
        ChatGPT re-ranking is still available for callers who want extra
        reasoning, but the system no longer depends on it for baseline quality.
        """

        self.openai_api_key = openai_api_key
        self.products_file_path = products_file_path
        self.products_file_signature = self._compute_file_signature(products_file_path)
        self.products_data = self._load_products()

        # Embedding infrastructure
        self.embedder, self.embedding_model_name = self._load_embedder()
        self.product_embeddings: Optional[np.ndarray] = None
        self.product_keywords: List[set[str]] = []
        self.product_title_tokens: List[set[str]] = []
        self.product_texts: List[str] = []
        self.category_index: Dict[str, List[int]] = {}
        self._build_embedding_index()

    @staticmethod
    def _compute_file_signature(file_path: str) -> Optional[str]:
        """Return a stable hash of the source JSON file to manage embedding cache."""

        try:
            digest = hashlib.md5()
            with open(file_path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()
        except FileNotFoundError:
            logger.warning("Products file %s not found during signature computation", file_path)
            return None

    def _load_products(self) -> List[Dict[str, Any]]:
        """Load products data from JSON file."""
        try:
            with open(self.products_file_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
                
                # Handle nested JSON structure
                if isinstance(data, dict) and "products" in data:
                    products = data["products"]
                    logger.info(f"Loaded {len(products)} products from {self.products_file_path}")
                elif isinstance(data, list):
                    products = data
                    logger.info(f"Loaded {len(products)} products from {self.products_file_path}")
                else:
                    logger.error(f"Unexpected JSON structure in {self.products_file_path}")
                    return []
                
                return products
        except FileNotFoundError:
            logger.error(f"Products file not found: {self.products_file_path}")
            return []
        except json.JSONDecodeError as e:
            logger.error(f"Error parsing JSON file: {e}")
            return []

    
    
    
    def _load_embedder(self) -> Tuple[Optional[SentenceTransformer], Optional[str]]:
        """Load the local embedding model if available."""

        if SentenceTransformer is None:
            logger.warning("sentence-transformers not installed; fast recommendations will use keyword scoring only")
            return None, None

        # Prefer the fine-tuned model that ships with the repository
        custom_model_dir = Path(__file__).resolve().parent / "custom_product_model"
        if custom_model_dir.exists():
            try:
                logger.info("Loading custom embedding model from %s", custom_model_dir)
                model = SentenceTransformer(str(custom_model_dir), device="cpu")
                return model, "custom_product_model"
            except Exception as err:
                logger.warning("Failed to load custom embedding model: %s", err)

        # Fall back to a lightweight public model if network/cache allows
        fallback_model_id = "sentence-transformers/all-MiniLM-L6-v2"
        try:
            logger.info("Falling back to default embedding model %s", fallback_model_id)
            model = SentenceTransformer(fallback_model_id, device="cpu")
            return model, fallback_model_id
        except Exception as err:
            logger.warning("Could not load fallback embedding model: %s", err)
            return None, None

    def _build_embedding_index(self) -> None:
        """Prepare semantic representations, keyword sets, and category indices."""

        if not self.products_data:
            logger.warning("No products loaded; recommendation index will be empty")
            return

        self.product_texts = [self._build_search_document(product) for product in self.products_data]
        self.product_keywords = [self._extract_keywords(product) for product in self.products_data]
        self.product_title_tokens = [self._extract_title_tokens(product) for product in self.products_data]

        category_map: Dict[str, List[int]] = {}
        for idx, product in enumerate(self.products_data):
            category = str(product.get("category", "")).lower().strip()
            if category:
                category_map.setdefault(category, []).append(idx)
        self.category_index = category_map

        if self.embedder is None:
            logger.warning("Embedding model unavailable; fast recommendations will rely on metadata overlap only")
            return

        self.product_embeddings = self._load_or_create_embeddings(self.product_texts)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple alphanumeric tokenization with a 3 character minimum."""

        tokens = []
        current = []
        for char in text.lower():
            if char.isalnum():
                current.append(char)
            elif current:
                token = "".join(current)
                if len(token) >= 3:
                    tokens.append(token)
                current = []
        if current:
            token = "".join(current)
            if len(token) >= 3:
                tokens.append(token)
        return tokens

    def _build_search_document(self, product: Dict[str, Any]) -> str:
        """Combine rich product metadata into a single search document string."""

        parts: List[str] = []
        category = product.get("category")
        if category:
            parts.append(str(category))

        title = product.get("title")
        if title:
            parts.append(str(title))

        brand = product.get("brand")
        if brand:
            parts.append(str(brand))

        product_type = product.get("product_type")
        if product_type:
            parts.append(str(product_type))

        description = product.get("description")
        if description:
            parts.append(str(description))

        features = product.get("features", [])
        if isinstance(features, Sequence) and not isinstance(features, (str, bytes)):
            parts.extend(str(feat) for feat in features)

        tags = product.get("tags", [])
        if isinstance(tags, Sequence) and not isinstance(tags, (str, bytes)):
            parts.extend(str(tag) for tag in tags)

        reviews = product.get("reviews", [])
        if isinstance(reviews, Sequence) and not isinstance(reviews, (str, bytes)):
            for review in reviews[:3]:
                if isinstance(review, dict):
                    parts.append(str(review.get("title", "")))
                    parts.append(str(review.get("description", "")))

        return " \n".join(part for part in parts if part)

    def _extract_keywords(self, product: Dict[str, Any]) -> set[str]:
        """Pre-compute keyword features for quick metadata scoring."""

        keyword_sources: List[str] = []
        for field in ("title", "brand", "category", "product_type", "description"):
            value = product.get(field)
            if isinstance(value, str):
                keyword_sources.append(value)

        features = product.get("features", [])
        if isinstance(features, Sequence) and not isinstance(features, (str, bytes)):
            keyword_sources.extend(str(item) for item in features)

        tags = product.get("tags", [])
        if isinstance(tags, Sequence) and not isinstance(tags, (str, bytes)):
            keyword_sources.extend(str(item) for item in tags)

        return set(self._tokenize(" ".join(keyword_sources)))

    def _extract_title_tokens(self, product: Dict[str, Any]) -> set[str]:
        """Capture tokens from title and product_type for intent alignment."""

        sources: List[str] = []
        title = product.get("title")
        if isinstance(title, str):
            sources.append(title)
        product_type = product.get("product_type")
        if isinstance(product_type, str):
            sources.append(product_type)
        return set(self._tokenize(" ".join(sources)))

    def _load_or_create_embeddings(self, documents: List[str]) -> np.ndarray:
        """Load embeddings from cache if valid, otherwise encode freshly.

        Robustness improvements:
        - Accept both list and numpy arrays in existing caches
        - Validate document count in addition to signature and model
        - Prefer a stable cache under rag_pipeline/cache with signature+model hash
        - Seamlessly migrate a valid legacy cache (product.embeddings.pkl) to the new location
        """

        assert self.embedder is not None, "Embedder must be available to create embeddings"

        # Legacy path (next to product.json)
        legacy_cache_path = Path(self.products_file_path).with_suffix(".embeddings.pkl")

        # Stable cache path under repo cache directory
        cache_dir = (Path(__file__).resolve().parent / ".." / "cache").resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = f"{self.products_file_signature}:{self.embedding_model_name}:{len(documents)}"
        key_hash = hashlib.md5(key.encode("utf-8")).hexdigest()
        stable_cache_path = cache_dir / f"product_index_{key_hash}.embeddings.pkl"

        def _try_load(path: Path) -> Optional[np.ndarray]:
            if not path.exists():
                return None
            try:
                with open(path, "rb") as handle:
                    payload = pickle.load(handle)
                sig_ok = payload.get("signature") == self.products_file_signature
                model_ok = payload.get("model") == self.embedding_model_name
                # Accept caches that at least match length even if older schema is missing doc_count
                embs = payload.get("embeddings")
                if isinstance(embs, (list, np.ndarray)):
                    arr = np.array(embs, dtype=np.float32)
                else:
                    arr = None
                len_ok = arr is not None and arr.shape[0] == len(documents)
                if (sig_ok and model_ok and len_ok) or (model_ok and len_ok and payload.get("signature") in (None, "")):
                    logger.info("Loaded cached embeddings from %s", path)
                    return arr  # type: ignore[return-value]
            except Exception as err:
                logger.warning("Failed to read embedding cache %s: %s", path, err)
            return None

        # Try stable cache first
        arr = _try_load(stable_cache_path)
        if arr is None:
            # Try legacy cache
            arr = _try_load(legacy_cache_path)
            # If legacy succeeded, migrate to stable path
            if arr is not None:
                try:
                    with open(stable_cache_path, "wb") as handle:
                        pickle.dump(
                            {
                                "signature": self.products_file_signature,
                                "model": self.embedding_model_name,
                                "doc_count": len(documents),
                                "embeddings": arr.tolist(),
                            },
                            handle,
                        )
                    logger.info("Migrated legacy embedding cache to %s", stable_cache_path)
                except Exception as err:
                    logger.warning("Could not migrate legacy cache: %s", err)

        if arr is not None:
            return arr

        logger.info("Encoding %d products with %s", len(documents), self.embedding_model_name)
        embeddings = self.embedder.encode(
            documents,
            batch_size=min(32, max(4, len(documents))),
            show_progress_bar=False,
            normalize_embeddings=True,
        )

        # Persist to stable cache path
        try:
            with open(stable_cache_path, "wb") as handle:
                pickle.dump(
                    {
                        "signature": self.products_file_signature,
                        "model": self.embedding_model_name,
                        "doc_count": len(documents),
                        "embeddings": embeddings.tolist(),
                    },
                    handle,
                )
            logger.info("Persisted embedding cache to %s", stable_cache_path)
        except Exception as err:
            logger.warning("Could not persist embedding cache: %s", err)

        return np.array(embeddings, dtype=np.float32)

    def _create_product_summary(self, product: Dict[str, Any]) -> str:
        """
        Create comprehensive product summary for ChatGPT.
        Includes ALL relevant fields from your product data.
        """
        # Extract all relevant fields
        title = product.get('title', 'N/A')
        brand = product.get('brand', 'N/A')
        category = product.get('category', 'N/A')
        product_type = product.get('product_type', 'N/A')
        price = product.get('price', 'N/A')
        rating = product.get('rating', 'N/A')
        description = product.get('description', '')[:200]  # First 200 chars
        
        # Features
        features = product.get('features', [])
        features_str = ', '.join(str(f) for f in features[:5]) if features else 'N/A'
        
        # Tags
        tags = product.get('tags', [])
        tags_str = ', '.join(str(t) for t in tags) if tags else 'N/A'
        
        # Availability
        availability = product.get('availability', 'N/A')
        is_bestseller = "✓ Bestseller" if product.get('is_bestseller') else ""
        
        # Build comprehensive summary
        summary_parts = [
            f"Title: {title}",
            f"Brand: {brand}",
            f"Category: {category}",
            f"Type: {product_type}",
            f"Price: ${price}",
            f"Rating: {rating}/5",
            f"Features: {features_str}",
        ]
        
        if description:
            summary_parts.append(f"Description: {description}")
        if tags_str != 'N/A':
            summary_parts.append(f"Tags: {tags_str}")
        if availability != 'N/A':
            summary_parts.append(f"Stock: {availability}")
        if is_bestseller:
            summary_parts.append(is_bestseller)
        
        return " | ".join(summary_parts)

    def get_product_info(self, sku: str) -> Dict[str, Any]:
        """Get information about a specific product by SKU."""
        for product in self.products_data:
            if str(product.get('sku')) == str(sku):
                return {
                    "success": True,
                    "product": product
                }
        
        return {
            "success": False,
            "message": f"Product with SKU {sku} not found"
        }

    def get_recommendations(
        self,
        user_query: str,
        num_recommendations: int = 5,
        fast_mode: bool = False,
        category: str | None = None,
    ) -> Dict[str, Any]:
        """Return products that best match the supplied natural language query."""

        start_time = time.time()

        if not self.products_data:
            return {
                "success": False,
                "message": "No products available",
                "query": user_query,
            }

        candidate_scores = self._fast_candidate_scores(
            user_query=user_query,
            category_filter=category,
            max_candidates=max(10, num_recommendations * 3),
        )

        if not candidate_scores:
            message = f"No products found in category '{category}'" if category else "No matching products"
            return {
                "success": False,
                "message": message,
                "query": user_query,
            }

        client = get_openai_client() if not fast_mode and self.openai_api_key else None
        if client is not None:
            try:
                return self._recommend_with_ai(
                    client=client,
                    user_query=user_query,
                    candidate_scores=candidate_scores,
                    num_recommendations=num_recommendations,
                    start_time=start_time,
                    category_filter=category,
                )
            except Exception as err:
                logger.warning("AI re-rank failed (%s); falling back to fast mode", err, exc_info=True)

        return self._format_fast_response(
            user_query=user_query,
            candidate_scores=candidate_scores,
            num_recommendations=num_recommendations,
            start_time=start_time,
            category_filter=category,
        )

    def _fast_candidate_scores(
        self,
        user_query: str,
        category_filter: Optional[str],
        max_candidates: int,
    ) -> List[Tuple[float, float, float, int, List[str]]]:
        """Score products using embeddings (if available) plus metadata heuristics."""

        query_tokens = set(self._tokenize(user_query))
        if not query_tokens:
            query_tokens = set(self._tokenize(user_query + " product"))

        important_terms = self._extract_important_terms(query_tokens)

        if self.product_embeddings is not None and self.embedder is not None:
            query_embedding = self.embedder.encode(
                [user_query],
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0]
            similarity_scores = self.product_embeddings @ np.array(query_embedding, dtype=np.float32)
        else:
            similarity_scores = np.zeros(len(self.products_data), dtype=np.float32)

        candidate_indices: Sequence[int]
        if category_filter:
            filter_key = category_filter.lower().strip()
            candidate_indices = self.category_index.get(filter_key, [])
        else:
            candidate_indices = range(len(self.products_data))

        scored: List[Tuple[float, float, float, int, List[str]]] = []
        for idx in candidate_indices:
            product = self.products_data[idx]
            similarity = float(similarity_scores[idx])
            metadata_boost, reasons = self._metadata_boost(idx, product, query_tokens, important_terms)
            combined_score = similarity + metadata_boost
            scored.append((combined_score, similarity, metadata_boost, idx, reasons))

        scored.sort(key=lambda item: item[0], reverse=True)
        if important_terms:
            filtered = [entry for entry in scored if self._product_matches_terms(entry[3], important_terms)]
            if filtered:
                scored = filtered
        return scored[:max_candidates]

    def _metadata_boost(
        self,
        idx: int,
        product: Dict[str, Any],
        query_tokens: set[str],
        important_terms: set[str],
    ) -> Tuple[float, List[str]]:
        """Boost semantic similarity scores with lightweight structured signals."""

        boost = 0.0
        reasons: List[str] = []
        keywords = self.product_keywords[idx] if idx < len(self.product_keywords) else set()
        title_tokens = self.product_title_tokens[idx] if idx < len(self.product_title_tokens) else set()

        if important_terms:
            matched_terms = [term for term in important_terms if self._matches_term(term, keywords, title_tokens)]
            if matched_terms:
                boost += 0.12 * len(matched_terms)
                reasons.append(f"product form: {', '.join(matched_terms)}")

        overlap = query_tokens.intersection(keywords)
        if overlap:
            extra = min(len(overlap), 5) * 0.02
            boost += extra
            reasons.append(f"keywords: {', '.join(sorted(overlap)[:3])}")

        brand = str(product.get("brand", "")).lower()
        if brand and brand in " ".join(query_tokens):
            boost += 0.05
            reasons.append(f"brand match ({brand})")

        product_type = str(product.get("product_type", "")).lower()
        if product_type and any(token in product_type for token in query_tokens):
            boost += 0.08
            reasons.append(f"product type match ({product_type})")

        category = str(product.get("category", "")).lower()
        if category and any(token in category for token in query_tokens):
            boost += 0.06
            reasons.append(f"category match ({category})")

        features = product.get("features", [])
        if isinstance(features, Sequence) and not isinstance(features, (str, bytes)):
            feature_tokens = set()
            for feat in features:
                feature_tokens.update(self._tokenize(str(feat)))
            feat_overlap = query_tokens.intersection(feature_tokens)
            if feat_overlap:
                boost += 0.03 * min(len(feat_overlap), 4)
                reasons.append(f"features: {', '.join(sorted(feat_overlap)[:2])}")

        rating = product.get("rating") or 0
        if isinstance(rating, (int, float)) and rating:
            bonus = max(rating - 4.0, 0.0) * 0.04
            if bonus:
                boost += bonus
                reasons.append(f"rating {rating}")

        if product.get("is_bestseller"):
            boost += 0.02
            reasons.append("bestseller")

        discount = product.get("discount_percentage")
        if isinstance(discount, (int, float)) and discount > 0:
            boost += min(discount, 40) * 0.001
            reasons.append(f"{discount}% off")

        return boost, reasons

    def _extract_important_terms(self, query_tokens: set[str]) -> set[str]:
        """Identify product-form terms (oil, serum...) that should be enforced."""

        important: set[str] = set()
        for canonical, variants in PRODUCT_FORM_TERMS.items():
            if query_tokens.intersection(variants):
                important.add(canonical)
        return important

    def _matches_term(self, term: str, keywords: set[str], title_tokens: set[str]) -> bool:
        variants = PRODUCT_FORM_TERMS.get(term, {term})
        return bool((keywords | title_tokens).intersection(variants))

    def _product_matches_terms(self, idx: int, important_terms: set[str]) -> bool:
        if not important_terms:
            return True
        keywords = self.product_keywords[idx] if idx < len(self.product_keywords) else set()
        title_tokens = self.product_title_tokens[idx] if idx < len(self.product_title_tokens) else set()
        return all(self._matches_term(term, keywords, title_tokens) for term in important_terms)

    def _format_fast_response(
        self,
        user_query: str,
        candidate_scores: List[Tuple[float, float, float, int, List[str]]],
        num_recommendations: int,
        start_time: float,
        category_filter: Optional[str],
    ) -> Dict[str, Any]:
        """Serialize fast-path recommendations with scoring diagnostics."""

        selected = candidate_scores[:num_recommendations]
        recommendations = []
        analysis_lines = []

        for rank, (combined_score, similarity, metadata_boost, idx, reasons) in enumerate(selected, start=1):
            product = self.products_data[idx]
            recommendations.append(
                {
                    "sku": product.get("sku"),
                    "title": product.get("title"),
                    "brand": product.get("brand"),
                    "category": product.get("category"),
                    "product_type": product.get("product_type"),
                    "gender": product.get("gender"),
                    "price": product.get("price"),
                    "discount_percentage": product.get("discount_percentage"),
                    "availability": product.get("availability"),
                    "is_bestseller": product.get("is_bestseller"),
                    "description": product.get("description"),
                    "features": product.get("features", []),
                    "tags": product.get("tags", []),
                    "sizes_available": product.get("sizes_available", []),
                    "image": product.get("image"),
                    "ugc_images": product.get("ugc_images", []),
                    "buy_link": product.get("buy_link"),
                    "rating": product.get("rating"),
                    "reviews": product.get("reviews", []),
                    "awards": product.get("awards", []),
                    "similar_products": product.get("similar_products", []),
                    "position": product.get("position"),
                    "match_score": round(combined_score, 4),
                    "semantic_similarity": round(similarity, 4),
                    "metadata_boost": round(metadata_boost, 4),
                    "match_reasons": reasons,
                }
            )

            if reasons:
                analysis_lines.append(f"{rank}. {product.get('title')}: {', '.join(reasons)}")

        total_time = time.time() - start_time
        analysis_text = " | ".join(analysis_lines) if analysis_lines else "Semantic similarity driven picks"
        if category_filter:
            filter_key = category_filter.lower().strip()
            inspected_count = len(self.category_index.get(filter_key, []))
        else:
            inspected_count = len(self.products_data)
        if inspected_count == 0:
            inspected_count = len(self.products_data)

        return {
            "success": True,
            "query": user_query,
            "analysis": analysis_text,
            "recommendations": recommendations,
            "total_products_analyzed": inspected_count,
            "elapsed_seconds": round(total_time, 3),
            "strategy": "embedding_fast",
        }

    def _recommend_with_ai(
        self,
        client: OpenAI,
        user_query: str,
        candidate_scores: List[Tuple[float, float, float, int, List[str]]],
        num_recommendations: int,
        start_time: float,
        category_filter: Optional[str],
    ) -> Dict[str, Any]:
        """Re-rank embedding results with GPT using a compact candidate set."""

        top_candidates = candidate_scores[: max(num_recommendations * 2, 10)]
        candidate_payload = []
        for display_index, (_, similarity, metadata_boost, idx, reasons) in enumerate(top_candidates, start=1):
            product = self.products_data[idx]
            candidate_payload.append(
                {
                    "display_index": display_index,
                    "product_idx": idx,
                    "sku": product.get("sku"),
                    "title": product.get("title"),
                    "brand": product.get("brand"),
                    "category": product.get("category"),
                    "product_type": product.get("product_type"),
                    "score": round(similarity + metadata_boost, 4),
                    "summary": self._create_product_summary(product),
                    "reasons": reasons,
                }
            )

        candidate_lines = [
            f"{c['display_index']}. SKU {c['sku']} | Score {c['score']}: {c['summary']}"
            for c in candidate_payload
        ]

        prompt = (
            "You are an expert beauty and personal care product curator. "
            "Select the most relevant products for the shopper."
            "\n\nUSER QUERY:\n"
            f"{user_query}\n\nCANDIDATE PRODUCTS:\n"
            + "\n".join(candidate_lines)
            + "\n\nReturn a JSON object with an 'analysis' string and a 'recommendations' array. "
            "Each recommendation must include 'candidate_display_index' (the number from the list above) "
            "and a short 'reason'. Limit to the top "
            f"{num_recommendations} products."
        )

        api_start = time.time()
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert retail stylist. Respond with strict JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=350,
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        api_elapsed = time.time() - api_start
        logger.info("AI re-rank call completed in %.3fs", api_elapsed)

        content = response.choices[0].message.content.strip()
        if "```" in content:
            content = content.split("```", maxsplit=2)[1].strip()

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as err:
            raise ValueError(f"Unable to parse AI response: {err}") from err

        selected = []
        for item in parsed.get("recommendations", [])[:num_recommendations]:
            display_index = int(item.get("candidate_display_index", 0))
            if not 1 <= display_index <= len(candidate_payload):
                continue
            selected.append((candidate_payload[display_index - 1], item.get("reason", "")))

        if not selected:
            logger.warning("AI response returned no valid recommendations; using fast results")
            return self._format_fast_response(
                user_query=user_query,
                candidate_scores=candidate_scores,
                num_recommendations=num_recommendations,
                start_time=start_time,
                category_filter=category_filter,
            )

        recommendations = []
        analysis_lines = []
        for rank, (candidate, reason) in enumerate(selected, start=1):
            product = self.products_data[candidate["product_idx"]]
            recommendations.append(
                {
                    "sku": product.get("sku"),
                    "title": product.get("title"),
                    "brand": product.get("brand"),
                    "category": product.get("category"),
                    "product_type": product.get("product_type"),
                    "gender": product.get("gender"),
                    "price": product.get("price"),
                    "discount_percentage": product.get("discount_percentage"),
                    "availability": product.get("availability"),
                    "is_bestseller": product.get("is_bestseller"),
                    "description": product.get("description"),
                    "features": product.get("features", []),
                    "tags": product.get("tags", []),
                    "sizes_available": product.get("sizes_available", []),
                    "image": product.get("image"),
                    "ugc_images": product.get("ugc_images", []),
                    "buy_link": product.get("buy_link"),
                    "rating": product.get("rating"),
                    "reviews": product.get("reviews", []),
                    "awards": product.get("awards", []),
                    "similar_products": product.get("similar_products", []),
                    "position": product.get("position"),
                    "match_score": candidate["score"],
                    "match_reasons": candidate.get("reasons", []),
                    "ai_reason": reason,
                }
            )
            analysis_lines.append(f"{rank}. {product.get('title')}: {reason}")

        total_time = time.time() - start_time
        return {
            "success": True,
            "query": user_query,
            "analysis": parsed.get("analysis") or " | ".join(analysis_lines),
            "recommendations": recommendations,
            "total_products_analyzed": len(self.products_data),
            "elapsed_seconds": round(total_time, 3),
            "strategy": "embedding_plus_ai",
        }
