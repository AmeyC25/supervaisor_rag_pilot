"""Knowledge-base loaders and helpers."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from enhanced_knowledge_base import ProductDoc


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Safely convert values to float without crashing on blanks."""
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_list(value: Any) -> List[str]:
    """Ensure metadata fields expected as lists are sanitized."""
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        return [segment.strip() for segment in value.split(",") if segment.strip()]
    return []

def _normalize_category(value: str) -> str:
    """Map raw category strings to canonical pipeline categories."""
    if not value:
        return "general"
    lowered = value.strip().lower()
    replacements = {
        "hair": "haircare",
        "hair care": "haircare",
        "hair-care": "haircare",
        "hair_care": "haircare",
        "skin care": "skincare",
        "skin-care": "skincare",
        "skin_care": "skincare",
        "fragrances": "fragrance",
        "perfumes": "fragrance",
        "cosmetics": "makeup",
        "beauty": "makeup",
    }
    return replacements.get(lowered, lowered.replace(" ", "_"))


def _build_store_lookup(data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Build a lookup table for store sections keyed by names and ids."""
    store_sections: Dict[str, Dict[str, Any]] = {}
    for floor in data.get("store", {}).get("floors", []):
        floor_label = floor.get("label") or f"Floor {floor.get('floor')}"
        for section in floor.get("sections", []):
            key_candidates = [
                (section.get("display_name") or "").strip().lower(),
                (section.get("section_id") or "").strip().lower(),
            ]
            section_payload = {
                "floor": floor_label,
                "location_text": section.get("location_text"),
                "location_image": section.get("location_image"),
                "isle_image": section.get("isle_image"),
            }
            for key in key_candidates:
                if key:
                    store_sections[key] = section_payload
    return store_sections


def load_product_docs_from_json(json_path: str, *, verbose: bool = True) -> List[ProductDoc]:
    """
    Convert product.json records into ProductDoc entries consumable by the vector index.
    Falls back to an empty list if the file cannot be read.
    """
    if not os.path.exists(json_path):
        if verbose:
            print(f"⚠️  product.json not found at {json_path}")
        return []

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        if verbose:
            print(f"⚠️  Unable to parse {json_path}: {exc}")
        return []

    store_sections = _build_store_lookup(data)
    product_docs: List[ProductDoc] = []

    for idx, product in enumerate(data.get("products", [])):
        sku = str(product.get("sku") or f"product_{idx}")
        title = (product.get("title") or sku).strip()
        category_raw = (product.get("category") or "general").strip()
        subcategory_raw = (product.get("product_type") or category_raw).strip()
        category = _normalize_category(category_raw)
        subcategory_normalized = _normalize_category(subcategory_raw)
        subcategory = subcategory_normalized if subcategory_normalized != category else subcategory_raw.lower()
        brand = (product.get("brand") or "unknown").strip()
        model = sku.strip()
        price = _safe_float(product.get("price"))
        rating = _safe_float(product.get("rating"))
        tags = _coerce_list(product.get("tags"))
        features = _coerce_list(product.get("features"))
        benefits = _coerce_list(product.get("benefits"))
        sizes = _coerce_list(product.get("sizes_available"))

        location_key_candidates = [
            category,
            category_raw.lower(),
        ]
        location_info = {}
        for key in location_key_candidates:
            if key in store_sections:
                location_info = store_sections[key]
                break

        review_snippets: List[str] = []
        for review in (product.get("reviews") or [])[:3]:
            parts = []
            if review.get("title"):
                parts.append(review["title"].strip())
            if review.get("description"):
                parts.append(review["description"].strip())
            snippet = " - ".join(parts)
            if review.get("rating") not in (None, "", "-"):
                snippet = f"{review.get('rating')}/5: {snippet}" if snippet else f"{review.get('rating')}/5"
            if snippet:
                review_snippets.append(snippet)

        ugc_snippets: List[str] = []
        for img in product.get("ugc_images") or []:
            title_part = (img.get("title") or "").strip()
            subtitle_part = (img.get("subtitle") or "").strip()
            combined = ": ".join(filter(None, [title_part, subtitle_part])).strip()
            if combined:
                ugc_snippets.append(combined)

        content_sections = [
            product.get("description") or "",
        ]
        if features:
            content_sections.append("FEATURES: " + "; ".join(features))
        if benefits:
            content_sections.append("BENEFITS: " + "; ".join(benefits))
        if sizes:
            content_sections.append("SIZES AVAILABLE: " + ", ".join(sizes))
        if product.get("ingredients"):
            content_sections.append("INGREDIENTS: " + product["ingredients"])
        if ugc_snippets:
            content_sections.append("CUSTOMER EXPERIENCES: " + " | ".join(ugc_snippets))
        if review_snippets:
            content_sections.append("REVIEWS: " + " | ".join(review_snippets))
        if location_info.get("location_text"):
            content_sections.append("STORE LOCATION: " + location_info["location_text"])

        content = "\n\n".join([section for section in content_sections if section])

        metadata = {
            "sku": sku,
            "original_price": product.get("original_price"),
            "discount_percentage": product.get("discount_percentage"),
            "availability": product.get("availability"),
            "sizes_available": sizes,
            "features": features,
            "benefits": benefits,
            "color": product.get("color"),
            "material": product.get("material"),
            "buy_link": product.get("buy_link"),
            "meta_keywords": product.get("meta_keywords"),
            "tags": tags,
            "store_location": location_info.get("location_text"),
            "store_floor": location_info.get("floor"),
            "last_updated": product.get("last_updated"),
            "ugc_images": product.get("ugc_images"),
            "product_type": subcategory_raw,
        }
        metadata = {k: v for k, v in metadata.items() if v not in (None, "", [], {})}

        doc = ProductDoc(
            id=sku,
            title=title,
            content=content,
            category=category,
            subcategory=subcategory,
            brand=brand,
            model=model,
            price=price,
            rating=rating,
            tags=tags,
            metadata=metadata,
        )
        product_docs.append(doc)

    if verbose:
        if product_docs:
            print(f"📦 Loaded {len(product_docs)} products from {json_path}")
        else:
            print(f"⚠️  No product entries found in {json_path}")

    return product_docs


__all__ = ["load_product_docs_from_json"]
