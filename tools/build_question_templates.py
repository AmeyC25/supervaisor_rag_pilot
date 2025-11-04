"""Generate dynamic question templates from product.json."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRODUCT_JSON_PATH = PROJECT_ROOT / "product.json"
OUTPUT_PATH = PROJECT_ROOT / "rag_pipeline" / "generated_questions.json"

DEFAULT_QUESTIONS: Dict[str, List[Dict[str, Any]]] = {
    "skincare": [
        {
            "id": "skincare_q1",
            "topic": "product_focus",
            "text": "Which skincare item do you want today?",
            "options": [
                "Cleanser",
                "Serum",
                "Moisturizer",
                "Sheet Mask",
                "Eye Patches",
            ],
        },
        {
            "id": "skincare_q2",
            "topic": "skin_goal",
            "text": "What’s your primary skin goal?",
            "options": [
                "Hydration / Dewy glow",
                "Barrier support / Soothing",
                "Pore care & Firming",
                "De-puff dark circles",
            ],
        },
        {
            "id": "skincare_q3",
            "topic": "skin_type",
            "text": "What is your skin type?",
            "options": ["Dry", "Oily", "Combination", "Sensitive", "Normal"],
        },
    ],
    "haircare": [
        {
            "id": "haircare_q1",
            "topic": "product_focus",
            "text": "Which hair product are you after?",
            "options": [
                "Shampoo",
                "Conditioner",
                "Hair oil / Heat protectant",
                "Styling cream",
                "Hair mask",
            ],
        },
        {
            "id": "haircare_q2",
            "topic": "hair_goal",
            "text": "What’s your top hair concern?",
            "options": [
                "Frizz / Humidity",
                "Dryness",
                "Heat damage",
                "Flyaways / Taming",
            ],
        },
        {
            "id": "haircare_q3",
            "topic": "hair_type",
            "text": "What’s your hair type or texture?",
            "options": ["Straight", "Wavy", "Curly", "Coily", "Not sure"],
        },
    ],
    "makeup": [
        {
            "id": "makeup_q1",
            "topic": "product_focus",
            "text": "What type of makeup are you shopping for?",
            "options": [
                "Blush",
                "Setting powder",
                "Setting spray",
                "Lips (balm/oil/gloss/stain/set)",
                "Eyeshadow palette",
            ],
        },
        {
            "id": "makeup_q2",
            "topic": "finish_preference",
            "text": "Choose your finish or wear preference",
            "options": [
                "Natural / Skin-like",
                "Matte / Shine control",
                "Dewy / Glossy",
                "Blurring / Airbrushed",
                "Long-wear / Transfer-resistant",
            ],
        },
        {
            "id": "makeup_q3",
            "topic": "skin_type",
            "text": "Do you have a skin type preference we should consider for makeup?",
            "options": ["Dry", "Oily", "Combination", "Sensitive", "Normal", "Not sure"],
        },
    ],
    "fragrance": [
        {
            "id": "fragrance_q1",
            "topic": "product_focus",
            "text": "What scent format are you shopping for?",
            "options": [
                "Full-size EDP",
                "Travel spray",
                "Perfume mist",
                "Sampler set",
            ],
        },
        {
            "id": "fragrance_q2",
            "topic": "scent_profile",
            "text": "What scent profile do you prefer?",
            "options": [
                "Sweet gourmand / Vanilla",
                "Fruity",
                "Warm & cozy",
                "Fresh",
            ],
        },
        {
            "id": "fragrance_q3",
            "topic": "format",
            "text": "Do you prefer full-size, travel, or sampler formats?",
            "options": ["Full-size EDP", "Travel spray", "Perfume mist", "Sampler"],
        },
    ],
}

CATEGORY_ALIAS = {
    "skin care": "skincare",
    "skin": "skincare",
    "hair": "haircare",
    "beauty": "makeup",
}

OPTION_NORMALIZATION = {
    "moisturiser": "Moisturizer",
    "moisturizer": "Moisturizer",
    "serum": "Serum",
    "lip balm": "Lip Balm",
    "lipbalm": "Lip Balm",
    "lip mask": "Lip Mask",
    "lip gloss": "Lip Gloss",
    "lip oil": "Lip Oil",
    "lip stain": "Lip Stain",
    "shampoo": "Shampoo",
    "conditioner": "Conditioner",
    "hair oil": "Hair oil / Heat protectant",
    "heat protectant": "Hair oil / Heat protectant",
    "hair mask": "Hair mask",
    "styling cream": "Styling cream",
    "setting spray": "Setting spray",
    "setting powder": "Setting powder",
    "blush": "Blush",
    "serum": "Serum",
}


def normalize_category(name: str) -> str:
    lowered = name.strip().lower()
    for alias, canonical in CATEGORY_ALIAS.items():
        if alias in lowered:
            return canonical
    if lowered in {"skin", "skincare"}:
        return "skincare"
    return lowered


def normalize_option(value: str) -> str:
    lowered = value.strip().lower()
    if lowered in OPTION_NORMALIZATION:
        return OPTION_NORMALIZATION[lowered]
    spaced = re.sub(r"\s+", " ", lowered).strip()
    return spaced.title()


def load_data(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_options(products: List[Dict[str, Any]]) -> Dict[str, Set[str]]:
    topic_map: Dict[str, Set[str]] = defaultdict(set)

    for product in products:
        product_type = str(product.get("product_type") or "").strip()
        if product_type:
            topic_map["product_focus"].add(normalize_option(product_type))

        tags = product.get("tags") or []
        for tag in tags:
            if not isinstance(tag, str):
                continue
            tag_norm = tag.lower()
            if "hydration" in tag_norm:
                topic_map["skin_goal"].add("Hydration / Dewy glow")
            if "soothing" in tag_norm or "calming" in tag_norm or "sensitive" in tag_norm:
                topic_map["skin_goal"].add("Barrier support / Soothing")
            if "firm" in tag_norm or "anti-aging" in tag_norm or "lifting" in tag_norm:
                topic_map["skin_goal"].add("Pore care & Firming")
            if "dark circle" in tag_norm or "eye" in tag_norm:
                topic_map["skin_goal"].add("De-puff dark circles")
            if "frizz" in tag_norm:
                topic_map["hair_goal"].add("Frizz / Humidity")
            if "dry" in tag_norm:
                topic_map["hair_goal"].add("Dryness")
            if "heat" in tag_norm:
                topic_map["hair_goal"].add("Heat damage")
            if "flyaway" in tag_norm:
                topic_map["hair_goal"].add("Flyaways / Taming")
            if "scent" in tag_norm:
                topic_map["hair_goal"].add("Scented finishing")

    return topic_map


def merge_questions(default: List[Dict[str, Any]], discovered: Dict[str, Set[str]], category: str) -> List[Dict[str, Any]]:
    merged = []
    seen_topics = set()
    for template in default:
        topic = template.get("topic")
        seen_topics.add(topic)
        discovered_options = sorted(discovered.get(topic, []))
        if discovered_options:
            merged.append({
                "id": template.get("id"),
                "topic": topic,
                "text": template.get("text"),
                "options": sorted(set(template.get("options", [])) | set(discovered_options)),
            })
        else:
            merged.append(template)

    for topic, options in discovered.items():
        if topic in seen_topics:
            continue
        merged.append({
            "id": f"{category}_{topic}",
            "topic": topic,
            "text": topic.replace("_", " ").title(),
            "options": sorted(options),
        })

    return merged


def main() -> None:
    data = load_data(PRODUCT_JSON_PATH)
    products = data.get("products", [])
    products_by_category: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for product in products:
        category = normalize_category(product.get("category") or "")
        if not category:
            continue
        products_by_category[category].append(product)

    questions_output: Dict[str, List[Dict[str, Any]]] = {}
    for category, products in products_by_category.items():
        defaults = DEFAULT_QUESTIONS.get(category, [])
        discovered = extract_options(products)
        merged = merge_questions(defaults, discovered, category)
        questions_output[category] = merged

    OUTPUT_PATH.write_text(json.dumps(questions_output, indent=2), encoding="utf-8")
    print(f"Generated question templates -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
