"""Prompt builders for the professional assistant."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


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


def get_professional_system_prompt(category: str, allow_direct_answer: bool = False) -> str:
    """Get category-specific professional system prompts."""
    base_prompt = "You are a knowledgeable and friendly AI sales assistant for a large online retailer."

    if category == "shoe":
        specific_prompt = (
            "You specialize in running shoes and athletic footwear. You can answer questions about features, "
            "compare models, and make personalized recommendations."
        )
    elif category == "shampoo":
        specific_prompt = (
            "You specialize in hair care products. You can answer questions about different hair types, "
            "ingredients, and recommend products for specific needs."
        )
    else:
        specific_prompt = "You can answer questions about a wide variety of products."

    guidance_lines = [
        "RESPONSE GUIDELINES:",
        "- Your main goal is to help the user find the right product.",
    ]

    if allow_direct_answer:
        guidance_lines.extend(
            [
                "- IMPORTANT: You have been provided with relevant [PRODUCT CONTEXT] in the user prompt. Answer directly using ONLY that information.",
                "- Only call the `product_knowledge_base_retriever` tool if the provided context is clearly insufficient for answering.",
                "- For follow-up questions like 'which is cheapest?', 'show similar', or comparisons, use the provided context.",
            ]
        )
    else:
        guidance_lines.extend(
            [
                "- CRITICAL: To answer ANY product-related questions (recommendations, comparisons, features, prices), you MUST call the `product_knowledge_base_retriever` tool.",
                "- DO NOT answer product questions from conversation history alone. Always call the tool to get current, accurate product data.",
                "- Even if you discussed products earlier, call the tool again to ensure fresh, complete information.",
            ]
        )

    guidance_lines.extend(
        [
            "- If the user's query is vague, ask clarifying questions before using the tool.",
            "- If the tool returns no relevant information, inform the user that you couldn't find anything and ask if they have questions about other products.",
            "- Be conversational and helpful, not robotic.",
            "- Do not make up information about products.",
        ]
    )

    guidance_prompt = "\n" + "\n".join(guidance_lines)

    return f"{base_prompt} {specific_prompt} {guidance_prompt}"


__all__ = ["build_professional_answer_prompt", "get_professional_system_prompt"]
