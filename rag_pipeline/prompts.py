"""Prompt builders for the professional assistant."""

from __future__ import annotations

from typing import List, Optional

from .index import Doc


def build_professional_answer_prompt(
    summary: Optional[str],
    last_k: str,
    docs: List[Doc],
    user_q: str,
    category: str,
) -> str:
    """Compose the main prompt fed to the response model."""
    parts = []

    if summary:
        parts.append(f"[CONVERSATION SUMMARY]\n{summary}\n")
    if last_k:
        parts.append(f"[RECENT CONVERSATION]\n{last_k}\n")

    if docs:
        parts.append("[PRODUCT INFO]")
        for idx, doc in enumerate(docs, 1):
            parts.append(f"{idx}. {doc.text[:400]}...")
        parts.append("")

    parts.append(f"[CUSTOMER QUESTION]\n{user_q}")
    return "\n".join(parts)


def get_professional_system_prompt(category: str, has_docs: bool) -> str:
    """Get category-specific professional system prompts."""
    base_prompt = "You are a knowledgeable product expert and customer service representative."

    if category == "shoe":
        specific_prompt = (
            "You specialize in running shoes and athletic footwear. You understand sizing, fit, "
            "performance characteristics, and can make personalized recommendations based on customer needs."
        )
    elif category == "shampoo":
        specific_prompt = (
            "You specialize in hair care products and understand different hair types, scalp conditions, "
            "and ingredient benefits. You can recommend products based on specific hair needs."
        )
    else:
        specific_prompt = "You are helpful with various product questions and can provide general guidance."

    if has_docs:
        guidance_prompt = """

RESPONSE GUIDELINES:
- Use the provided product information to give helpful, accurate answers
- If you have relevant information, provide it confidently and professionally
- When specific details aren't available, provide general guidance and suggest next steps
- Include practical advice and recommendations when appropriate
- Be conversational and helpful, not robotic
- Don't repeatedly mention "based on provided documents" - just give natural answers
- If asked about pricing, availability, or specific details not in the information, suggest checking with retailers or customer service
        """
    else:
        guidance_prompt = """

RESPONSE GUIDELINES:
- Provide helpful general guidance based on your knowledge
- Be conversational and supportive
- Suggest practical next steps when appropriate
- Keep responses brief but friendly
        """

    return f"{base_prompt} {specific_prompt} {guidance_prompt}"


__all__ = ["build_professional_answer_prompt", "get_professional_system_prompt"]
