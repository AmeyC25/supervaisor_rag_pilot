import asyncio
import json
import re
import time
from typing import Any, Dict, List, Tuple

import ollama

from .models import FilterCondition, FilterOp, FilterState
from .schema_retriever import SchemaRetriever


class FilterExtractor:
    """Extracts filters using schema-aware prompt and TOON (pipe) output."""

    def __init__(self, model: str, schema_retriever: "SchemaRetriever"):
        self.model = model
        self.client = ollama.AsyncClient()
        self.schema_retriever = schema_retriever

    def _parse_toon(self, text: str) -> List[Dict[str, Any]]:
        """Parse simple TOON lines: field|op|value"""
        filters: List[Dict[str, Any]] = []
        for line in text.splitlines():
            line = line.strip().strip("-").strip()
            if not line or line in {"[]", "none", "no filters"}:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) != 3:
                continue
            field, op, value = parts
            if not field or not op:
                continue
            if op == "in":
                value = [v.strip() for v in value.split(",") if v.strip()]
            else:
                if re.match(r"^-?\\d+(\\.\\d+)?$", value):
                    value = float(value) if "." in value else int(value)
            filters.append({"field": field, "op": op, "value": value})
        return filters

    def build_prompt(
        self,
        query: str,
        schema: Dict[str, List],
    ) -> str:
        """Build concise prompt using TOON (pipe) format (stateless)."""

        categories = ", ".join(schema.get("category", []))
        brands = ", ".join(schema.get("brand", []))
        features = ", ".join(schema.get("features", []))
        return f"""
You are a filter extraction engine for a beauty catalog.

FIELDS (allowed): category, brand, features, price, rating.
 - category options: {categories}
 - brand options: {brands}
 - feature options: {features}
 
 RULES
 1) Only output filters for the allowed fields.
 2) Multiple features -> op \"in\" with comma-separated values.
 3) Price/rating with numbers -> use lt/lte/gt/gte appropriately.
 4) Otherwise, return at least one reasonable filter instead of [].
 
 OUTPUT FORMAT (TOON)
 - One filter per line: field|op|value
 - Ops: eq, gt, gte, lt, lte, in
 - Multiple values for op \"in\": comma separated (e.g., features|in|Vegan,Cruelty-Free)
 - If no filters, output [] exactly.
 """
#         return f"""You are a filter extraction engine for a beauty catalog.

# FIELDS (allowed): category, brand, features, price, rating.
# - category options: {categories}
# - brand options: {brands}
# - feature options: {features}

# RULES
# 1) Only output filters for the allowed fields and only if they are present.
# 2) If schema lists are non-empty, map user values to them (fuzzy ok). If a list is empty, use the user value directly.
# 3) Use features from feature list as given if present. DO NOT invent new features.
# 4) Multiple features -> op "in" with comma-separated values.
# 5) Price/rating with numbers -> use lt/lte/gt/gte appropriately.

# OUTPUT FORMAT (TOON)
# - One filter per line: field|op|value
# - Ops: eq, gt, gte, lt, lte, in
# - Multiple values for op "in": comma separated (e.g., features|in|Vegan,Cruelty-Free)
# - If no filters, output [] exactly.

# EXAMPLES
# Input: "Show me vegan fragrances under $60"
# Output:
# category|eq|fragrance
# features|eq|Vegan
# price|lt|60

# Input: "Only cruelty-free haircare"
# Output:
# category|eq|haircare
# features|eq|Cruelty-Free

# Input: "Vegan and cruelty-free haircare under $40"
# Output:
# category|eq|haircare
# features|in|Vegan,Cruelty-Free
# price|lt|40

# Input: "Layerable scent by DedCool"
# Output:
# brand|eq|DedCool
# features|eq|Layerable Scent

# Now respond for: "{query}" """

    async def extract_filters(
        self,
        query: str,
        # previous_filters: FilterState | None = None,
        # conversation_history: List[str] | None = None,
        timeout: float = 3.0,
    ) -> Tuple[List[FilterCondition], float]:
        """Extract filters using schema-aware prompt (stateless)."""
        start = time.perf_counter()

        try:
            schema = await self.schema_retriever.get_schema()
            print(f"[DEBUG] Query: {query}")

            prompt = self.build_prompt(query, schema)

            response = await asyncio.wait_for(
                self.client.chat(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": query}],
                    think=False,
                    options={
                        "temperature": 0.0,
                        "num_predict": 200,
                    },
                ),
                timeout=timeout,
            )

            latency = (time.perf_counter() - start) * 1000

            content = response.message.content.strip()
            print(f"[DEBUG] LLM response: {content}")

            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()

            filters_data: List[Dict[str, Any]] = []
            raw = content.strip()
            if raw:
                if raw.startswith("["):
                    try:
                        filters_data = json.loads(raw)
                    except json.JSONDecodeError:
                        fixed = raw
                        fixes = [
                            (r"(\\d+\\.)\\s+(\\d+)", r"\\1\\2"),
                            (r"(\\d+)\\._+(\\d+)", r"\\1.\\2"),
                            (r"(\\d+\\.)[_\\s]+(\\d+)", r"\\1\\2"),
                            (r"(\\d+\\.)-\\s*(\\d+)", r"\\1\\2"),
                        ]
                        for pattern, repl in fixes:
                            fixed = re.sub(pattern, repl, fixed)
                        try:
                            filters_data = json.loads(fixed)
                        except json.JSONDecodeError:
                            filters_data = self._parse_toon(raw)
                else:
                    filters_data = self._parse_toon(raw)

            conditions: List[FilterCondition] = []
            for item in filters_data:
                if isinstance(item, dict) and "field" in item:
                    try:
                        if "op" in item:
                            item["op"] = FilterOp(item["op"])
                        conditions.append(FilterCondition(**item))
                    except Exception as e:
                        print(f"[WARN] Invalid filter item: {item} - {e}")

            print(f"[INFO] Extracted {len(conditions)} filters in {latency:.1f}ms")
            print(f"[DEBUG] Conditions: {conditions}")
            return conditions, latency

        except asyncio.TimeoutError:
            print("[WARN] Filter extraction timeout")
            return [], (time.perf_counter() - start) * 1000
        except Exception as e:
            print(f"[ERROR] Filter extraction error: {type(e).__name__}: {e}")
            return [], (time.perf_counter() - start) * 1000
