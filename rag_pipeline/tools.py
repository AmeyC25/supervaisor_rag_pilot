"""Tool registry and concrete tool implementations."""

from __future__ import annotations

import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from telemetry.event_logger import event_logger

from .recommendation_system import ProductRecommendationSystem
from .local_embeddings import embed_text


class Tool:
    """Abstract base class for all tools."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.dependencies: Dict[str, Any] = {}

    def get_schema(self) -> dict:
        """Return OpenAI function schema for this tool."""
        raise NotImplementedError

    def execute(self, **kwargs) -> dict:
        """Execute the tool with given parameters."""
        raise NotImplementedError

    def add_dependencies(self, dependencies: Dict[str, Any]):
        """Add dependencies to the tool."""
        self.dependencies.update(dependencies)

    def validate_params(self, params: dict) -> bool:
        """Validate parameters before execution."""
        return True


class ToolRegistry:
    """Central registry for all available tools."""

    def __init__(self):
        self.tools: Dict[str, Tool] = {}
        self.lock = threading.Lock()

    def register(self, tool: Tool):
        """Register a new tool."""
        with self.lock:
            self.tools[tool.name] = tool
            print(f"🔧 Registered tool: {tool.name}")

    def add_tool_dependencies(self, dependencies: Dict[str, Any]):
        """Add dependencies to all registered tools."""
        with self.lock:
            for tool in self.tools.values():
                tool.add_dependencies(dependencies)

    def get_tool(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        return self.tools.get(name)

    def get_all_tools(self) -> List[Tool]:
        """Get all registered tools."""
        return list(self.tools.values())

    def get_openai_functions(self) -> List[dict]:
        """Get OpenAI function schemas for all tools."""
        functions = []
        for tool in self.tools.values():
            schema = tool.get_schema()
            if "function" in schema:
                functions.append(schema["function"])
            else:
                functions.append(schema)
        return functions

    def get_tools_for_category(self, category: str) -> List[Tool]:
        """Get tools relevant for a specific category."""
        # For now, return all tools. Can be made category-specific later
        return self.get_all_tools()


class ToolExecutor:
    """Handles tool execution with error handling and caching."""

    def __init__(self):
        self.cache: Dict[str, Any] = {}
        self.cache_ttl: Dict[str, float] = {}
        self.executor = ThreadPoolExecutor(max_workers=4)

    def _cache_key(self, tool_name: str, params: dict) -> str:
        """Generate cache key for tool execution."""
        payload = json.dumps(params, sort_keys=True)
        return f"{tool_name}:{payload}"

    def _is_cached(self, cache_key: str, ttl_seconds: int = 300) -> bool:
        """Check if result is cached and not expired."""
        if cache_key not in self.cache:
            return False
        if time.time() - self.cache_ttl.get(cache_key, 0) > ttl_seconds:
            del self.cache[cache_key]
            del self.cache_ttl[cache_key]
            return False
        return True

    def execute_tool(
        self,
        tool: Tool,
        params: Optional[dict] = None,
        use_cache: bool = True,
        extra_context: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> dict:
        """Execute a tool with caching and error handling."""
        call_params: Dict[str, Any] = dict(params or {})
        if extra_context:
            call_params.update(extra_context)

        cache_key = self._cache_key(tool.name, call_params)

        if use_cache and self._is_cached(cache_key):
            event_logger.log_tool_event(
                session_id,
                tool.name,
                "cached_success",
                {"params": call_params, "result": self.cache[cache_key]},
            )
            return {
                "success": True,
                "result": self.cache[cache_key],
                "cached": True,
                "tool_name": tool.name,
            }

        try:
            if not tool.validate_params(call_params):
                event_logger.log_tool_event(
                    session_id,
                    tool.name,
                    "validation_failed",
                    {"params": call_params},
                )
                return {
                    "success": False,
                    "error": f"Invalid parameters for tool {tool.name}",
                    "tool_name": tool.name,
                }

            event_logger.log_tool_event(
                session_id,
                tool.name,
                "start",
                {"params": call_params},
            )
            result = tool.execute(**call_params)

            if use_cache:
                self.cache[cache_key] = result
                self.cache_ttl[cache_key] = time.time()

            event_logger.log_tool_event(
                session_id,
                tool.name,
                "success",
                {"params": call_params, "result": result},
            )

            return {
                "success": True,
                "result": result,
                "cached": False,
                "tool_name": tool.name,
            }

        except Exception as exc:  # pragma: no cover - defensive logging
            event_logger.log_tool_event(
                session_id,
                tool.name,
                "error",
                {"params": call_params, "error": str(exc)},
            )
            return {
                "success": False,
                "error": str(exc),
                "tool_name": tool.name,
            }

    def execute_multiple_tools(
        self,
        tool_calls: List[dict],
        registry: ToolRegistry,
        session_id: Optional[str] = None,
    ) -> List[dict]:
        """Execute multiple tools in parallel."""
        results = []
        futures = []
        for call in tool_calls:
            tool_name = call.get("name")
            params = call.get("parameters", {})
            tool = registry.get_tool(tool_name)

            if tool:
                future = self.executor.submit(self.execute_tool, tool, params, True, None, session_id)
                futures.append(future)
            else:
                results.append({
                    "success": False,
                    "error": f"Tool {tool_name} not found",
                    "tool_name": tool_name,
                })

        for future in futures:
            try:
                result = future.result(timeout=30)
                results.append(result)
            except Exception as exc:  # pragma: no cover - defensive logging
                results.append({
                    "success": False,
                    "error": f"Tool execution timeout: {exc}",
                    "tool_name": "unknown",
                })

        return results


class ProductKnowledgeBaseRetriever(Tool):
    """Query the product knowledge base to get information about products."""

    def __init__(self):
        super().__init__(
            "product_knowledge_base_retriever",
            "Query the product knowledge base for information about products, features, and comparisons.",
        )

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "description": "User search query. Accepts a string or an array of strings when multiple products are requested.",
                            "oneOf": [
                                {"type": "string"},
                                {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "minItems": 1,
                                },
                            ],
                        },
                        "category_hint": {
                            "type": "string",
                            "description": "A hint for the product category to narrow down the search.",
                            "default": None,
                        },
                    },
                    "required": ["query"],
                },
            },
        }

    def execute(self, query: Any, category_hint: Optional[str] = None) -> dict:
        rec_system: Optional[ProductRecommendationSystem] = self.dependencies.get("rec_system")
        if not rec_system:
            return {"success": False, "message": "Recommendation system not available."}

        # Normalize to a list of queries to support multi-product requests
        raw_queries: List[str] = []
        if isinstance(query, str):
            raw_queries = [query]
        elif isinstance(query, (list, tuple)):
            raw_queries = [str(q) for q in query if q is not None]
        else:
            raw_queries = [str(query)]

        queries: List[str] = [q.strip() for q in raw_queries if q and str(q).strip()]
        if not queries:
            return {"success": False, "message": "Empty query provided."}

        top_k = self.dependencies.get("TOPK_RETRIEVE", 5)
        aggregated: List[Dict[str, Any]] = []
        per_query_results: List[Dict[str, Any]] = []

        for q in queries:
            result = rec_system.get_recommendations(
                q,
                top_k,
                True,
                category_hint,
            )
            recs = result.get("recommendations", [])
            per_query_results.append({
                "query": q,
                "recommendations": recs,
                "raw_result": result,
            })
            aggregated.extend(recs if isinstance(recs, list) else [])

        # Deduplicate combined recommendations by SKU/title
        deduped: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for item in aggregated:
            if not isinstance(item, dict):
                continue
            sku = str(item.get("sku") or item.get("id") or item.get("product_id") or "").strip().lower()
            key = sku or f"{str(item.get('brand') or '').strip().lower()}::{str(item.get('title') or item.get('name') or '').strip().lower()}"
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(item)

        success_flag = any(entry.get("recommendations") for entry in per_query_results)
        return {
            "success": success_flag,
            "query": queries[0],
            "queries": queries,
            "category_hint": category_hint,
            "recommendations": deduped,
            "per_query_results": per_query_results,
        }


class FaqKnowledgeBaseRetriever(Tool):
    """Semantic FAQ retriever backed by the dedicated FAQ collection."""

    def __init__(self):
        super().__init__(
            "faq_knowledge_base_retriever",
            "Search the FAQ/technical knowledge base for policy or troubleshooting answers.",
        )
        self._fallback_entries = None
        self._fallback_file = os.getenv(
            "FAQ_FALLBACK_FILE",
            os.path.join(os.path.dirname(__file__), "..", "Hybrid_RAG", "faq_source.txt"),
        )

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "description": "User question or list of questions to match against the FAQ collection.",
                            "oneOf": [
                                {"type": "string"},
                                {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "minItems": 1,
                                },
                            ],
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "How many FAQ passages to return (defaults to server setting).",
                        },
                    },
                    "required": ["query"],
                },
            },
        }

    def execute(self, query: Any, top_k: Optional[int] = None) -> dict:
        faq_search = self.dependencies.get("faq_search")
        if not faq_search or not getattr(faq_search, "is_ready", False):
            return {"success": False, "message": "FAQ search not available."}

        raw_queries: List[str] = []
        if isinstance(query, str):
            raw_queries = [query]
        elif isinstance(query, (list, tuple)):
            raw_queries = [str(q) for q in query if q is not None]
        else:
            raw_queries = [str(query)]

        queries: List[str] = [q.strip() for q in raw_queries if q and str(q).strip()]
        if not queries:
            return {"success": False, "message": "Empty FAQ query provided."}

        k = max(1, int(top_k)) if top_k else None
        aggregated: List[Dict[str, Any]] = []
        per_query_results: List[Dict[str, Any]] = []

        for q in queries:
            results = faq_search.search(q, top_k=k)
            per_query_results.append({"query": q, "results": results})
            aggregated.extend(results)

        deduped: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        for item in aggregated:
            if not isinstance(item, dict):
                continue
            item_id = str(item.get("id") or "").strip()
            if item_id and item_id in seen_ids:
                continue
            seen_ids.add(item_id)
            deduped.append(item)

        # Fallback: lightweight local search over seed text if vector store returns nothing
        if not deduped:
            fallback_contexts = self._fallback_search(queries, top_k=k or 3)
            if fallback_contexts:
                deduped = fallback_contexts

        success_flag = bool(deduped)
        return {
            "success": success_flag,
            "query": queries[0],
            "queries": queries,
            "contexts": deduped[: k or len(deduped)],
            "per_query_results": per_query_results,
        }

    # ------------------------------------------------------------------ #
    # Fallback helpers
    # ------------------------------------------------------------------ #
    def _load_fallback_entries(self) -> List[Dict[str, str]]:
        if self._fallback_entries is not None:
            return self._fallback_entries

        path = self._fallback_file
        entries: List[Dict[str, str]] = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read()
        except Exception:
            self._fallback_entries = []
            return self._fallback_entries

        blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]
        for idx, block in enumerate(blocks, 1):
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            question = ""
            answer_lines: List[str] = []
            for line in lines:
                lower = line.lower()
                if lower.startswith("q:"):
                    question = line[2:].strip()
                elif lower.startswith("a:"):
                    answer_lines.append(line[2:].strip())
                else:
                    answer_lines.append(line)
            if not question and lines:
                # Use the first sentence as the "question" anchor
                question = lines[0]
                answer_lines = lines[1:] or answer_lines
            answer_text = " ".join(answer_lines).strip() or block
            entries.append(
                {
                    "id": f"fallback-{idx}",
                    "question": question,
                    "answer": answer_text,
                    "text": f"{question}\n{answer_text}".strip(),
                    "source": "fallback_txt",
                }
            )

        self._fallback_entries = entries
        return entries

    def _fallback_search(self, queries: List[str], top_k: int = 3) -> List[Dict[str, Any]]:
        entries = self._load_fallback_entries()
        if not entries:
            return []

        results: List[Dict[str, Any]] = []
        for q in queries:
            q_norm = q.strip()
            if not q_norm:
                continue
            # Try semantic similarity if embedding is available
            q_emb = embed_text(q_norm)
            if q_emb is None:
                # simple keyword match
                keyword_hits = [
                    e for e in entries if q_norm.lower() in e.get("text", "").lower()
                ]
                results.extend(keyword_hits[:top_k])
                continue

            scores: List[tuple[float, Dict[str, Any]]] = []
            for entry in entries:
                entry_text = entry.get("text") or ""
                emb = embed_text(entry_text)
                if emb is None:
                    continue
                # cosine similarity
                dot = sum(a * b for a, b in zip(q_emb, emb))
                q_norm_val = sum(a * a for a in q_emb) ** 0.5 or 1e-9
                e_norm_val = sum(a * a for a in emb) ** 0.5 or 1e-9
                sim = dot / (q_norm_val * e_norm_val)
                scores.append((sim, entry))
            scores.sort(key=lambda x: x[0], reverse=True)
            results.extend(
                {
                    "id": entry["id"],
                    "question": entry.get("question"),
                    "answer": entry.get("answer"),
                    "text": entry.get("text"),
                    "source": entry.get("source"),
                    "score": score,
                }
                for score, entry in scores[:top_k]
            )

        # Deduplicate by id
        deduped: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for item in results:
            iid = item.get("id")
            if iid in seen:
                continue
            seen.add(iid)
            deduped.append(item)
        return deduped[:top_k]


class ProductDetailRefetch(Tool):
    """Fetch fresh product details by SKU when the user references a known item."""

    def __init__(self):
        super().__init__(
            "product_detail_refetch",
            "Fetch a single product by SKU to refresh details for a referenced item.",
        )

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sku": {
                            "type": "string",
                            "description": "Exact SKU of the product to refresh.",
                        },
                    },
                    "required": ["sku"],
                },
            },
        }

    def execute(self, sku: str) -> dict:
        rec_system: Optional[ProductRecommendationSystem] = self.dependencies.get("rec_system")
        if not rec_system:
            return {"success": False, "message": "Recommendation system not available."}

        if not sku:
            return {"success": False, "message": "SKU is required"}

        result = rec_system.get_product_info(sku)
        if not result.get("success"):
            return result

        product = result.get("product") or {}
        return {
            "success": True,
            "sku": sku,
            "product": product,
            "recommendations": [product],
            "per_query_results": [{"sku": sku, "product": product}],
        }


class CanvasPayloadTool(Tool):
    """Dummy tool so the LLM can emit structured canvas specs via function calling."""

    def __init__(self):
        super().__init__(
            "canvas_payload",
            "Emit a structured UI payload for the shopper display. Must include component and props.",
        )

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "component": {
                            "type": "string",
                            "description": "One of: Display, Product, Options, Comparison.",
                        },
                        "props": {
                            "type": "object",
                            "description": "React props for the canvas component. Should include products or highlighted SKUs.",
                        },
                    },
                    "required": ["component", "props"],
                },
            },
        }

    def execute(self, **kwargs) -> dict:
        """No-op executor. Simply echo the payload for logging."""
        return {"accepted": True, "payload": kwargs}


# Global tool registry and executor
tool_registry = ToolRegistry()
tool_executor = ToolExecutor()

# Register tools on import
tool_registry.register(ProductKnowledgeBaseRetriever())
tool_registry.register(FaqKnowledgeBaseRetriever())
tool_registry.register(ProductDetailRefetch())
# NOTE: canvas_payload tool is intentionally NOT registered. The canvas
# spec is generated by a separate canvas agent call for better separation of concerns.

__all__ = [
    "Tool",
    "ToolRegistry",
    "ToolExecutor",
    "tool_registry",
    "tool_executor",
    "ProductKnowledgeBaseRetriever",
    "FaqKnowledgeBaseRetriever",
    "ProductDetailRefetch",
]
