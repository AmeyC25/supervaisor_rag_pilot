"""Tool registry and concrete tool implementations."""

from __future__ import annotations

import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional


class Tool:
    """Abstract base class for all tools."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    def get_schema(self) -> dict:
        """Return OpenAI function schema for this tool."""
        raise NotImplementedError

    def execute(self, **kwargs) -> dict:
        """Execute the tool with given parameters."""
        raise NotImplementedError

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

    def execute_tool(self, tool: Tool, params: dict, use_cache: bool = True) -> dict:
        """Execute a tool with caching and error handling."""
        cache_key = self._cache_key(tool.name, params)

        if use_cache and self._is_cached(cache_key):
            return {
                "success": True,
                "result": self.cache[cache_key],
                "cached": True,
                "tool_name": tool.name,
            }

        try:
            if not tool.validate_params(params):
                return {
                    "success": False,
                    "error": f"Invalid parameters for tool {tool.name}",
                    "tool_name": tool.name,
                }

            result = tool.execute(**params)

            if use_cache:
                self.cache[cache_key] = result
                self.cache_ttl[cache_key] = time.time()

            return {
                "success": True,
                "result": result,
                "cached": False,
                "tool_name": tool.name,
            }

        except Exception as exc:  # pragma: no cover - defensive logging
            return {
                "success": False,
                "error": str(exc),
                "tool_name": tool.name,
            }

    def execute_multiple_tools(self, tool_calls: List[dict], registry: ToolRegistry) -> List[dict]:
        """Execute multiple tools in parallel."""
        results = []
        futures = []
        for call in tool_calls:
            tool_name = call.get("name")
            params = call.get("parameters", {})
            tool = registry.get_tool(tool_name)

            if tool:
                future = self.executor.submit(self.execute_tool, tool, params)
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


class RealTimePriceTool(Tool):
    """Get real-time pricing information for products."""

    def __init__(self):
        super().__init__("get_real_time_price", "Get current pricing and availability for a product")

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "product_name": {
                            "type": "string",
                            "description": "Name of the product (e.g., 'Nike Pegasus 40', 'Adidas Boston 12')",
                        },
                        "size": {
                            "type": "string",
                            "description": "Product size (e.g., shoe size or volume)",
                            "default": None,
                        },
                        "location": {
                            "type": "string",
                            "description": "Location or store to check (optional)",
                            "default": None,
                        },
                    },
                    "required": ["product_name"],
                },
            },
        }

    def execute(self, product_name: str, size: Optional[str] = None, location: Optional[str] = None) -> dict:
        price = random.uniform(80, 180)
        stock_level = random.choice(["In Stock", "Low Stock", "Out of Stock", "Pre-order"])
        estimated_delivery = datetime.now() + timedelta(days=random.randint(2, 7))

        return {
            "product_name": product_name,
            "size": size,
            "location": location,
            "price": round(price, 2),
            "currency": "USD",
            "stock_status": stock_level,
            "estimated_delivery": estimated_delivery.strftime("%Y-%m-%d"),
            "retailer": random.choice(["Nike.com", "Adidas.com", "Amazon", "Foot Locker"]),
        }


class ProductComparisonTool(Tool):
    """Compare features and specifications between products."""

    def __init__(self):
        super().__init__("compare_products", "Compare features, specs, and value between products")

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "product1": {"type": "string", "description": "First product to compare"},
                        "product2": {"type": "string", "description": "Second product to compare"},
                        "comparison_aspects": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Specific aspects to compare (e.g., price, durability, comfort)",
                            "default": ["price", "features", "value"],
                        },
                    },
                    "required": ["product1", "product2"],
                },
            },
        }

    def execute(self, product1: str, product2: str, comparison_aspects: Optional[List[str]] = None) -> dict:
        if comparison_aspects is None:
            comparison_aspects = ["price", "features", "value", "durability"]

        comparison_data = {
            "products": [product1, product2],
            "comparison_date": datetime.now().strftime("%Y-%m-%d"),
            "aspects": {},
            "overall_winner": None,
            "recommendation": "",
        }

        for aspect in comparison_aspects:
            if aspect.lower() == "price":
                comparison_data["aspects"][aspect] = {
                    "winner": random.choice([product1, product2]),
                    "details": f"{product1}: $130, {product2}: $140",
                    "score_difference": "7% cheaper",
                }
            elif aspect.lower() == "durability":
                comparison_data["aspects"][aspect] = {
                    "winner": random.choice([product1, product2]),
                    "details": "Based on material quality and user reviews",
                    "score_difference": "15% more durable",
                }
            elif aspect.lower() == "comfort":
                comparison_data["aspects"][aspect] = {
                    "winner": random.choice([product1, product2]),
                    "details": "Cushioning and fit analysis",
                    "score_difference": "Better arch support",
                }
            else:
                comparison_data["aspects"][aspect] = {
                    "winner": random.choice([product1, product2]),
                    "details": f"Comparative analysis of {aspect}",
                    "score_difference": "Slight advantage",
                }

        winners = [data["winner"] for data in comparison_data["aspects"].values()]
        comparison_data["overall_winner"] = max(set(winners), key=winners.count)
        comparison_data["recommendation"] = (
            f"Based on {len(comparison_aspects)} factors, {comparison_data['overall_winner']} "
            "is the better choice for most users."
        )

        return comparison_data


class InventoryCheckTool(Tool):
    """Check product availability and inventory levels."""

    def __init__(self):
        super().__init__("check_inventory", "Check product availability across different locations and sizes")

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "product_name": {"type": "string", "description": "Product name to check inventory for"},
                        "location": {
                            "type": "string",
                            "description": "Location/region to check (e.g., 'US', 'California', 'New York')",
                            "default": "US",
                        },
                        "size_range": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Specific sizes to check availability for",
                            "default": [],
                        },
                    },
                    "required": ["product_name"],
                },
            },
        }

    def execute(self, product_name: str, location: str = "US", size_range: Optional[List[str]] = None) -> dict:
        if size_range is None:
            size_range = []

        inventory = {
            "product_name": product_name,
            "location": location,
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "sizes": {},
            "recommended_store": random.choice(["Flagship Store", "Online Exclusive", "Partner Retailer"]),
            "pickup_available": random.choice([True, False]),
        }

        default_sizes = ["7", "8", "9", "10", "11", "12"] if not size_range else size_range
        for size in default_sizes:
            inventory["sizes"][size] = {
                "stock_status": random.choice(["In Stock", "Low Stock", "Pre-order", "Out of Stock"]),
                "quantity": random.randint(0, 20),
                "next_restock": (datetime.now() + timedelta(days=random.randint(3, 14))).strftime("%Y-%m-%d"),
            }

        return inventory


class SizeRecommendationTool(Tool):
    """Provide size recommendations based on user profile."""

    def __init__(self):
        super().__init__("get_size_recommendation", "Recommend shoe sizes based on user measurements and preferences")

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "product_name": {"type": "string", "description": "Name of the shoe the user is interested in"},
                        "foot_length_cm": {"type": "number", "description": "User foot length in centimeters"},
                        "current_shoe_size": {
                            "type": "string",
                            "description": "Current shoe size in other brands",
                            "default": None,
                        },
                        "width_preference": {
                            "type": "string",
                            "enum": ["narrow", "regular", "wide", "extra_wide"],
                            "description": "Foot width preference",
                            "default": "regular",
                        },
                        "usage_type": {
                            "type": "string",
                            "enum": ["running", "walking", "casual", "training"],
                            "description": "Primary usage type",
                            "default": "running",
                        },
                    },
                    "required": ["product_name"],
                },
            },
        }

    def execute(
        self,
        product_name: str,
        foot_length_cm: Optional[float] = None,
        current_shoe_size: Optional[str] = None,
        width_preference: str = "regular",
        usage_type: str = "running",
    ) -> dict:
        recommendation_data = {
            "product_name": product_name,
            "recommended_size": "9.5",
            "confidence_level": "High",
            "size_range": ["9", "9.5", "10"],
            "width_recommendation": width_preference,
            "fit_notes": [],
            "sizing_tips": [],
            "alternative_sizes": {},
        }

        if foot_length_cm:
            us_size = round((foot_length_cm - 22) / 0.847 + 6, 1)
            recommendation_data["recommended_size"] = str(us_size)
            recommendation_data["confidence_level"] = "Very High"
        elif current_shoe_size:
            try:
                base_size = float(current_shoe_size)
                if "nike" in product_name.lower():
                    adjusted_size = base_size
                elif "adidas" in product_name.lower():
                    adjusted_size = base_size + 0.5
                else:
                    adjusted_size = base_size
                recommendation_data["recommended_size"] = str(adjusted_size)
            except ValueError:
                recommendation_data["recommended_size"] = "9.5"

        if usage_type == "running":
            recommendation_data["fit_notes"].append("Consider going 0.5 size up for running to allow toe room")
            recommendation_data["sizing_tips"].append("Try on shoes in the afternoon when feet are slightly swollen")

        if width_preference == "wide":
            recommendation_data["fit_notes"].append("Look for wide-width versions if available")
            recommendation_data["alternative_sizes"]["wide_option"] = f"{recommendation_data['recommended_size']} Wide"

        return recommendation_data


class ToolOverviewTool(Tool):
    """Summarize available tools and their capabilities."""

    def __init__(self):
        super().__init__("get_tool_overview", "List available tools with descriptions and use cases")

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        }

    def execute(self) -> dict:
        overview = []
        for tool in tool_registry.get_all_tools():
            schema = tool.get_schema()
            func_info = schema.get("function", {})
            overview.append({
                "name": func_info.get("name", tool.name),
                "description": func_info.get("description", tool.description),
                "parameters": func_info.get("parameters", {}),
            })
        return {"tools": overview}


# Global tool registry and executor
tool_registry = ToolRegistry()
tool_executor = ToolExecutor()

# Register tools on import
tool_registry.register(RealTimePriceTool())
tool_registry.register(ProductComparisonTool())
tool_registry.register(InventoryCheckTool())
tool_registry.register(SizeRecommendationTool())
tool_registry.register(ToolOverviewTool())

__all__ = [
    "Tool",
    "ToolRegistry",
    "ToolExecutor",
    "tool_registry",
    "tool_executor",
    "RealTimePriceTool",
    "ProductComparisonTool",
    "InventoryCheckTool",
    "SizeRecommendationTool",
    "ToolOverviewTool",
]
