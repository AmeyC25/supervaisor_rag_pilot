from typing import Dict, List
from qdrant_client import AsyncQdrantClient
import json
from pathlib import Path

class SchemaRetriever:
    """Dynamically fetch schema from database"""
    
    def __init__(self, client: AsyncQdrantClient, collection: str = "products"):
        self.client = client
        self.collection = collection
    
    async def get_schema(self) -> Dict[str, List]:
        """Extract unique values from DB (sampled for speed), fallback to product file if empty"""
        schema = {"category": set(), "brand": set(), "features": set()}
        offset = None
        
        # Sample 200 points max
        for _ in range(2):  # 2 batches of 100
            points, offset = await self.client.scroll(
                collection_name=self.collection,
                limit=100,
                offset=offset,
                with_payload=True
            )
            
            for point in points:
                payload = point.payload or {}
                if "category" in payload:
                    schema["category"].add(str(payload["category"]))
                if "brand" in payload:
                    schema["brand"].add(str(payload["brand"]))
                if "features" in payload and isinstance(payload["features"], list):
                    for feature in payload["features"]:
                        schema["features"].add(str(feature))
            
            if not offset:
                break
        
        # Fallback: load from ../product.json if DB empty
        if not any(schema.values()):
            product_path = Path("../product.json")
            if product_path.exists():
                try:
                    with product_path.open(encoding="utf-8") as f:
                        data = json.load(f).get("products", [])
                    for product in data:
                        if "category" in product:
                            schema["category"].add(str(product["category"]))
                        if "brand" in product:
                            schema["brand"].add(str(product["brand"]))
                        if "features" in product and isinstance(product["features"], list):
                            for feature in product["features"]:
                                schema["features"].add(str(feature))
                except Exception:
                    pass
        
        return {k: sorted(list(v)) for k, v in schema.items()}
