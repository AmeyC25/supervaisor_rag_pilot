import argparse
import asyncio
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).parent
PRODUCT_JSON = ROOT_DIR / "../product.json"
PRODUCT_CSV = ROOT_DIR / "products.csv"


def _truncate(value: Any, limit: int) -> str:
    if not value:
        return ""
    text = str(value).strip()
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


def _clean_text(value: Any) -> str:
    return str(value).strip() if value else ""


def _join(values: List[str]) -> str:
    if not values:
        return ""
    cleaned = [str(v).strip() for v in values if v]
    return " | ".join(dict.fromkeys(cleaned))


def _about_text(about: Dict[str, str]) -> str:
    if not about:
        return ""
    return ". ".join(f"{k}: {v}" for k, v in about.items() if v).strip()


def _review_snippet(reviews: List[Dict[str, str]], limit: int = 400) -> str:
    if not reviews:
        return ""
    text = " ".join(
        review.get("description") or review.get("title") or ""
        for review in reviews
        if review.get("description") or review.get("title")
    )
    return text[:limit].strip()


def _build_dense_text(product: Dict[str, Any], tags: str, features: str) -> str:
    parts = [
        product.get("title"),
        _truncate(product.get("description"), 800),
        _about_text(product.get("about_product")),
        f"Key features: {features}" if features else "",
        f"Tags: {tags}" if tags else "",
        f"Ingredients: {_truncate(product.get('ingredients'), 600)}"
        if product.get("ingredients")
        else "",
        _review_snippet(product.get("reviews", [])),
    ]
    metadata = (
        f"Category: {product.get('category')}, "
        f"Brand: {product.get('brand')}, "
        f"Product type: {product.get('product_type')}, "
        f"Gender: {product.get('gender')}"
    )
    parts.append(metadata)
    return ". ".join(p for p in parts if p)


def _build_sparse_text(product: Dict[str, Any], tags: str, features: str) -> str:
    tokens = [
        product.get("title") or "",
        product.get("category") or "",
        product.get("brand") or "",
        product.get("product_type") or "",
        product.get("gender") or "",
        tags,
        features,
    ]
    return " | ".join(t for t in tokens if t)


def _get_spec_value(product: Dict[str, Any], label: str) -> Any:
    """Return the first specification item value that matches the label (case-insensitive)."""
    for section in product.get("specification") or []:
        for item in section.get("items", []):
            if (item.get("label") or "").strip().lower() == label.lower():
                return item.get("value")
    return None


def _split_features(value: str) -> List[str]:
    raw_parts = re.split(r"[,/|;]+", value)
    cleaned = [part.strip() for part in raw_parts if part and part.strip()]
    return list(dict.fromkeys(cleaned))


def _extract_features(product: Dict[str, Any]) -> List[str]:
    """Use explicit features if present, otherwise derive from specification 'Features' value."""
    explicit = product.get("features")
    if explicit:
        if isinstance(explicit, list):
            return list(dict.fromkeys(explicit))
        if isinstance(explicit, str):
            return _split_features(explicit)

    spec_value = _get_spec_value(product, "features")
    if not spec_value:
        return []

    return _split_features(str(spec_value))


def convert_products_json_to_csv(json_path: Path, csv_path: Path) -> List[Dict[str, Any]]:
    if not json_path.exists():
        raise FileNotFoundError(f"Missing product JSON at {json_path}")

    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)

    products = raw.get("products", [])
    rows: List[Dict[str, Any]] = []

    for product in products:
        sku = product.get("sku")
        if not sku:
            continue

        raw_tags = product.get("tags", [])
        raw_features = _extract_features(product)
        raw_reviews = product.get("reviews") or []
        raw_specification = product.get("specification") or []
        tags = _join(raw_tags)
        features_text = _join(raw_features)
        description = _truncate(product.get("description"), 800)
        dense_text = _build_dense_text(product, tags, features_text)
        sparse_text = _build_sparse_text(product, tags, features_text)

        rows.append(
            {
                "sku": str(sku),
                "title": _clean_text(product.get("title")),
                "brand": _clean_text(product.get("brand")),
                "category": _clean_text(product.get("category")),
                "price": product.get("price"),
                "original_price": product.get("original_price"),
                "discount_price": product.get("discount_price"),
                "gender": _clean_text(product.get("gender")),
                "product_type": _clean_text(product.get("product_type")),
                "rating": product.get("rating"),
                "rating_count": product.get("rating_count"),
                "tags": raw_tags,
                "features": raw_features,
                "features_text": features_text,
                "reviews": raw_reviews,
                "specification": raw_specification,
                "description": description,
                "dense_text": dense_text,
                "sparse_text": sparse_text,
                "buy_link": _clean_text(product.get("buy_link")),
                "image": _clean_text(product.get("image")),
            }
        )

    header = [
        "sku",
        "title",
        "brand",
        "category",
        "price",
        "original_price",
        "discount_price",
        "gender",
        "product_type",
        "rating",
        "rating_count",
        "tags",
        "features",
        "features_text",
        "reviews",
        "specification",
        "description",
        "dense_text",
        "sparse_text",
        "buy_link",
        "image",
    ]

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        # Serialize list fields as JSON to keep them as arrays downstream
        serializable_rows = []
        for row in rows:
            serializable_rows.append(
                {
                    **row,
                    "tags": json.dumps(row["tags"], ensure_ascii=False),
                    "features": json.dumps(row["features"], ensure_ascii=False),
                    "reviews": json.dumps(row["reviews"], ensure_ascii=False),
                    "specification": json.dumps(row["specification"], ensure_ascii=False),
                }
            )
        writer.writerows(serializable_rows)

    return rows


def _get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Delete and recreate collection")
    return parser.parse_args()


async def setup_database(force: bool = False):
    print("Setting up vector database...")

    from .vector_store import VectorStore
    from fastembed import SparseTextEmbedding
    from sentence_transformers import SentenceTransformer

    vector_store = VectorStore()

    if force:
        print("Deleting existing collection...")
        try:
            await vector_store.client.delete_collection("products")
        except Exception:
            pass

    await vector_store.initialize()

    dense_encoder = SentenceTransformer("all-MiniLM-L6-v2")
    sparse_encoder = SparseTextEmbedding("prithivida/Splade_PP_en_v1")

    product_rows = convert_products_json_to_csv(PRODUCT_JSON, PRODUCT_CSV)
    print(f"Prepared {len(product_rows)} products from JSON -> CSV at {PRODUCT_CSV.name}")

    for row in product_rows:
        dense = dense_encoder.encode(row["dense_text"]).tolist()
        sparse_result = list(sparse_encoder.embed([row["sparse_text"]]))[0]
        indices = (
            sparse_result.indices.tolist()
            if hasattr(sparse_result.indices, "tolist")
            else list(sparse_result.indices)
        )
        values = (
            sparse_result.values.tolist()
            if hasattr(sparse_result.values, "tolist")
            else list(sparse_result.values)
        )
        sparse = dict(zip(indices, values))

        payload = {
            "sku": row["sku"],
            "content": row["dense_text"],
            "title": row["title"],
            "brand": row["brand"],
            "category": row["category"],
            "gender": row["gender"],
            "product_type": row["product_type"],
            "price": float(row["price"]) if row["price"] is not None else None,
            "rating": float(row["rating"]) if row["rating"] is not None else None,
            "rating_count": int(row["rating_count"]) if row["rating_count"] is not None else None,
            "tags": row["tags"] if row["tags"] else [],
            "features": row["features"] if row["features"] else [],
            "reviews": row.get("reviews") or [],
            "specification": row.get("specification") or [],
            "buy_link": row["buy_link"],
            "image": row["image"],
        }

        await vector_store.upsert_product(
            id=row["sku"],
            vector=dense,
            sparse=sparse,
            payload=payload,
        )

    print("Database loaded")


if __name__ == "__main__":
    arguments = _get_args()
    asyncio.run(setup_database(force=arguments.force))
