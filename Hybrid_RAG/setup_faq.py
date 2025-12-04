"""Utility to build the FAQ Qdrant collection from a text file."""

from __future__ import annotations

import argparse
import asyncio
import re
import uuid
from pathlib import Path
from typing import Dict, List

from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

from .vector_store import VectorStore

ROOT_DIR = Path(__file__).parent
DEFAULT_SOURCE = ROOT_DIR / "faq_source.txt"


def _chunk_text(text: str, chunk_size: int = 140, overlap: int = 30) -> List[str]:
    """Simple word-based chunker with overlap to keep answers grounded."""
    words = text.split()
    if not words:
        return []
    chunks: List[str] = []
    start = 0
    while start < len(words):
        window = words[start : start + chunk_size]
        chunks.append(" ".join(window))
        start += max(1, chunk_size - overlap)
    return chunks


def _extract_pdf_paragraphs(path: Path) -> List[str]:
    reader = PdfReader(str(path))
    raw_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    normalized = raw_text.replace("\r", "\n")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if len(p.strip().split()) > 5]
    if not paragraphs:
        sentences = re.split(r"(?<=[.!?])\s+", normalized)
        paragraphs = [" ".join(sentences[i : i + 3]).strip() for i in range(0, len(sentences), 3)]
    return [p for p in paragraphs if p]


def _load_faq_entries(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"FAQ source not found at {path}")

    if path.suffix.lower() == ".pdf":
        blocks = _extract_pdf_paragraphs(path)
    else:
        raw = path.read_text(encoding="utf-8")
        blocks = [block.strip() for block in raw.split("\n\n") if block.strip()]

    entries: List[Dict[str, str]] = []
    for idx, block in enumerate(blocks, 1):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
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
            first_line = lines[0]
            question = first_line if len(first_line.split()) > 3 else f"FAQ note {idx}"
            answer_lines = lines[1:] or answer_lines or [block]

        answer = " ".join(answer_lines).strip() or block
        entries.append({"id": f"faq-{idx}", "question": question, "answer": answer})
    return entries


async def setup_faq_collection(
    source_path: Path,
    collection_name: str = "faq",
    force: bool = False,
) -> None:
    print(f"Loading FAQ collection '{collection_name}' from {source_path} ...")

    vector_store = VectorStore(collection_name=collection_name)

    if force:
        try:
            await vector_store.client.delete_collection(collection_name)
            print(f"Deleted existing collection '{collection_name}'")
        except Exception as exc:
            print(f"No existing collection to delete ({exc})")

    await vector_store.initialize()

    dense_encoder = SentenceTransformer("all-MiniLM-L6-v2")
    sparse_encoder = SparseTextEmbedding("prithivida/Splade_PP_en_v1")

    entries = _load_faq_entries(source_path)
    total_chunks = 0

    for entry in entries:
        chunks = _chunk_text(entry["answer"]) or [entry["answer"]]
        for idx, chunk in enumerate(chunks, 1):
            text_block = f"Q: {entry['question']}\nA: {chunk}"
            dense_vector = dense_encoder.encode(text_block).tolist()
            sparse_result = list(sparse_encoder.embed([text_block]))[0]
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
            sparse_vector = dict(zip(indices, values))

            payload = {
                "question": entry["question"],
                "answer": entry["answer"],
                "chunk": chunk,
                "content": text_block,
                "source": "faq_seed",
            }

            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{entry['id']}-{idx}"))

            await vector_store.upsert_product(
                id=point_id,
                vector=dense_vector,
                sparse=sparse_vector,
                payload={**payload, "doc_id": entry["id"]},
            )
            total_chunks += 1

    print(f"Loaded {total_chunks} FAQ chunks into collection '{collection_name}'.")


def _get_args():
    parser = argparse.ArgumentParser(description="Create or refresh the FAQ Qdrant collection.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Path to FAQ text file.")
    parser.add_argument("--collection", default="faq", help="Target Qdrant collection name.")
    parser.add_argument("--force", action="store_true", help="Drop and recreate the FAQ collection.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _get_args()
    asyncio.run(setup_faq_collection(Path(args.source), args.collection, args.force))
