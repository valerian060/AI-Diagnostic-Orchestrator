#!/usr/bin/env python3
"""Seed a Qdrant hybrid collection with English RO diagnostic records.

Dense vectors: Google Gemini embeddings (gemini-embedding-001, 768-d).
Sparse vectors: FastEmbed's Qdrant/BM25 model.

The script is idempotent: each point ID is a UUID derived from domain + title.
It refuses to silently recreate an existing collection with a mismatched schema.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any, NoReturn

from settings import settings

DATASET_PATH = settings.ro_dataset_path
QDRANT_URL = settings.qdrant_url
QDRANT_API_KEY = settings.qdrant_api_key
COLLECTION_NAME = settings.qdrant_collection
GEMINI_API_KEY = settings.gemini_api_key
EMBEDDING_MODEL = settings.gemini_embedding_model
EMBEDDING_DIM = settings.embedding_dim
SPARSE_MODEL = settings.sparse_model
BATCH_SIZE = settings.batch_size
DOMAIN = "home_ro"
DENSE_NAME = "dense"
SPARSE_NAME = "sparse"
REQUIRED_FIELDS = {"domain", "title", "technical_keywords", "target_components", "content_markdown"}


def fail(message: str) -> NoReturn:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def load_dataset(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        fail(f"Dataset not found: {path.resolve()} (set RO_DATASET_PATH in .env)")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}")
    if not isinstance(data, list) or not data:
        fail("Dataset must be a non-empty JSON array.")

    seen_titles: set[str] = set()
    for i, record in enumerate(data):
        if not isinstance(record, dict):
            fail(f"Record {i} is not a JSON object.")
        if set(record) != REQUIRED_FIELDS:
            missing = sorted(REQUIRED_FIELDS - set(record))
            extra = sorted(set(record) - REQUIRED_FIELDS)
            fail(f"Record {i} has wrong fields. Missing={missing}; extra={extra}")
        if record["domain"] != DOMAIN:
            fail(f"Record {i} has domain={record['domain']!r}; expected {DOMAIN!r}.")
        if not isinstance(record["title"], str) or not record["title"].strip():
            fail(f"Record {i} has an empty/non-string title.")
        if record["title"] in seen_titles:
            fail(f"Duplicate title: {record['title']!r}")
        seen_titles.add(record["title"])
        if not isinstance(record["content_markdown"], str) or not record["content_markdown"].strip():
            fail(f"Record {i} has empty content_markdown.")
        for field in ("technical_keywords", "target_components"):
            if not isinstance(record[field], list) or not all(isinstance(x, str) for x in record[field]):
                fail(f"Record {i}: {field} must be an array of strings.")
    return data


def dense_text(record: dict[str, Any]) -> str:
    return f"{record['title']}\n\n{record['content_markdown']}".strip()


def sparse_text(record: dict[str, Any]) -> str:
    keywords = " ".join(record["technical_keywords"])
    components = " ".join(record["target_components"])
    return f"{record['title']}\n{keywords}\n{components}\n{record['content_markdown']}".strip()


def make_point_id(record: dict[str, Any]) -> str:
    stable_key = f"{record['domain']}::{record['title'].strip().casefold()}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "home-ro-knowledge:" + stable_key))


def embed_dense(client: Any, texts: list[str]) -> list[list[float]]:
    """Embed a batch as retrieval documents using Gemini."""
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=EMBEDDING_DIM,
        ),
    )
    embeddings = getattr(response, "embeddings", None)
    if not embeddings or len(embeddings) != len(texts):
        fail("Gemini returned an unexpected number of embeddings.")
    vectors = [list(item.values) for item in embeddings]
    for i, vector in enumerate(vectors):
        if len(vector) != EMBEDDING_DIM:
            fail(f"Gemini embedding {i} has dimension {len(vector)}, expected {EMBEDDING_DIM}.")
    return vectors


def get_existing_vector_config(client: Any, collection: str) -> Any:
    info = client.get_collection(collection)
    return info.config.params


def ensure_collection(client: Any, recreate: bool) -> None:
    exists = client.collection_exists(COLLECTION_NAME)
    if exists and recreate:
        print(f"Deleting collection {COLLECTION_NAME!r} because --recreate was passed...")
        client.delete_collection(COLLECTION_NAME)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                DENSE_NAME: models.VectorParams(
                    size=EMBEDDING_DIM,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_NAME: models.SparseVectorParams(),
            },
        )
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="domain",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        print(f"Created collection {COLLECTION_NAME!r} (dense={EMBEDDING_DIM}, sparse=BM25).")
        return

    params = get_existing_vector_config(client, COLLECTION_NAME)
    vectors = params.vectors
    sparse_vectors = params.sparse_vectors or {}
    if not isinstance(vectors, dict) or DENSE_NAME not in vectors:
        fail(
            f"Existing collection {COLLECTION_NAME!r} does not have named vector {DENSE_NAME!r}. "
            "Use a different QDRANT_COLLECTION or rerun with --recreate to delete/rebuild it."
        )
    actual_dim = vectors[DENSE_NAME].size
    if actual_dim != EMBEDDING_DIM:
        fail(
            f"Collection dense dimension is {actual_dim}, but EMBEDDING_DIM={EMBEDDING_DIM}. "
            "Use a new collection name or explicitly pass --recreate."
        )
    if SPARSE_NAME not in sparse_vectors:
        fail(
            f"Existing collection has no sparse vector {SPARSE_NAME!r}. "
            "Use a new collection name or explicitly pass --recreate."
        )
    print(f"Using existing compatible collection {COLLECTION_NAME!r}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recreate", action="store_true", help="Delete and recreate the collection (destructive).")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset and print a summary without calling APIs.")
    args = parser.parse_args()

    dataset = load_dataset(DATASET_PATH)
    print(f"Validated {len(dataset)} records from {DATASET_PATH.resolve()}.")
    if args.dry_run:
        print("Dry run complete; no embeddings generated and no Qdrant writes performed.")
        return

    if not QDRANT_URL:
        fail("QDRANT_URL (or QDRANT_CLUSTER_ENDPOINT) is missing. Set it in .env.")
    if not GEMINI_API_KEY:
        fail("GEMINI_API_KEY is missing. Set it in .env.")
    if EMBEDDING_DIM not in (768, 1536, 3072):
        fail("For gemini-embedding-001, use EMBEDDING_DIM=768, 1536, or 3072.")
    if BATCH_SIZE < 1:
        fail("BATCH_SIZE must be at least 1.")

    global genai, types, QdrantClient, models, SparseTextEmbedding
    try:
        from google import genai as _genai
        from google.genai import types as _types
        from qdrant_client import QdrantClient as _QdrantClient, models as _models
        from fastembed import SparseTextEmbedding as _SparseTextEmbedding
    except ImportError as exc:
        fail(f"Missing dependency: {exc}. Run `pip install -r requirements.txt`.")
    genai, types = _genai, _types
    QdrantClient, models = _QdrantClient, _models
    SparseTextEmbedding = _SparseTextEmbedding

    gemini = genai.Client(api_key=GEMINI_API_KEY)
    qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)

    ensure_collection(qdrant, args.recreate)
    uploaded = 0
    for start in range(0, len(dataset), BATCH_SIZE):
        batch = dataset[start : start + BATCH_SIZE]
        dense_vectors = embed_dense(gemini, [dense_text(r) for r in batch])
        sparse_vectors = list(sparse_model.embed([sparse_text(r) for r in batch]))
        if len(sparse_vectors) != len(batch):
            fail("Sparse encoder returned an unexpected number of vectors.")

        points: list[Any] = []
        for record, dense, sparse in zip(batch, dense_vectors, sparse_vectors):
            payload = {
                "domain": record["domain"],
                "title": record["title"],
                "technical_keywords": record["technical_keywords"],
                "target_components": record["target_components"],
                "content_markdown": record["content_markdown"],
            }
            points.append(
                models.PointStruct(
                    id=make_point_id(record),
                    vector={
                        DENSE_NAME: dense,
                        SPARSE_NAME: models.SparseVector(
                            indices=sparse.indices.tolist(),
                            values=sparse.values.tolist(),
                        ),
                    },
                    payload=payload,
                )
            )

        qdrant.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
        uploaded += len(points)
        print(f"Upserted {uploaded}/{len(dataset)} records...")

    info = qdrant.get_collection(COLLECTION_NAME)
    print("\nSeeding complete.")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Points reported by Qdrant: {info.points_count}")
    print(f"Dense model: {EMBEDDING_MODEL} ({EMBEDDING_DIM} dimensions)")
    print(f"Sparse model: {SPARSE_MODEL}")
    print("Note: the query side must use the same dense model/dimension and the same sparse model.")


if __name__ == "__main__":
    main()
