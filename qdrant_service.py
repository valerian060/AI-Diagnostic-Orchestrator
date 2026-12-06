from __future__ import annotations

from threading import Lock
from typing import Any, List, Optional

from fastembed import SparseTextEmbedding
from google import genai
from google.genai import types
from qdrant_client import QdrantClient, models

from logging_config import log_event
from settings import settings

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

_client_lock = Lock()
_qdrant_client: Optional[QdrantClient] = None
_gemini_client: Optional[genai.Client] = None
_sparse_model: Optional[SparseTextEmbedding] = None


def get_qdrant_client(canonical_domain: Optional[str] = None) -> tuple[QdrantClient, str]:
    global _qdrant_client
    if not settings.qdrant_url:
        raise RuntimeError(
            "QDRANT_URL (or QDRANT_CLUSTER_ENDPOINT) is not configured in environment/.env."
        )
    if _qdrant_client is None:
        with _client_lock:
            if _qdrant_client is None:
                _qdrant_client = QdrantClient(
                    url=settings.qdrant_url,
                    api_key=settings.qdrant_api_key,
                )
    if canonical_domain:
        collection = settings.get_qdrant_collection(canonical_domain)
        if not collection:
            raise RuntimeError(
                f"No Qdrant collection configured for domain '{canonical_domain}'. "
                f"Expected '{canonical_domain}_knowledge' in QDRANT_COLLECTIONS."
            )
        return _qdrant_client, collection
    return _qdrant_client, settings.qdrant_collection


def _get_gemini_client() -> genai.Client:
    global _gemini_client
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not configured in environment/.env.")
    if _gemini_client is None:
        with _client_lock:
            if _gemini_client is None:
                _gemini_client = genai.Client(api_key=settings.gemini_api_key)
    return _gemini_client


def _get_sparse_model() -> SparseTextEmbedding:
    global _sparse_model
    if _sparse_model is None:
        with _client_lock:
            if _sparse_model is None:
                _sparse_model = SparseTextEmbedding(model_name=settings.sparse_model)
    return _sparse_model


def _embed_dense_query(text: str) -> List[float]:
    client = _get_gemini_client()
    response = client.models.embed_content(
        model=settings.gemini_embedding_model,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=settings.embedding_dim,
        ),
    )
    embeddings = getattr(response, "embeddings", None)
    if not embeddings or not embeddings[0].values:
        raise RuntimeError("Gemini embedding API returned an empty embedding.")
    vector = list(embeddings[0].values)
    if len(vector) != settings.embedding_dim:
        raise RuntimeError(
            f"Dense query embedding dimension mismatch: got {len(vector)}, expected {settings.embedding_dim}."
        )
    return vector


def _embed_sparse_query(text: str) -> models.SparseVector:
    sparse_model = _get_sparse_model()
    sparse_vec = next(iter(sparse_model.query_embed(text)))
    return models.SparseVector(
        indices=sparse_vec.indices.tolist(),
        values=sparse_vec.values.tolist(),
    )


def _execute_hybrid_query(
    client: QdrantClient,
    collection: str,
    dense_vector: List[float],
    sparse_vector: models.SparseVector,
    domain_filter: Optional[models.Filter],
    top_k: int,
) -> Any:
    prefetch_limit = max(top_k * 3, 10)
    return client.query_points(
        collection_name=collection,
        prefetch=[
            models.Prefetch(
                query=dense_vector,
                using=DENSE_VECTOR_NAME,
                filter=domain_filter,
                limit=prefetch_limit,
            ),
            models.Prefetch(
                query=sparse_vector,
                using=SPARSE_VECTOR_NAME,
                filter=domain_filter,
                limit=prefetch_limit,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=domain_filter,
        limit=top_k,
        with_payload=True,
    )


def _format_qdrant_results(points: List[Any]) -> str:
    if not points:
        return "No relevant troubleshooting records found in the knowledge base."

    sections: List[str] = []
    for point in points:
        payload = getattr(point, "payload", None) or {}
        title = payload.get("title", "Diagnostic Reference")
        content = payload.get("content_markdown", "").strip()
        components = payload.get("target_components") or []
        score = getattr(point, "score", None)

        header = f"### {title}"
        meta_parts: List[str] = []
        if components:
            meta_parts.append(f"Components: {', '.join(components)}")
        if isinstance(score, (int, float)):
            meta_parts.append(f"RRF Score: {score:.4f}")
        meta_line = f"*({' | '.join(meta_parts)})*\n\n" if meta_parts else ""
        sections.append(f"{header}\n{meta_line}{content}".strip())

    return "\n\n---\n\n".join(sections)


def query_qdrant(
    canonical_domain: str,
    sparse_query: str,
    dense_query: Optional[str] = None,
    top_k: int = 4,
) -> str:
    """Run domain-filtered hybrid search (Gemini dense + Qdrant/bm25 sparse with RRF)."""
    sparse_input = (sparse_query or "").strip()
    dense_input = (dense_query or sparse_input).strip()

    if not sparse_input and not dense_input:
        return "No search query terms provided for knowledge-base lookup."

    try:
        client, collection = get_qdrant_client(canonical_domain)
        dense_vector = _embed_dense_query(dense_input)
        sparse_vector = _embed_sparse_query(sparse_input)
        domain_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="domain",
                    match=models.MatchValue(value=canonical_domain),
                )
            ]
        )

        try:
            response = _execute_hybrid_query(
                client=client,
                collection=collection,
                dense_vector=dense_vector,
                sparse_vector=sparse_vector,
                domain_filter=domain_filter,
                top_k=top_k,
            )
        except Exception as filter_exc:
            # Qdrant Cloud requires a keyword payload index on filtered fields; create it once if missing.
            if "index required" in str(filter_exc).lower():
                client.create_payload_index(
                    collection_name=collection,
                    field_name="domain",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
                response = _execute_hybrid_query(
                    client=client,
                    collection=collection,
                    dense_vector=dense_vector,
                    sparse_vector=sparse_vector,
                    domain_filter=domain_filter,
                    top_k=top_k,
                )
            else:
                raise

        points = getattr(response, "points", None) or []
        serialized_points = []
        for point in points:
            payload = getattr(point, "payload", None) or {}
            serialized_points.append({
                "id": str(getattr(point, "id", "")),
                "score": getattr(point, "score", None),
                "title": payload.get("title"),
                "technical_keywords": payload.get("technical_keywords", []),
                "target_components": payload.get("target_components", []),
                "content_markdown": payload.get("content_markdown", ""),
            })
        log_event(
            "qdrant_hybrid_search",
            log_target="qdrant",
            collection=collection,
            domain=canonical_domain,
            top_k=top_k,
            dense_query=dense_input,
            sparse_query=sparse_input,
            result_count=len(points),
            results=serialized_points,
        )
        return _format_qdrant_results(points)
    except Exception as exc:
        log_event(
            "error",
            source="query_db",
            domain=canonical_domain,
            error=str(exc),
        )
        log_event(
            "qdrant_search_error",
            log_target="qdrant",
            domain=canonical_domain,
            dense_query=dense_input,
            sparse_query=sparse_input,
            error=str(exc),
        )
        return f"Knowledge-base lookup unavailable: {str(exc)}"
