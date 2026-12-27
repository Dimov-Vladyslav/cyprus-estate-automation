import os

from google import genai
from google.genai import types
from qdrant_client import AsyncQdrantClient, models

from .schemas import KnowledgeItem, SearchRequest, SearchResponse

COLLECTION_NAME = "cyprus_knowledge"
EMBEDDING_MODEL = "gemini-embedding-001"
VECTOR_SIZE = 768
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")


def _build_qdrant_filter(req: SearchRequest) -> models.Filter | None:
    """Strict filter Qdrant."""
    conditions: list[models.Condition] = []

    if req.doc_type:
        conditions.append(
            models.FieldCondition(
                key="doc_type",
                match=models.MatchValue(value=req.doc_type),
            )
        )
    if req.city:
        conditions.append(
            models.FieldCondition(
                key="city",
                match=models.MatchValue(value=req.city.strip().title()),
            )
        )
    if req.max_price_eur is not None:
        conditions.append(
            models.FieldCondition(
                key="price_eur",
                range=models.Range(lte=req.max_price_eur),
            )
        )
    if req.min_bedrooms is not None:
        conditions.append(
            models.FieldCondition(
                key="bedrooms",
                range=models.Range(gte=req.min_bedrooms),
            )
        )

    return models.Filter(must=conditions) if conditions else None


async def hybrid_search(req: SearchRequest) -> SearchResponse:
    """Vectorizes user's query via Gemini and starts hybrid search in Qdrant."""
    gemini_client = genai.Client()
    embed_resp = await gemini_client.aio.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=req.query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=VECTOR_SIZE,
        ),
    )

    if not embed_resp.embeddings or not embed_resp.embeddings[0].values:
        raise RuntimeError("Failed to generate query embedding from Gemini API.")

    query_vector = embed_resp.embeddings[0].values
    qdrant_filter = _build_qdrant_filter(req)

    qdrant = AsyncQdrantClient(url=QDRANT_URL)
    try:
        search_result = await qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=qdrant_filter,
            limit=req.limit,
            with_payload=True,
        )
    finally:
        await qdrant.close()

    items: list[KnowledgeItem] = []
    for point in search_result.points:
        payload = point.payload or {}
        items.append(
            KnowledgeItem(
                code=str(payload.get("code", "")),
                doc_type=payload.get("doc_type", "property"),
                title=str(payload.get("title", "")),
                city=payload.get("city"),
                district=payload.get("district"),
                price_eur=payload.get("price_eur"),
                bedrooms=payload.get("bedrooms"),
                pr_eligible=payload.get("pr_eligible"),
                description=str(payload.get("description", "")),
                similarity_score=round(point.score, 4),
            )
        )

    return SearchResponse(total_found=len(items), results=items)


async def get_property_by_code(code: str) -> KnowledgeItem | None:
    """Fetches an exact property card from Qdrant by its SKU code (e.g. 'LIM-102')."""
    qdrant = AsyncQdrantClient(url=QDRANT_URL)
    try:
        records, _ = await qdrant.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="code",
                        match=models.MatchValue(value=code.strip().upper()),
                    )
                ]
            ),
            limit=1,
            with_payload=True,
        )
    finally:
        await qdrant.close()

    if not records:
        return None

    payload = records[0].payload or {}
    return KnowledgeItem(
        code=str(payload.get("code", "")),
        doc_type=payload.get("doc_type", "property"),
        title=str(payload.get("title", "")),
        city=payload.get("city"),
        district=payload.get("district"),
        price_eur=payload.get("price_eur"),
        bedrooms=payload.get("bedrooms"),
        pr_eligible=payload.get("pr_eligible"),
        description=str(payload.get("description", "")),
        similarity_score=1.0,
    )
