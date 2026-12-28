import os

import redis.asyncio as redis
from fastapi import Depends, FastAPI
from httpx import HTTPError
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from redis.exceptions import RedisError

from .governance import check_rate_limit, verify_api_key
from .rag import hybrid_search
from .router_llm import (
    generate_bilingual_offer,
    generate_strategic_brief,
    get_latest_strategic_brief,
    get_telemetry_summary,
    process_chat_message,
)
from .schemas import (
    ChatRequest,
    ChatResponse,
    FunnelAnalyticsRequest,
    OfferGenerationRequest,
    OfferGenerationResponse,
    SearchRequest,
    SearchResponse,
    StrategicBriefResponse,
    TelemetrySummaryResponse,
)

app = FastAPI(
    title="Authomatization AI Gateway",
    description="Intelligent Cyprus Real Estate Automation & GDPR Governance API",
    version="0.3.0",
)

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")

API_VERSION_PATH = "/api/v1"


@app.get("/health")
async def health_check():
    """Check Redis connection, Qdrant availability, and Gemini API key."""
    redis_ok = False
    qdrant_ok = False

    # 1. Ping Redis inside Docker
    r = None
    try:
        r = redis.from_url(REDIS_URL)
        redis_ok = bool(await r.ping())
    except (RedisError, OSError, ValueError):
        redis_ok = False
    finally:
        if r is not None:
            await r.aclose()

    # 2. Check Qdrant DB
    qdrant = None
    try:
        qdrant = AsyncQdrantClient(url=QDRANT_URL)
        await qdrant.get_collections()
        qdrant_ok = True
    except (ResponseHandlingException, UnexpectedResponse, HTTPError, OSError):
        qdrant_ok = False
    finally:
        if qdrant is not None:
            await qdrant.close()

    gemini_configured = bool(os.getenv("GEMINI_API_KEY"))
    all_ready = redis_ok and qdrant_ok and gemini_configured

    return {
        "status": "ok" if all_ready else "error",
        "services": {
            "redis": "connected" if redis_ok else "unreachable",
            "qdrant": "connected" if qdrant_ok else "unreachable",
            "gemini_api_key": "loaded" if gemini_configured else "missing",
        },
    }


@app.post(
    API_VERSION_PATH + "/search",
    response_model=SearchResponse,
    dependencies=[Depends(verify_api_key)],
)
async def search_knowledge(payload: SearchRequest) -> SearchResponse:
    """Hybrid search across Cyprus real estate properties and legal FAQ."""
    return await hybrid_search(payload)


@app.post(
    API_VERSION_PATH + "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(verify_api_key)],
)
async def chat_with_agent(payload: ChatRequest) -> ChatResponse:
    """Main AI endpoint: rate limiting, RAG retrieval, Gemini JSON, GDPR logging."""
    await check_rate_limit(payload.user_id)
    return await process_chat_message(payload)


@app.get(
    API_VERSION_PATH + "/telemetry",
    response_model=TelemetrySummaryResponse,
    dependencies=[Depends(verify_api_key)],
)
async def read_telemetry() -> TelemetrySummaryResponse:
    """Return aggregated router costs, latency, and GDPR-redacted audit logs."""
    return await get_telemetry_summary()


@app.post(
    API_VERSION_PATH + "/generate-offer",
    response_model=OfferGenerationResponse,
    dependencies=[Depends(verify_api_key)],
)
async def create_marketing_offer(
    payload: OfferGenerationRequest,
) -> OfferGenerationResponse:
    """Generate EN + Greek property offer copy and visual banner URL."""
    return await generate_bilingual_offer(payload)


@app.post(
    API_VERSION_PATH + "/analytics/brief",
    response_model=StrategicBriefResponse,
    dependencies=[Depends(verify_api_key)],
)
async def create_strategic_brief(
    payload: FunnelAnalyticsRequest,
) -> StrategicBriefResponse:
    """Aggregate Google Sheets funnel KPIs and generate a CMO executive brief."""
    return await generate_strategic_brief(payload)


@app.get(
    API_VERSION_PATH + "/analytics/latest-brief",
    response_model=StrategicBriefResponse,
    dependencies=[Depends(verify_api_key)],
)
async def read_latest_strategic_brief() -> StrategicBriefResponse:
    """Return the latest cached deep-funnel strategic brief from Redis."""
    return await get_latest_strategic_brief()
