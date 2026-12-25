import os

import redis.asyncio as redis
from fastapi import FastAPI
from httpx import HTTPError
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from redis.exceptions import RedisError

from .rag import hybrid_search
from .schemas import SearchRequest, SearchResponse

app = FastAPI(
    title="Authomatization AI Gateway",
    description="Intelligent Real Estate Automation",
    version="0.1.0",
)

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")


@app.get("/health")
async def health_check():
    """Check Redis connection, Qdrant and Gemini key."""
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

    # 2. Check Qdrant db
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


@app.post("/api/v1/search", response_model=SearchResponse)
async def search_knowledge(payload: SearchRequest) -> SearchResponse:
    """Hybrid search Cyprus real estate and FAQ."""
    return await hybrid_search(payload)
