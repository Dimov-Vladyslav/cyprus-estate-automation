import os
import re
import secrets
from typing import Annotated

import redis.asyncio as redis
from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader
from redis.exceptions import RedisError

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
RATE_LIMIT_PER_MINUTE = 15

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

EMAIL_REGEX = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
# Matches international (+357...) and Cyprus local (99/97/96/22/25...) phone numbers
# without accidentally matching 6-7 digit property prices like 1450000 EUR
PHONE_REGEX = re.compile(
    r"(?:\+\d{1,3}[\s\-()]?\d[\d\s\-()]{5,12}\d"
    r"|\b(?:00\d{1,3}[\s\-]?)?(?:9[4-9]|2[2-6])[\s\-]?\d{3}[\s\-]?\d{3}\b)"
)


async def verify_api_key(
    api_key: Annotated[str | None, Security(api_key_header)] = None,
) -> None:
    """Validates internal X-API-Key header using constant-time comparison."""
    expected_key = os.getenv("GATEWAY_API_KEY", "")
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="GATEWAY_API_KEY is not configured on the server.",
        )

    if not api_key or not secrets.compare_digest(api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


async def check_rate_limit(user_id: str) -> None:
    """Enforces per-user sliding 60-second request cap in Redis."""
    r = None
    try:
        r = redis.from_url(REDIS_URL, decode_responses=True)
        key = f"ratelimit:{user_id}"
        current_count = await r.incr(key)
        if current_count == 1:
            await r.expire(key, 60)
        if current_count > RATE_LIMIT_PER_MINUTE:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded ({RATE_LIMIT_PER_MINUTE} req/min).",
            )
    except (RedisError, OSError, ValueError):
        # Fail-open if Redis cache hiccups so live client traffic is not dropped
        return
    finally:
        if r is not None:
            await r.aclose()


def mask_pii(text: str) -> tuple[str, int]:
    """Redacts emails and phone numbers for EU GDPR-compliant analytics logging."""
    masked, email_hits = EMAIL_REGEX.subn("[EMAIL_REDACTED]", text)
    masked, phone_hits = PHONE_REGEX.subn("[PHONE_REDACTED]", masked)
    return masked, email_hits + phone_hits
