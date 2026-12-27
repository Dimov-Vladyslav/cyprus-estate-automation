import json
import os
import time
import urllib.parse
from datetime import UTC, datetime

import redis.asyncio as redis
from fastapi import HTTPException, status
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import ValidationError
from redis.exceptions import RedisError

from .governance import mask_pii
from .rag import get_property_by_code, hybrid_search
from .schemas import (
    BilingualOfferCopy,
    ChatRequest,
    ChatResponse,
    KnowledgeItem,
    LLMStructuredOutput,
    OfferGenerationRequest,
    OfferGenerationResponse,
    RecentLogEntry,
    SearchRequest,
    TelemetryInfo,
    TelemetrySummaryResponse,
)

FAST_MODEL = "gemini-helium"
PRO_MODEL = "gemini-4-neon"
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")

# Commercial token pricing per 1,000,000 tokens (USD) for unit-economics telemetry
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    FAST_MODEL: (1.50, 7.50),
    PRO_MODEL: (3.00, 15.00),
}

CITY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Limassol": ("limassol", "лимассол", "лимасол", "λεμεσ"),
    "Nicosia": ("nicosia", "lefkosia", "никоси", "λευκωσ"),
    "Paphos": ("paphos", "pafos", "пафос", "πάφ", "παφ"),
    "Larnaca": ("larnaca", "larnaka", "ларнак", "λάρνακ", "λαρνακ"),
}

LEGAL_KEYWORDS: tuple[str, ...] = (
    "vat",
    "tax",
    "residency",
    "pr ",
    "visa",
    "lawyer",
    "deposit",
    "внж",
    "пмж",
    "налог",
    "ндс",
    "φπα",
    "άδεια",
)

PRO_COMPLEXITY_KEYWORDS: tuple[str, ...] = (
    "compare",
    "portfolio",
    "roi",
    "penthouse",
    "yield",
    "сравни",
    "инвестиц",
    "доходност",
    "σύγκριση",
    "επένδυση",
)

SYSTEM_INSTRUCTION = """You are an expert Cyprus real estate & legal advisor.

STRICT BUSINESS GUARDRAILS:
1. GROUNDING ONLY: Recommend ONLY properties and legal facts present in KNOWLEDGE_CONTEXT. Never invent listings, prices, districts, or tax rates.
2. PRICING INTEGRITY: Never promise discounts, price reductions, or guaranteed investment ROI/yields. If a client negotiates price, state the official price and suggest speaking with a senior broker (set next_action='human_handoff').
3. LANGUAGE MATCHING: Reply naturally in the EXACT language of the client's latest message. Keep replies warm, structured, and concise (under 130 words, and under 60 words if channel='voice').
4. HUMAN-IN-THE-LOOP ESCALATION: Set next_action='human_handoff' whenever:
   - extracted_budget_eur >= 500000 (VIP client), OR
   - sentiment < 0.35 (frustrated/angry client), OR
   - the client explicitly asks for a human agent or custom discount.
5. ACTION TRIGGERS: If not human_handoff, set next_action='book_viewing' when the client wants to schedule a viewing/call, or 'send_offer' when they ask for full details/brochure on a specific listing.
"""


def _detect_city_filter(full_text: str) -> str | None:
    """Detects Cyprus city filter unless the query also asks general legal/tax FAQs."""
    lowered = full_text.lower()
    if any(k in lowered for k in LEGAL_KEYWORDS):
        return None
    for city, variants in CITY_KEYWORDS.items():
        if any(v in lowered for v in variants):
            return city
    return None


def _select_primary_model(req: ChatRequest) -> str:
    """Selects Gemini Fast for low-latency chat/voice or Pro for complex analysis."""
    if req.model_tier == "fast" or req.channel == "voice":
        return FAST_MODEL
    if req.model_tier == "pro":
        return PRO_MODEL
    lowered = req.message.lower()
    if any(k in lowered for k in PRO_COMPLEXITY_KEYWORDS):
        return PRO_MODEL
    return FAST_MODEL


def _estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Calculates estimated production API cost in USD from token counts."""
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (1.50, 7.50))
    cost = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000
    return round(cost, 6)


def _format_context(items: list[KnowledgeItem]) -> str:
    """Formats retrieved Qdrant cards into a clean grounding block for Gemini."""
    if not items:
        return "No matching properties or FAQ entries found in database."
    lines: list[str] = []
    for item in items:
        if item.doc_type == "faq":
            lines.append(f"[{item.code} | FAQ] {item.title}: {item.description}")
        else:
            lines.append(
                f"[{item.code} | {item.city}, {item.district}] {item.title} — "
                f"EUR {item.price_eur}, {item.bedrooms} bed, "
                f"PR-eligible: {item.pr_eligible}. {item.description}"
            )
    return "\n".join(lines)


async def _record_telemetry(
    req: ChatRequest,
    ai_out: LLMStructuredOutput,
    telemetry: TelemetryInfo,
    masked_message: str,
) -> None:
    """Persists aggregated counters and GDPR-redacted audit entry into Redis."""
    r = None
    try:
        r = redis.from_url(REDIS_URL, decode_responses=True)
        total_tokens = telemetry.prompt_tokens + telemetry.completion_tokens
        log_entry = RecentLogEntry(
            timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            channel=req.channel,
            utm_source=req.utm_source,
            masked_message=masked_message,
            model_used=telemetry.model_used,
            intent=ai_out.intent,
            lead_score=ai_out.lead_score,
            next_action=ai_out.next_action,
            latency_ms=telemetry.latency_ms,
            estimated_cost_usd=telemetry.estimated_cost_usd,
        )
        pipe = r.pipeline()
        pipe.hincrby("telemetry:totals", "total_requests", 1)
        pipe.hincrby("telemetry:totals", "total_tokens", total_tokens)
        pipe.hincrby("telemetry:totals", "total_latency_ms", telemetry.latency_ms)
        pipe.hincrbyfloat(
            "telemetry:totals", "total_cost_usd", telemetry.estimated_cost_usd
        )
        pipe.hincrby("telemetry:totals", "pii_masked_total", telemetry.pii_masked_count)
        if telemetry.fallback_used:
            pipe.hincrby("telemetry:totals", "fallback_count", 1)
        pipe.hincrby("telemetry:models", telemetry.model_used, 1)
        pipe.lpush("telemetry:recent_logs", log_entry.model_dump_json())
        pipe.ltrim("telemetry:recent_logs", 0, 19)
        await pipe.execute()
    except (RedisError, OSError, ValueError):
        return
    finally:
        if r is not None:
            await r.aclose()


async def process_chat_message(req: ChatRequest) -> ChatResponse:
    """Executes end-to-end RAG retrieval, tiered Gemini generation, and governance."""
    started_at = time.perf_counter()
    masked_msg, pii_count = mask_pii(req.message)

    # 1. Build context-aware search query from last 2 user turns + current message
    recent_user_turns = [m.content for m in req.history[-4:] if m.role == "user"]
    combined_search_text = " ".join([*recent_user_turns[-2:], req.message])
    city_filter = _detect_city_filter(combined_search_text)

    rag_result = await hybrid_search(
        SearchRequest(query=combined_search_text, city=city_filter, limit=4)
    )

    # 2. Assemble conversation prompt with grounded Qdrant knowledge
    history_block = "\n".join(
        f"{m.role.upper()}: {m.content}" for m in req.history[-6:]
    )
    prompt = (
        f"CHANNEL: {req.channel}\n"
        f"KNOWLEDGE_CONTEXT:\n{_format_context(rag_result.results)}\n\n"
        f"CONVERSATION_HISTORY:\n{history_block or 'No prior messages.'}\n\n"
        f"CLIENT_MESSAGE:\n{req.message}"
    )

    # 3. Call primary Gemini model with automatic self-healing fallback to Fast
    gemini_client = genai.Client()
    chosen_model = _select_primary_model(req)
    fallback_used = False

    gen_config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.2,
        response_mime_type="application/json",
        response_schema=LLMStructuredOutput,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=2)
        ),
    )

    try:
        response = await gemini_client.aio.models.generate_content(
            model=chosen_model,
            contents=prompt,
            config=gen_config,
        )
    except APIError as err:
        if chosen_model != FAST_MODEL:
            chosen_model = FAST_MODEL
            fallback_used = True
            try:
                response = await gemini_client.aio.models.generate_content(
                    model=FAST_MODEL,
                    contents=prompt,
                    config=gen_config,
                )
            except APIError as fallback_err:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Gemini API error: {fallback_err.message}",
                ) from fallback_err
        else:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Primary failed ({err.message}); Fallback '{FAST_MODEL}'",
            ) from err

    if not response.text:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Empty structured response from Gemini API.",
        )

    try:
        structured_ai = LLMStructuredOutput.model_validate_json(response.text)
    except ValidationError as val_err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Gemini output failed Pydantic schema validation.",
        ) from val_err

    # 4. Compute latency, token usage, and GDPR telemetry
    latency_ms = int((time.perf_counter() - started_at) * 1000)
    usage = response.usage_metadata
    prompt_tokens = (usage.prompt_token_count or 0) if usage else 0
    completion_tokens = (usage.candidates_token_count or 0) if usage else 0
    cost_usd = _estimate_cost_usd(chosen_model, prompt_tokens, completion_tokens)

    telemetry = TelemetryInfo(
        model_used=chosen_model,
        fallback_used=fallback_used,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        estimated_cost_usd=cost_usd,
        pii_masked_count=pii_count,
    )

    await _record_telemetry(req, structured_ai, telemetry, masked_msg)

    return ChatResponse(
        ai=structured_ai,
        matched_items=rag_result.results,
        telemetry=telemetry,
    )


async def get_telemetry_summary() -> TelemetrySummaryResponse:
    """Reads aggregated LLM router metrics and GDPR-masked logs from Redis."""
    r = None
    try:
        r = redis.from_url(REDIS_URL, decode_responses=True)
        totals = await r.hgetall("telemetry:totals")
        models_raw = await r.hgetall("telemetry:models")
        logs_raw = await r.lrange("telemetry:recent_logs", 0, 19)
    except (RedisError, OSError, ValueError) as err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis telemetry store is unreachable.",
        ) from err
    finally:
        if r is not None:
            await r.aclose()

    total_req = int(totals.get("total_requests", 0))
    total_tok = int(totals.get("total_tokens", 0))
    total_lat = int(totals.get("total_latency_ms", 0))
    total_cost = round(float(totals.get("total_cost_usd", 0.0)), 6)
    pii_total = int(totals.get("pii_masked_total", 0))
    fb_count = int(totals.get("fallback_count", 0))
    avg_lat = round(total_lat / total_req, 1) if total_req > 0 else 0.0

    by_model = {str(k): int(v) for k, v in models_raw.items()}
    recent_logs = [
        RecentLogEntry.model_validate(json.loads(entry)) for entry in logs_raw
    ]

    return TelemetrySummaryResponse(
        total_requests=total_req,
        total_tokens=total_tok,
        avg_latency_ms=avg_lat,
        total_estimated_cost_usd=total_cost,
        pii_masked_total=pii_total,
        fallback_count=fb_count,
        requests_by_model=by_model,
        recent_logs=recent_logs,
    )


async def generate_bilingual_offer(
    req: OfferGenerationRequest,
) -> OfferGenerationResponse:
    """Generates EN/EL marketing copy and a photorealistic AI property render URL."""
    prop = await get_property_by_code(req.property_code)
    if prop is None:
        rag_res = await hybrid_search(
            SearchRequest(
                query=f"{req.property_code} {req.city}", doc_type="property", limit=1
            )
        )
        prop = rag_res.results[0] if rag_res.results else None

    prop_code = prop.code if prop else req.property_code
    prop_title = prop.title if prop else f"{req.city} Featured Property"
    price_eur = prop.price_eur if prop else req.budget_eur
    city_label = (prop.city if prop and prop.city else req.city) or "Cyprus"
    pr_eligible = bool(prop.pr_eligible) if prop else False
    prop_desc = prop.description if prop else req.crm_summary

    prompt = (
        f"Create a personalized real estate offer in BOTH English and Greek for client "
        f"'{req.client_name}'.\n"
        f"Client context: {req.crm_summary}\n"
        f"Property: [{prop_code}] {prop_title} in {city_label}, Price EUR {price_eur}, "
        f"PR-eligible: {pr_eligible}. Details: {prop_desc}\n"
        f"Do not invent facts or promise discounts."
    )

    gemini_client = genai.Client()

    gen_config = types.GenerateContentConfig(
        temperature=0.4,
        response_mime_type="application/json",
        response_schema=BilingualOfferCopy,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=2)
        ),
    )

    try:
        response = await gemini_client.aio.models.generate_content(
            model=FAST_MODEL, contents=prompt, config=gen_config
        )
    except APIError as err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Gemini offer generation error: {err.message}",
        ) from err

    if not response.text:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Empty offer response from Gemini.",
        )

    try:
        copy_data = BilingualOfferCopy.model_validate_json(response.text)
    except ValidationError as val_err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Invalid bilingual copy JSON.",
        ) from val_err

    card_url = (
        f"https://image.pollinations.ai/prompt/{urllib.parse.quote(copy_data.image_prompt)}"
        "?width=1200&height=630&nologo=true&model=flux"
    )

    return OfferGenerationResponse(
        property_code=prop_code,
        property_title=prop_title,
        price_eur=price_eur,
        bilingual_copy=copy_data,
        card_image_url=card_url,
    )
