from typing import Literal

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Hybrid search parameters based on RAG."""

    query: str = Field(
        ...,
        min_length=2,
        description="Search query in different languages.",
        examples=["Quiet family villa near English school with pool"],
    )
    city: str | None = Field(
        default=None,
        description="Strict filter by city: Limassol, Nicosia, Paphos, Larnaca",
        examples=["Limassol"],
    )
    max_price_eur: int | None = Field(
        default=None,
        gt=0,
        description="Max budget in EUR",
        examples=[800000],
    )
    min_bedrooms: int | None = Field(
        default=None,
        ge=1,
        description="Min count of bedrooms",
        examples=[2],
    )
    doc_type: Literal["property", "faq"] | None = Field(
        default=None,
        description="Doc type: 'property' (object) or 'faq' (laws, taxes)",
    )
    limit: int = Field(default=3, ge=1, le=10)


class KnowledgeItem(BaseModel):
    """Found real estate property or legal FAQ item."""

    code: str
    doc_type: Literal["property", "faq"]
    title: str
    city: str | None = None
    district: str | None = None
    price_eur: int | None = None
    bedrooms: int | None = None
    pr_eligible: bool | None = None
    description: str
    similarity_score: float


class SearchResponse(BaseModel):
    """Response from hybrid vector search."""

    total_found: int
    results: list[KnowledgeItem]


class ChatMessage(BaseModel):
    """Single message turn from conversation history."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Incoming client message payload from n8n, voice widget, or web demo."""

    user_id: str = Field(
        ...,
        min_length=1,
        description="Unique client ID (Telegram chat_id, WhatsApp phone, or session)",
        examples=["tg_984120"],
    )
    message: str = Field(
        ...,
        min_length=1,
        description="Raw client message.",
        examples=[
            (
                "Hi! Looking for a 3-4 bedroom family villa in Limassol near an English "
                "school, budget up to 800k. My phone is +357 99 456789."
            )
        ],
    )
    channel: Literal["telegram", "whatsapp", "voice", "web"] = Field(
        default="web",
        description="Source communication channel",
    )
    utm_source: str | None = Field(
        default=None,
        description="Marketing campaign UTM tag for deep-funnel attribution",
        examples=["meta_limassol_families"],
    )
    model_tier: Literal["auto", "fast", "pro"] = Field(
        default="auto",
        description="Routing mode: 'auto', 'fast, or 'pro'",
    )
    history: list[ChatMessage] = Field(
        default_factory=list,
        description="Previous dialogue turns loaded from Redis",
    )


class LLMStructuredOutput(BaseModel):
    """Strict JSON contract enforced directly on Gemini response_schema."""

    reply_text: str = Field(
        ...,
        description=(
            "Helpful, concise reply in the exact language used by the client, "
            "strictly grounded in the provided Cyprus knowledge context."
        ),
    )
    detected_language: Literal["en", "el", "ru", "other"] = Field(
        ...,
        description="Detected language of the client message.",
    )
    intent: Literal[
        "property_search",
        "legal_faq",
        "book_viewing",
        "price_negotiation",
        "complaint",
        "general",
    ] = Field(..., description="Primary business intent of the message.")
    lead_score: int = Field(
        ...,
        ge=0,
        le=100,
        description=(
            "Lead qualification score 0-100 based on budget clarity, timeline, "
            "property specificity, and viewing readiness."
        ),
    )
    extracted_budget_eur: int | None = Field(
        default=None,
        description="Client budget in EUR if stated in message or history, else null.",
    )
    extracted_city: str | None = Field(
        default=None,
        description="Target Cyprus city (Limassol, Nicosia, Paphos, Larnaca) or null.",
    )
    recommended_codes: list[str] = Field(
        default_factory=list,
        description="Knowledge item codes referenced in the reply (e.g. ['LIM-102']).",
    )
    sentiment: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Client sentiment from 0.0 (angry/frustrated) to 1.0 (enthusiastic).",
    )
    next_action: Literal["none", "book_viewing", "send_offer", "human_handoff"] = Field(
        ...,
        description=(
            "Action trigger for n8n: 'book_viewing' if client wants a tour/call slot; "
            "'send_offer' if client wants brochure/offer details on a specific unit; "
            "'human_handoff' if budget >= 500000, sentiment < 0.35, or asks for human; "
            "otherwise 'none'."
        ),
    )
    crm_summary: str = Field(
        ...,
        description="Concise 1-sentence English summary of client needs for HubSpot CRM.",
    )


class TelemetryInfo(BaseModel):
    """Per-request execution telemetry and GDPR governance metrics."""

    model_used: str
    fallback_used: bool
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    pii_masked_count: int


class ChatResponse(BaseModel):
    """Full AI Gateway response returned to n8n / client."""

    ai: LLMStructuredOutput
    matched_items: list[KnowledgeItem]
    telemetry: TelemetryInfo


class RecentLogEntry(BaseModel):
    """Anonymized GDPR-safe audit log record stored in Redis."""

    timestamp_utc: str
    channel: str
    utm_source: str | None = None
    masked_message: str
    model_used: str
    intent: str
    lead_score: int
    next_action: str
    latency_ms: int
    estimated_cost_usd: float


class TelemetrySummaryResponse(BaseModel):
    """Aggregated gateway governance and cost telemetry from Redis."""

    total_requests: int
    total_tokens: int
    avg_latency_ms: float
    total_estimated_cost_usd: float
    pii_masked_total: int
    fallback_count: int
    requests_by_model: dict[str, int]
    recent_logs: list[RecentLogEntry]


class OfferGenerationRequest(BaseModel):
    """Input payload for bilingual marketing offer & visual card generation."""

    client_name: str = Field(..., min_length=1, examples=["Nikos Papadopoulos"])
    property_code: str = Field(..., min_length=2, examples=["LIM-102"])
    city: str = Field(default="Cyprus", examples=["Limassol"])
    budget_eur: int | None = Field(default=None, examples=[800000])
    crm_summary: str = Field(
        ...,
        min_length=3,
        examples=["VIP family buyer seeking 4-bed villa near Foley's school."],
    )


class BilingualOfferCopy(BaseModel):
    """Structured bilingual (English + Greek) copy generated by Gemini."""

    headline_en: str = Field(
        ..., min_length=12, description="Catchy English offer headline."
    )
    pitch_en: str = Field(
        ...,
        min_length=50,
        description="Persuasive 2-3 sentence English personalized property pitch.",
    )
    headline_el: str = Field(
        ..., min_length=12, description="Catchy Greek (Ελληνικά) offer headline."
    )
    pitch_el: str = Field(
        ...,
        min_length=50,
        description="Persuasive 2-3 sentence Greek (Ελληνικά) property pitch.",
    )
    image_prompt: str = Field(
        ...,
        min_length=30,
        description=(
            "Concise 20-word photorealistic architectural photography prompt of this "
            "exact Cyprus property at golden hour, no text or watermarks."
        ),
    )


class OfferGenerationResponse(BaseModel):
    """Complete creative asset bundle."""

    property_code: str
    property_title: str
    price_eur: int | None = None
    bilingual_copy: BilingualOfferCopy
    card_image_url: str


class FunnelRowInput(BaseModel):
    """Single anonymized lead row read from Google Sheets."""

    utm_source: str = Field(default="direct_organic")
    city: str | None = Field(default=None)
    budget_eur: int | float | str | None = Field(default=None)
    lead_score: int | float | str | None = Field(default=0)
    sentiment: int | float | str | None = Field(default=0.5)
    intent: str = Field(default="general")
    next_action: str = Field(default="none")
    cost_usd: int | float | str | None = Field(default=0.0)


class FunnelAnalyticsRequest(BaseModel):
    """Batch of funnel rows."""

    rows: list[FunnelRowInput] = Field(..., min_length=1)


class CampaignMetrics(BaseModel):
    """Deterministic deep-funnel KPI aggregation for a single campaign."""

    utm_source: str
    total_leads: int
    qualified_leads: int
    qualification_rate_pct: float
    high_intent_actions: int
    avg_lead_score: float
    avg_budget_eur: int | None = None
    top_city: str | None = None
    ai_spend_usd: float


class ExecutiveBriefOutput(BaseModel):
    """Structured strategic brief generated by AI from verified KPIs."""

    executive_summary: str = Field(
        ...,
        description="2-3 sentence executive overview of funnel performance.",
    )
    winning_campaign: str = Field(
        ...,
        description="Best UTM source by lead quality/pipeline and why.",
    )
    underperforming_campaign: str = Field(
        ...,
        description="Weakest UTM source or conversion bottleneck to fix.",
    )
    budget_recommendations: list[str] = Field(
        ...,
        description="3 concrete ad-budget reallocation or targeting actions.",
    )
    demand_trends: str = Field(
        ...,
        description="Key Cyprus city, budget, and buyer-intent trend observed.",
    )


class StrategicBriefResponse(BaseModel):
    """Full deep-funnel analytics report stored in Redis and emailed to CMO."""

    generated_at_utc: str
    total_leads_analyzed: int
    overall_qualification_rate_pct: float
    total_pipeline_eur: int
    model_used: str
    fallback_used: bool
    campaigns: list[CampaignMetrics]
    brief: ExecutiveBriefOutput
