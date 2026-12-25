from typing import Literal

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Params of hybrid search based on RAG"""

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
