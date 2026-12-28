import os
import sys
from typing import Any

from google import genai
from google.genai import types
from qdrant_client import QdrantClient, models

COLLECTION_NAME = "cyprus_knowledge"
EMBEDDING_MODEL = "gemini-embedding-001"
VECTOR_SIZE = 768
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")

KNOWLEDGE_ITEMS: list[dict[str, Any]] = [
    # --- LIMASSOL ---
    {
        "code": "LIM-101",
        "doc_type": "property",
        "title": "Marina View 2-Bedroom Residence",
        "city": "Limassol",
        "district": "Neapolis",
        "price_eur": 420000,
        "bedrooms": 2,
        "pr_eligible": True,
        "description": (
            "Modern sea-view apartment 250m from the sandy beach, walking distance "
            "to Limassol Marina and cafes. Underfloor heating, VRV air conditioning, "
            "covered parking. High rental demand among IT professionals."
        ),
    },
    {
        "code": "LIM-102",
        "doc_type": "property",
        "title": "Agios Athanasios Family 4-Bedroom Villa",
        "city": "Limassol",
        "district": "Agios Athanasios",
        "price_eur": 780000,
        "bedrooms": 4,
        "pr_eligible": True,
        "description": (
            "Quiet hillside detached family villa 5 minutes from Foley's and Heritage "
            "private English schools. Private swimming pool, landscaped garden, "
            "photovoltaic solar panels, sea and city panorama."
        ),
    },
    {
        "code": "LIM-103",
        "doc_type": "property",
        "title": "Dasoudi Park 1-Bedroom Investment Flat",
        "city": "Limassol",
        "district": "Germasogeia",
        "price_eur": 265000,
        "bedrooms": 1,
        "pr_eligible": False,
        "description": (
            "Turnkey furnished apartment in gated complex with communal pool and gym, "
            "400m from Dasoudi eucalyptus beach. High short-term Airbnb and expat "
            "rental yield (~6.8% annually)."
        ),
    },
    {
        "code": "LIM-104",
        "doc_type": "property",
        "title": "Mouttagiaka Seafront Sky Penthouse",
        "city": "Limassol",
        "district": "Mouttagiaka",
        "price_eur": 1450000,
        "bedrooms": 3,
        "pr_eligible": True,
        "description": (
            "VIP luxury penthouse on the first coastline with private rooftop infinity "
            "pool, panoramic Mediterranean views, smart-home system, 24/7 concierge, "
            "resident spa and fitness club."
        ),
    },
    {
        "code": "LIM-105",
        "doc_type": "property",
        "title": "Mesa Geitonia Tech-Hub 2-Bedroom Flat",
        "city": "Limassol",
        "district": "Mesa Geitonia",
        "price_eur": 355000,
        "bedrooms": 2,
        "pr_eligible": True,
        "description": (
            "Brand-new A-class energy-efficient residence close to business centers "
            "and highway access. Qualifies for Cyprus Fast-Track Permanent Residency "
            "and reduced 5% VAT for primary buyers."
        ),
    },
    # --- NICOSIA ---
    {
        "code": "NIC-201",
        "doc_type": "property",
        "title": "Engomi Diplomatic Quarter 3-Bedroom Apartment",
        "city": "Nicosia",
        "district": "Engomi",
        "price_eur": 340000,
        "bedrooms": 3,
        "pr_eligible": True,
        "description": (
            "Spacious apartment on a quiet green street near embassies, European "
            "University Cyprus, and cafes. Deep covered veranda, EV charger, "
            "ideal for families or academic rental."
        ),
    },
    {
        "code": "NIC-202",
        "doc_type": "property",
        "title": "Strovolos Modern House Near The Grammar School",
        "city": "Nicosia",
        "district": "Strovolos",
        "price_eur": 495000,
        "bedrooms": 4,
        "pr_eligible": True,
        "description": (
            "Two-storey detached family home with private garden and home office, "
            "easy commute to The Grammar Junior School and Falcon School. "
            "Includes 5kW solar system and underfloor heat pump."
        ),
    },
    {
        "code": "NIC-203",
        "doc_type": "property",
        "title": "City Center Business 1-Bedroom Suite",
        "city": "Nicosia",
        "district": "Trypiotis",
        "price_eur": 195000,
        "bedrooms": 1,
        "pr_eligible": False,
        "description": (
            "Smart urban apartment steps from Makariou Avenue and Eleftheria Square. "
            "Strong long-term corporate rental demand from Big-4 and consulting staff."
        ),
    },
    {
        "code": "NIC-204",
        "doc_type": "property",
        "title": "Athalassa Park View 2-Bedroom Penthouse",
        "city": "Nicosia",
        "district": "Aglantzia",
        "price_eur": 310000,
        "bedrooms": 2,
        "pr_eligible": True,
        "description": (
            "Penthouse with 65 sq.m. private roof garden overlooking Athalassa "
            "National Forest Park. Peaceful green area for jogging and cycling, "
            "eligible for Cyprus Permanent Residency."
        ),
    },
    # --- PAPHOS ---
    {
        "code": "PAP-301",
        "doc_type": "property",
        "title": "Coral Bay Mediterranean 3-Bedroom Pool Villa",
        "city": "Paphos",
        "district": "Peyia",
        "price_eur": 540000,
        "bedrooms": 3,
        "pr_eligible": True,
        "description": (
            "Detached coastal villa near Sea Caves with private infinity pool and "
            "sunset sea views. 3 minutes drive to Coral Bay sandy beach and TLC "
            "Private English School."
        ),
    },
    {
        "code": "PAP-302",
        "doc_type": "property",
        "title": "Universal Lagoon 2-Bedroom Holiday Apartment",
        "city": "Paphos",
        "district": "Kato Paphos",
        "price_eur": 245000,
        "bedrooms": 2,
        "pr_eligible": False,
        "description": (
            "Ground-floor apartment with private patio facing resort lagoon pool. "
            "15-minute walk to Paphos Harbour and mall, popular holiday home."
        ),
    },
    {
        "code": "PAP-303",
        "doc_type": "property",
        "title": "Tala Hills Panoramic 4-Bedroom Stone Villa",
        "city": "Paphos",
        "district": "Tala",
        "price_eur": 690000,
        "bedrooms": 4,
        "pr_eligible": True,
        "description": (
            "Elevated hillside villa offering a cooler breeze and low summer humidity. "
            "Heated infinity pool, fireplace, full coastline views over Paphos."
        ),
    },
    {
        "code": "PAP-304",
        "doc_type": "property",
        "title": "Konia International School 3-Bedroom Townhouse",
        "city": "Paphos",
        "district": "Konia",
        "price_eur": 325000,
        "bedrooms": 3,
        "pr_eligible": True,
        "description": (
            "Contemporary townhouse in gated village 5 minutes from the International "
            "School of Paphos (ISOP). Meets the €300,000 threshold for Cyprus PR."
        ),
    },
    # --- LARNACA ---
    {
        "code": "LAR-401",
        "doc_type": "property",
        "title": "New Marina Horizon 2-Bedroom Sea-View Flat",
        "city": "Larnaca",
        "district": "New Marina",
        "price_eur": 305000,
        "bedrooms": 2,
        "pr_eligible": True,
        "description": (
            "High capital-growth zone next to the Larnaca Marina redevelopment, "
            "10 minutes from Larnaca International Airport. PR-eligible new build."
        ),
    },
    {
        "code": "LAR-402",
        "doc_type": "property",
        "title": "Mackenzie Beach 1-Bedroom Coastal Loft",
        "city": "Larnaca",
        "district": "Mackenzie",
        "price_eur": 230000,
        "bedrooms": 1,
        "pr_eligible": False,
        "description": (
            "100m from Mackenzie Blue Flag beach and seafront restaurants. "
            "Top short-term holiday occupancy from spring through late autumn."
        ),
    },
    {
        "code": "LAR-403",
        "doc_type": "property",
        "title": "Oroklini Hillside 3-Bedroom Family Villa",
        "city": "Larnaca",
        "district": "Oroklini",
        "price_eur": 390000,
        "bedrooms": 3,
        "pr_eligible": True,
        "description": (
            "Quiet residential villa with private pool near Oroklini nature reserve, "
            "5 minutes to sandy beaches and 12 minutes to American Academy Larnaca."
        ),
    },
    # --- CYPRUS LEGAL, PR & TAX FAQ ---
    {
        "code": "FAQ-501",
        "doc_type": "faq",
        "title": "Cyprus Fast-Track Permanent Residency (PR Category 6.2 — €300k Rule)",
        "description": (
            "Non-EU buyers purchasing brand-new real estate from a developer worth at "
            "least €300,000 (+ VAT) qualify for lifelong Cyprus Permanent Residency "
            "in ~2-4 months. Covers main applicant, spouse, and unmarried student "
            "children up to age 25. Requires clean criminal record and proven annual "
            "income from abroad of at least €50,000 (+€15,000 spouse, +€10,000/child)."
        ),
    },
    {
        "code": "FAQ-502",
        "doc_type": "faq",
        "title": "Cyprus 5% Reduced VAT vs 19% Standard VAT on Property",
        "description": (
            "New properties in Cyprus carry 19% standard VAT, but individuals buying "
            "their primary personal residence qualify for reduced 5% VAT on the first "
            "130 sq.m. (for homes up to €350,000, phased cap up to 190 sq.m. / "
            "€475,000). Resale properties have 0% VAT (only Transfer Fees apply)."
        ),
    },
    {
        "code": "FAQ-503",
        "doc_type": "faq",
        "title": "Buying Process, Reservation Deposit & Legal Due Diligence",
        "description": (
            "1) Reservation deposit (€5,000-€10,000) reserves the unit for 3-4 weeks. "
            "2) Independent lawyer checks Title Deeds, permits, and bank waivers. "
            "3) Contract of Sale is signed (typically 30% first stage payment) and "
            "deposited at the Land Registry for Specific Performance buyer protection."
        ),
    },
    {
        "code": "FAQ-504",
        "doc_type": "faq",
        "title": "Annual Property Taxes & Rental Rules in Cyprus",
        "description": (
            "Cyprus has 0% annual state immovable property tax (only small municipal "
            "fees of €150-€350/year). Gross rental yields average 5.5%-7.5%. Note: "
            "homes bought under 5% primary-residence VAT or PR 6.2 are for personal "
            "residence, whereas standard-VAT or resale units can be freely rented."
        ),
    },
]


def _format_text_for_embedding(item: dict[str, Any]) -> str:
    """Combines semantic card fields into a single string for embedding."""
    if item["doc_type"] == "faq":
        return f"Cyprus Legal & Tax FAQ — {item['title']}: {item['description']}"

    pr_note = (
        "Eligible for Cyprus Permanent Residency (PR €300k+)."
        if item["pr_eligible"]
        else "Under €300k investment or holiday property."
    )
    return (
        f"{item['title']} in {item['city']} ({item['district']}), Cyprus. "
        f"Price: EUR {item['price_eur']}, Bedrooms: {item['bedrooms']}. "
        f"{pr_note} {item['description']}"
    )


def main() -> None:
    if not os.getenv("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY is missing in environment.", file=sys.stderr)
        sys.exit(1)

    print(f"1/3 Generating {len(KNOWLEDGE_ITEMS)} vectors via {EMBEDDING_MODEL}...")
    gemini = genai.Client()
    texts: list = [_format_text_for_embedding(item) for item in KNOWLEDGE_ITEMS]

    embed_resp = gemini.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=VECTOR_SIZE,
        ),
    )

    if not embed_resp.embeddings or len(embed_resp.embeddings) != len(KNOWLEDGE_ITEMS):
        raise RuntimeError("Unexpected embeddings response from Gemini API.")

    print(f"2/3 Preparing collection '{COLLECTION_NAME}' in Qdrant ({QDRANT_URL})...")
    qdrant = QdrantClient(url=QDRANT_URL)

    if qdrant.collection_exists(COLLECTION_NAME):
        qdrant.delete_collection(COLLECTION_NAME)

    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE,
        ),
    )

    qdrant.create_payload_index(
        COLLECTION_NAME, "doc_type", models.PayloadSchemaType.KEYWORD
    )
    qdrant.create_payload_index(
        COLLECTION_NAME, "city", models.PayloadSchemaType.KEYWORD
    )
    qdrant.create_payload_index(
        COLLECTION_NAME, "price_eur", models.PayloadSchemaType.INTEGER
    )
    qdrant.create_payload_index(
        COLLECTION_NAME, "bedrooms", models.PayloadSchemaType.INTEGER
    )

    points: list[models.PointStruct] = []
    for idx, (item, emb) in enumerate(
        zip(KNOWLEDGE_ITEMS, embed_resp.embeddings, strict=True), start=1
    ):
        if not emb.values:
            raise RuntimeError(f"Empty vector values for item {item['code']}")
        points.append(
            models.PointStruct(
                id=idx,
                vector=emb.values,
                payload=item,
            )
        )

    print(f"3/3 Uploading {len(points)} indexed items to Qdrant...")
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"SUCCESS! Seeded {len(points)} items into '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()
