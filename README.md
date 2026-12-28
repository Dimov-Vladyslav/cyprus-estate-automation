# Cyprus Estate AI — Omnichannel Automation, GDPR Governance & Deep-Funnel Intelligence

End-to-end **AI Ecosystem & Revenue Automation Platform** built for the Cyprus real estate market (Limassol, Paphos, Nicosia, Larnaca). It unifies **WhatsApp Cloud API**, a **24/7 Voice AI Receptionist (`Vapi` + `ElevenLabs`)**, **Hybrid Vector RAG (`Qdrant`)**, **CRM & Project Operations (`HubSpot`, `Google Workspace`, `Make.com`, `ClickUp`)**, **EU GDPR Governance**, and **Deep-Funnel Marketing Attribution** behind a single containerized control plane.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Channels["Omnichannel Acquisition"]
        WA["WhatsApp Cloud API (EN / EL / RU)"]
        VAPI["Vapi + ElevenLabs (24/7 Voice AI)"]
        UI["Streamlit Control Console (:8501)"]
    end

    subgraph Orchestration["Self-Hosted n8n (:5678)"]
        WH["HMAC-SHA256 + 24h Redis Idempotency"]
        HITL["Human-in-the-Loop Lock (Pause / Resume)"]
        ERR["Global Error Handler (Self-Healing Alerts)"]
        CRON["09:00 Cyprus CMO Insights Scheduler"]
    end

    subgraph Core["FastAPI AI Gateway (:8000)"]
        GOV["X-API-Key + Rate Limit + GDPR PII Redactor"]
        RAG["Hybrid Vector Search (SKU + Cyprus PR/VAT Law)"]
        RTR["Tiered Gemini Router (Pro -> Fast Fallback)"]
        OFR["Bilingual EN/EL Offer + Flux Render Engine"]
        ANL["Deterministic UTM Deep-Funnel Aggregator"]
    end

    subgraph Data["Stateful Storage"]
        QD[("Qdrant Vector DB (:6333)")]
        RD[("Redis Cache & Audit (:6379)")]
    end

    subgraph Ops["CRM, Creative & Executive Ops"]
        HS["HubSpot CRM (Contacts & VIP Deals)"]
        GS["Google Sheets + Calendar + Gmail HITL"]
        MK["Make.com -> ClickUp Task + Villa Card"]
    end

    WA --> WH
    UI --> WH
    VAPI --> Orchestration
    WH --> HITL --> GOV
    GOV --> RAG --> QD
    RAG --> RTR --> RD
    Orchestration --> HS
    Orchestration --> GS
    Orchestration --> OFR --> MK
    CRON --> GS
    CRON --> ANL --> RD
    Orchestration -.-> ERR --> RD
```

---

## Key Engineering & Business Capabilities

### 1. Production Reliability & Security (`n8n` + `FastAPI` + `Redis`)
- **Cryptographic Webhook Verification:** Validates raw Meta payloads via `HMAC-SHA256` (`X-Hub-Signature-256`) and rejects forged requests (`401 Unauthorized`).
- **Idempotency & Sliding Context Memory:** Deduplicates Meta retries via `wa:seen:{wamid}` (`24h` TTL) and maintains multi-turn dialogue context under `chat:history:{user_id}` (`7-day` GDPR retention TTL).
- **Tiered LLM Routing & Self-Healing:** Routes complex investment/portfolio analysis to `PRO_MODEL` and real-time chat/voice to `FAST_MODEL` with automatic `APIError` fallback, `Pydantic` structured JSON enforcement (`response_schema`), and an `n8n` **Global Error Handler** logging failures into Redis (`alerts:workflow_errors`).

### 2. Grounded Hybrid RAG for Cyprus Real Estate & Residency Law (`Qdrant`)
- Indexes **20 curated Cyprus knowledge items** (`768`-dim `gemini-embedding-001` vectors with Qdrant payload indexes on `doc_type`, `city`, `price_eur`, and `bedrooms`):
  - **16 Property SKUs** across Limassol, Nicosia, Paphos, and Larnaca (`LIM-101`..`LAR-404`).
  - **4 Legal & Tax FAQs** covering **Cyprus Fast-Track Permanent Residency (Category 6.2 — EUR 300k threshold)**, **5% Reduced VAT rules**, and acquisition procedures.
- Strict business guardrails forbid hallucinated listings, unauthorized discounts, or unverified ROI promises.

### 3. 24/7 Voice AI Receptionist (`Vapi` + `ElevenLabs` + `Deepgram`)
- Sub-second live `tool-calls` webhook (`POST /webhook/vapi-events`) queries Qdrant listings mid-conversation and books viewing slots directly into **Google Calendar**.
- Asynchronous `end-of-call-report` pipeline (`Respond Early, Process Async`) scores full call transcripts and syncs leads into **Google Sheets** and **HubSpot CRM**.

### 4. Bilingual (English + Greek) Creative Pipeline & Human-in-the-Loop
- **Interactive HITL Escalation:** VIP leads (`budget >= EUR 500,000`), discount negotiations, or low-sentiment chats (`sentiment < 0.35`) trigger an HTML **Gmail** alert with 1-click **`Pause AI`** / **`Resume AI`** buttons (`GET /webhook/hitl-action`).
- **Automated Creative Assets (`Make.com` -> `ClickUp`):** Qualified deals (`lead_score >= 60`) generate personalized **English + Greek (`Ελληνικά`)** sales pitches alongside a `1200x630` architectural villa render and attach them directly to a new **ClickUp** broker task.

### 5. EU GDPR Governance & Deep-Funnel Strategic Insights
- **GDPR PII Masking & Data Minimization:** Custom regex redacts international/Cyprus phone numbers (`+357 96/99...`) and emails into `[PHONE_REDACTED]` / `[EMAIL_REDACTED]` across telemetry logs without corrupting 6–7 digit EUR property prices; raw PII is stripped before marketing batch analysis.
- **Deep-Funnel Attribution Engine:** Deterministic Python aggregation groups Google Sheets leads by `utm_source` (qualification rate `score >= 60`, high-intent actions, stated EUR pipeline, and token cost) before generating an actionable **CMO Morning Brief** at `09:00 Asia/Nicosia`.
- **Verified Unit Economics:** Qualified **EUR 3,675,000** in multi-channel stated buyer pipeline across 9 live test leads for **\$0.037** in total LLM API cost.

---

## Repository Structure

```text
.
├── docker-compose.yml                         # 5-container stack (Redis, Qdrant, n8n, FastAPI, Streamlit)
├── .env.example                               # Environment variable template
├── gateway/
│   ├── Dockerfile                             # FastAPI AI Gateway container
│   ├── requirements.txt
│   └── app/
│       ├── main.py                            # Health, Search, Chat, Offer, Telemetry & Analytics endpoints
│       ├── governance.py                      # Constant-time X-API-Key auth, Redis rate limit, GDPR PII redactor
│       ├── rag.py                             # Gemini embeddings + Qdrant hybrid vector/payload search
│       ├── router_llm.py                      # Tiered Gemini router, self-healing fallback, UTM KPI aggregator
│       └── schemas.py                         # Strict Pydantic v2 contracts & LLM structured output schemas
├── scripts/
│   └── seed_knowledge.py                      # Seeds 16 Cyprus properties + 4 PR/VAT legal FAQs into Qdrant
├── dashboard/
│   ├── Dockerfile                             # Streamlit Control & Governance Console (:8501)
│   ├── requirements.txt
│   └── dashboard.py                           # 3-tab omnichannel simulator, GDPR audit & CMO analytics UI
└── workflows/
    ├── whatsapp_pipeline.json                 # n8n: HMAC WhatsApp -> RAG -> Sheets/HubSpot/Calendar/Gmail/Make
    ├── vapi_voice_pipeline.json               # n8n: Vapi live tool-calls + async end-of-call CRM sync
    ├── strategic_insights_pipeline.json       # n8n: 09:00 Cyprus cron + webhook CMO deep-funnel brief
    ├── manager_action.json                    # n8n: Human-in-the-Loop Pause/Resume Redis lock webhook
    ├── error_handler.json                     # n8n: Global Error Trigger -> Redis self-healing alert queue
    └── make_clickup_offer.json                # Make.com blueprint: Webhook -> ClickUp Task + Villa Card upload
```

---

## Quick Start (Local Docker Deployment)

1. **Configure Environment:**
   ```bash
   cp .env.example .env
   # Fill in GEMINI_API_KEY and GATEWAY_API_KEY in .env
   ```

2. **Launch All 5 Microservices:**
   ```bash
   docker compose up -d --build
   ```

3. **Seed Cyprus Property & Legal Vector Knowledge Base (`Qdrant`):**
   ```bash
   docker compose exec fastapi-gateway python /app/scripts/seed_knowledge.py
   ```

4. **Import Automation Pipelines:**
   - Open **`http://localhost:5678`** (`n8n`), import the 5 JSON workflows from `workflows/`, bind credentials (`FastAPI Gateway Key`, `Redis`, `Google Workspace`, `HubSpot`), and click **Publish**.
   - Import `workflows/make_clickup_offer.json` into **Make.com** and connect your **ClickUp** list.

5. **Open Interfaces:**
   - **Streamlit Control & Governance Console:** `http://localhost:8501`
   - **FastAPI Interactive OpenAPI / Swagger:** `http://localhost:8000/docs`
   - **n8n Workflow Editor:** `http://localhost:5678`
   - **Qdrant Vector Dashboard:** `http://localhost:6333/dashboard`