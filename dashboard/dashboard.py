import hashlib
import hmac
import json
import os
import time
from typing import Any

import httpx
import pandas as pd
import redis
import streamlit as st
from redis.exceptions import RedisError

FASTAPI_URL = os.getenv("FASTAPI_URL", "http://fastapi-gateway:8000")
N8N_URL = os.getenv("N8N_URL", "http://n8n:5678")
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
GATEWAY_API_KEY = os.getenv("GATEWAY_API_KEY", "")
WHATSAPP_SECRET = os.getenv("WHATSAPP_WEBHOOK_SECRET", "whatsapp_dev_secret_2026")

PRESET_MESSAGES: dict[str, str] = {
    "Custom message...": "",
    "EN — Family Villa & Viewing (Limassol)": (
        "Hi! Looking for a 4-bedroom family villa in Limassol near Foley's "
        "English school, budget 790000 EUR. Can we book a viewing tomorrow?"
    ),
    "EL — Greek PR Apartment Search (Λεμεσός)": (
        "Γεια σας! Ψάχνω διαμέρισμα 2 υπνοδωματίων στη Λεμεσό μέχρι 360000 "
        "ευρώ για Μόνιμη Κατοικία (PR)."
    ),
    "RU — Cyprus 5% VAT & Legal FAQ (Русский)": (
        "Здравствуйте! Какие условия получения ПМЖ Кипра за покупку "
        "недвижимости от 300 000 евро и как работает льготный НДС 5%?"
    ),
    "EN — VIP Offer + ClickUp Trigger (Paphos)": (
        "Hello! My budget is 550000 EUR and I want an official offer for "
        "villa PAP-301 in Paphos. My email is vip.buyer@example.com."
    ),
}


def api_headers() -> dict[str, str]:
    """Builds internal authentication headers for FastAPI Gateway calls."""
    return {"X-API-Key": GATEWAY_API_KEY}


def fetch_health() -> dict[str, Any]:
    """Checks live connectivity of FastAPI, Redis, Qdrant, and Gemini key."""
    try:
        resp = httpx.get(f"{FASTAPI_URL}/health", timeout=120.0)
        resp.raise_for_status()
        return resp.json()
    except (httpx.HTTPError, ValueError):
        return {"status": "offline", "services": {}}


def send_signed_whatsapp(
    phone: str,
    contact_name: str,
    text: str,
    utm_source: str,
    message_id: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """Signs a Meta WhatsApp Cloud payload with HMAC-SHA256 and posts to n8n."""
    wamid = message_id or f"wamid.ui_{int(time.time() * 1000)}"
    payload = {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "contacts": [{"profile": {"name": contact_name}}],
                            "messages": [
                                {
                                    "from": phone,
                                    "id": wamid,
                                    "type": "text",
                                    "text": {"body": text},
                                    "referral": {"headline": utm_source},
                                }
                            ],
                        }
                    }
                ]
            }
        ],
    }
    raw_bytes = json.dumps(payload).encode("utf-8")
    signature = (
        "sha256="
        + hmac.new(
            WHATSAPP_SECRET.encode("utf-8"), raw_bytes, hashlib.sha256
        ).hexdigest()
    )

    resp = httpx.post(
        f"{N8N_URL}/webhook/whatsapp",
        content=raw_bytes,
        headers={
            "Content-Type": "application/json",
            "X-Hub-Signature-256": signature,
        },
        timeout=120.0,
    )
    try:
        data = resp.json()
    except ValueError:
        data = {"raw": resp.text}
    return resp.status_code, data


def toggle_hitl_mode(phone: str, action: str) -> str:
    """Calls n8n HITL Manager Action webhook to pause or resume AI replies."""
    resp = httpx.get(
        f"{N8N_URL}/webhook/hitl-action",
        params={"action": action, "user_id": f"wa_{phone}"},
        timeout=120.0,
    )
    return resp.text


def read_redis_governance() -> tuple[list[dict[str, Any]], list[str]]:
    """Reads self-healing n8n workflow errors and active HITL pauses from Redis."""
    r = None
    try:
        r = redis.from_url(REDIS_URL, decode_responses=True)
        pipe = r.pipeline()
        pipe.lrange("alerts:workflow_errors", 0, 9)
        pipe.keys("handoff:*")
        raw_errors, raw_handoffs = pipe.execute()
    except (RedisError, OSError, ValueError):
        return [], []
    finally:
        if r is not None:
            r.close()

    parsed_errors: list[dict[str, Any]] = []
    for entry in raw_errors:
        try:
            parsed_errors.append(json.loads(entry))
        except (ValueError, TypeError):
            parsed_errors.append({"raw_alert": str(entry)})

    paused_users = sorted(str(k).replace("handoff:", "") for k in raw_handoffs)
    return parsed_errors, paused_users


st.set_page_config(
    page_title="Cyprus Estate AI — Control & Governance Console",
    page_icon="🏛️",
    layout="wide",
)

if "chat_log" not in st.session_state:
    st.session_state.chat_log = []

with st.sidebar:
    st.title("🏛️ Cyprus Estate AI")
    st.caption("Automation, RAG & GDPR Governance Console")

    health = fetch_health()
    if health.get("status") == "ok":
        st.success("All Core Services Online")
    else:
        st.error("Gateway / DB Degraded")

    services = health.get("services", {})
    st.markdown(
        f"- **Redis Cache:** `{services.get('redis', 'unknown')}`\n"
        f"- **Qdrant Vector DB:** `{services.get('qdrant', 'unknown')}`\n"
        f"- **Gemini API Key:** `{services.get('gemini_api_key', 'unknown')}`"
    )
    st.divider()
    st.markdown(
        "**Connected Ecosystem**\n"
        "- `n8n` Self-Hosted Orchestrator\n"
        "- `FastAPI` + `Gemini` Tiered Router\n"
        "- `Qdrant` Hybrid Property/Legal RAG\n"
        "- `HubSpot` CRM + `Google Workspace`\n"
        "- `Vapi` + `ElevenLabs` 24/7 Voice AI\n"
        "- `Make.com` + `ClickUp` EN/EL Offers"
    )

st.header("Cyprus Estate — AI Ecosystem & Deep-Funnel Console")

tab_sandbox, tab_gov, tab_analytics = st.tabs(
    [
        "💬 Omnichannel & Creative Sandbox",
        "🛡️ AI Governance, GDPR & Reliability",
        "📈 Deep-Funnel Strategic Insights",
    ]
)

with tab_sandbox:
    col_wa, col_offer = st.columns([1.15, 1.0], gap="large")

    with col_wa:
        st.subheader("WhatsApp Cloud API Simulator (via n8n)")
        c1, c2 = st.columns(2)
        with c1:
            wa_phone = st.text_input("Client Phone", value="35796112233")
            wa_name = st.text_input("Client Name", value="Elena Georgiou")
        with c2:
            wa_utm = st.selectbox(
                "Ad Campaign (utm_source)",
                options=[
                    "meta_limassol_luxury_villas",
                    "google_limassol_pr_ads",
                    "meta_paphos_villas_campaign",
                    "whatsapp_organic",
                ],
            )
            preset_key = st.selectbox(
                "Multilingual Preset (EN / EL / RU)",
                options=list(PRESET_MESSAGES.keys()),
            )

        default_msg = PRESET_MESSAGES[preset_key]
        wa_text = st.text_area(
            "Incoming WhatsApp Message",
            value=default_msg,
            height=95,
            placeholder="Type a client inquiry...",
        )

        b1, b2, b3 = st.columns(3)
        with b1:
            send_clicked = st.button("Send via WhatsApp", type="primary")
        with b2:
            pause_clicked = st.button("Pause AI")
        with b3:
            resume_clicked = st.button("Resume AI")

        if pause_clicked:
            try:
                st.warning(toggle_hitl_mode(wa_phone, "pause"))
            except httpx.HTTPError as err:
                st.error(f"HITL webhook error: {err}")

        if resume_clicked:
            try:
                st.success(toggle_hitl_mode(wa_phone, "resume"))
            except httpx.HTTPError as err:
                st.error(f"HITL webhook error: {err}")

        if send_clicked and wa_text.strip():
            with st.spinner("Routing webhook through n8n -> FastAPI..."):
                try:
                    code, res = send_signed_whatsapp(
                        wa_phone.strip(),
                        wa_name.strip(),
                        wa_text.strip(),
                        wa_utm,
                    )
                    st.session_state.chat_log.append(
                        {"user": wa_text.strip(), "code": code, "response": res}
                    )
                except httpx.HTTPError as err:
                    st.error(f"n8n webhook request failed: {err}")

        for turn in reversed(st.session_state.chat_log[-4:]):
            with st.chat_message("user"):
                st.write(turn["user"])
            with st.chat_message("assistant"):
                res_data = turn["response"]
                if res_data.get("status") == "paused_for_human_agent":
                    st.info("⏸️ Paused for Human Broker (HITL lock active in Redis).")
                else:
                    st.write(res_data.get("reply_text", res_data))
                    st.caption(
                        f"HTTP {turn['code']} | Score: {res_data.get('lead_score')} | "
                        f"Action: {res_data.get('next_action')} | "
                        f"SKUs: {res_data.get('recommended_codes')} | "
                        f"Model: {res_data.get('model_used')}"
                    )

    with col_offer:
        st.subheader("Bilingual (EN + Greek) Offer & AI Render")
        o1, o2 = st.columns(2)
        with o1:
            offer_sku = st.selectbox(
                "Property SKU",
                options=["LIM-102", "PAP-301", "LIM-105", "LAR-401", "NIC-201"],
            )
            offer_client = st.text_input("Recipient Name", value="Nikos Papadopoulos")
        with o2:
            offer_city = st.selectbox(
                "City",
                options=["Limassol", "Paphos", "Larnaca", "Nicosia"],
            )
            offer_budget = st.number_input(
                "Client Budget (EUR)", min_value=100000, value=780000, step=25000
            )

        offer_summary = st.text_input(
            "CRM Context",
            value="Family buyer seeking PR-eligible home near private English school.",
        )

        if st.button("✨ Generate EN/EL Copy & Architectural Card"):
            with st.spinner("Generating bilingual copy & Flux architectural render..."):
                try:
                    resp = httpx.post(
                        f"{FASTAPI_URL}/api/v1/generate-offer",
                        headers=api_headers(),
                        json={
                            "client_name": offer_client,
                            "property_code": offer_sku,
                            "city": offer_city,
                            "budget_eur": int(offer_budget),
                            "crm_summary": offer_summary,
                        },
                        timeout=120.0,
                    )
                    resp.raise_for_status()
                    offer = resp.json()
                    copy_block = offer["bilingual_copy"]

                    st.image(
                        offer["card_image_url"],
                        caption=(
                            f"[{offer['property_code']}] {offer['property_title']} — "
                            f"EUR {offer['price_eur']}"
                        ),
                    )
                    st.markdown(f"**🇬🇧 {copy_block['headline_en']}**")
                    st.write(copy_block["pitch_en"])
                    st.markdown(f"**🇬🇷 {copy_block['headline_el']}**")
                    st.write(copy_block["pitch_el"])
                except (httpx.HTTPError, KeyError, ValueError) as err:
                    st.error(f"Offer generation failed: {err}")

        st.divider()
        st.subheader("24/7 Vapi Voice Receptionist Quick-Test")
        if st.button("Simulate Vapi Live Property Search Webhook"):
            try:
                v_resp = httpx.post(
                    f"{N8N_URL}/webhook/vapi-events",
                    json={
                        "message": {
                            "type": "tool-calls",
                            "toolCallList": [
                                {
                                    "id": "call_ui_demo",
                                    "function": {
                                        "name": "search_cyprus_properties",
                                        "arguments": {
                                            "query": "sea view flat near marina",
                                            "city": "Limassol",
                                            "max_price_eur": 450000,
                                        },
                                    },
                                }
                            ],
                        }
                    },
                    timeout=120.0,
                )
                v_resp.raise_for_status()
                st.json(v_resp.json())
            except (httpx.HTTPError, ValueError) as err:
                st.error(f"Vapi webhook test failed: {err}")

with tab_gov:
    st.subheader("EU GDPR Governance, Unit Economics & Self-Healing Monitor")
    if st.button("Refresh Telemetry"):
        st.rerun()

    try:
        tel_resp = httpx.get(
            f"{FASTAPI_URL}/api/v1/telemetry",
            headers=api_headers(),
            timeout=120.0,
        )
        tel_resp.raise_for_status()
        telemetry = tel_resp.json()
    except (httpx.HTTPError, ValueError) as err:
        telemetry = None
        st.error(f"Could not fetch telemetry from FastAPI: {err}")

    workflow_errors, paused_sessions = read_redis_governance()

    if telemetry:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total AI Requests", telemetry["total_requests"])
        m2.metric("Avg Latency", f"{telemetry['avg_latency_ms']} ms")
        m3.metric("Est. LLM Spend", f"${telemetry['total_estimated_cost_usd']:.4f}")
        m4.metric("GDPR PII Redacted", telemetry["pii_masked_total"])
        m5.metric("Self-Healing Fallbacks", telemetry["fallback_count"])

        g1, g2 = st.columns([1.0, 1.3], gap="large")
        with g1:
            st.markdown("#### Tiered Router Traffic by Model")
            by_model = telemetry.get("requests_by_model", {})
            if by_model:
                model_df = pd.DataFrame(
                    [{"model": k, "requests": v} for k, v in by_model.items()]
                )
                st.bar_chart(model_df, x="model", y="requests")
            else:
                st.info("No LLM traffic recorded yet.")

            st.markdown("#### Active Human-in-the-Loop Pauses")
            if paused_sessions:
                st.warning(", ".join(paused_sessions))
            else:
                st.success("0 chats paused — AI responding automatically 24/7.")

        with g2:
            st.markdown(
                "#### n8n Global Error Handler Alerts (`alerts:workflow_errors`)"
            )
            if workflow_errors:
                st.dataframe(pd.DataFrame(workflow_errors), hide_index=True)
            else:
                st.success("No recent workflow failures logged in Redis.")

        st.markdown(
            "#### GDPR-Anonymized Audit Trail (`[PHONE_REDACTED]` / `[EMAIL_REDACTED]`)"
        )
        recent_logs = telemetry.get("recent_logs", [])
        if recent_logs:
            st.dataframe(pd.DataFrame(recent_logs), hide_index=True)
        else:
            st.info("Send a message in Tab 1 to populate the GDPR audit trail.")

with tab_analytics:
    st.subheader("Deep-Funnel Strategic Insights (UTM Attribution & CMO Brief)")

    run_brief_btn = st.button(
        "Run Live Deep-Funnel Analysis (Google Sheets -> n8n -> LLM)",
        type="primary",
    )
    if run_brief_btn:
        with st.spinner("Reading Google Sheets via n8n & generating CMO Brief..."):
            try:
                trig = httpx.post(f"{N8N_URL}/webhook/generate-brief", timeout=120.0)
                trig.raise_for_status()
                st.success("Fresh Strategic Brief generated, cached & emailed!")
            except httpx.HTTPError as err:
                st.error(f"Failed to trigger n8n Strategic Insights pipeline: {err}")

    try:
        brief_resp = httpx.get(
            f"{FASTAPI_URL}/api/v1/analytics/latest-brief",
            headers=api_headers(),
            timeout=120.0,
        )
        report = brief_resp.json() if brief_resp.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        report = None

    if not report:
        st.info("No cached brief found yet. Click the button above to analyze leads.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Leads Analyzed", report["total_leads_analyzed"])
        qual_pct = report["overall_qualification_rate_pct"]
        k2.metric("Qualified Rate (Score >= 60)", f"{qual_pct}%")
        k3.metric("Total Stated Pipeline", f"EUR {report['total_pipeline_eur']:,}")
        k4.metric("Generated (UTC)", report["generated_at_utc"][:16].replace("T", " "))

        campaigns_list = report.get("campaigns", [])
        if campaigns_list:
            camp_df = pd.DataFrame(campaigns_list)
            ch1, ch2 = st.columns(2, gap="large")
            with ch1:
                st.markdown("#### Qualified vs. Total Leads by Campaign")
                st.bar_chart(
                    camp_df,
                    x="utm_source",
                    y=["total_leads", "qualified_leads", "high_intent_actions"],
                )
            with ch2:
                st.markdown("#### Average Lead Score by Campaign")
                st.bar_chart(camp_df, x="utm_source", y="avg_lead_score")

            st.markdown("#### Deterministic Campaign Attribution Table")
            st.dataframe(camp_df, hide_index=True)

        brief = report["brief"]
        st.divider()
        st.markdown("### AI Chief Marketing Officer — Executive Brief")
        st.write(brief["executive_summary"])

        b_win, b_low = st.columns(2, gap="large")
        with b_win:
            st.success(f"**Winning Campaign**\n\n{brief['winning_campaign']}")
        with b_low:
            st.warning(
                f"**Conversion Bottleneck**\n\n{brief['underperforming_campaign']}"
            )

        st.info(f"**Cyprus Demand Trends**\n\n{brief['demand_trends']}")
        st.markdown("#### Actionable Ad-Budget Reallocation Plan")
        for idx, rec in enumerate(brief.get("budget_recommendations", []), start=1):
            st.markdown(f"**{idx}.** {rec}")
