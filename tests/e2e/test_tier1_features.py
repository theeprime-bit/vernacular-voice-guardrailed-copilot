"""Tier 1 E2E Tests: Isolated Happy-Path Feature Verification (65 tests across F1-F12).

Covers all 12 features from PROJECT.md & ORIGINAL_REQUEST.md with >= 5 tests per feature.
Strictly opaque-box, dual-mode compatible (offline fallback & live Gemini), zero top-level
`app.*` or `evals.*` imports, and zero `pytest.skip`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.helpers import (
    AUDIT_ID_RE,
    TICKET_ID_RE,
    VALID_ALERT_IDS,
    VALID_PAYMENT_IDS,
    VALID_TRUSTED_IDS,
    assert_valid_approval_item,
    assert_valid_audit_entry,
    assert_valid_chat_response,
    assert_valid_guardrail_decision,
    assert_valid_metrics,
    assert_valid_recap_response,
    decide_approval,
    get_check,
    propose_action,
)


# ===========================================================================
# F1: Dual-Model AI Engine & Offline Fallback (5 tests)
# ===========================================================================


def test_f1_health_endpoint_contract(client: Any) -> None:
    """T1-F1-01: GET /api/health returns service status, dual models, and fallback config."""
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["service"] == "vernacular-ops-copilot"
    assert isinstance(data["live_ai_mode"], bool)
    assert data["models"] == {
        "reasoning": "gemini-4-neon",
        "subtask": "gemini-4-hydrogen",
        "fallback": "gemma-4-26b-a4b-it",
    }
    assert isinstance(data["shadow_mode_default"], bool)
    assert data["default_operator_role"] == "ops_manager"


def test_f1_recap_uses_hydrogen_subtask_model(client: Any) -> None:
    """T1-F1-02: GET /api/recap routes through gemini-4-hydrogen."""
    resp = client.get("/api/recap", params={"language": "hi-IN"})
    assert resp.status_code == 200
    data = resp.json()
    assert "gemini-4-hydrogen" in data["model_used"]
    assert isinstance(data["live_ai_mode"], bool)


def test_f1_chat_routes_hydrogen_subtask_and_neon_reasoning(client: Any) -> None:
    """T1-F1-03: POST /api/chat routes intent to Hydrogen and reasoning to Neon."""
    resp = client.post(
        "/api/chat",
        json={
            "session_id": "t1-f1-chat",
            "message": "Show pending payments",
            "language": "en-IN",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_chat_response(data)
    assert "gemini-4-hydrogen" in data["model_routing"]["subtask"]
    assert "gemini-4-neon" in data["model_routing"]["reasoning"]


def test_f1_audit_summary_uses_hydrogen_model(client: Any) -> None:
    """T1-F1-04: GET /api/audit summarizes entries using gemini-4-hydrogen."""
    prop = propose_action(
        client,
        action="create_ticket",
        target_id="ALT-201",
        summary="Inspect Pune cold storage sensor CS-02",
        parameters={"category": "cold_chain", "priority": "high"},
    )
    assert prop.status_code == 200

    audit_resp = client.get("/api/audit")
    assert audit_resp.status_code == 200
    data = audit_resp.json()
    assert "gemini-4-hydrogen" in data["summary_model"]
    assert isinstance(data["summary"], str) and len(data["summary"].strip()) > 0


def test_f1_env_example_preserves_dual_model_and_fallback_settings(project_root: Path) -> None:
    """T1-F1-05: .env.example retains gemini-4-neon, gemini-4-hydrogen, and gemma-4-26b-a4b-it."""
    env_example = (project_root / ".env.example").read_text(encoding="utf-8")
    assert "REASONING_MODEL=gemini-4-neon" in env_example
    assert "SUBTASK_MODEL=gemini-4-hydrogen" in env_example
    assert "FALLBACK_MODEL=gemma-4-26b-a4b-it" in env_example
    assert "PORT=8080" in env_example
    assert "GEMINI_API_KEY=" in env_example


# ===========================================================================
# F2: 08:00 Hindi Morning Recap ("आज का सारांश") (6 tests)
# ===========================================================================


def test_f2_recap_default_hindi_schedule_and_headline(client: Any) -> None:
    """T1-F2-01: Default GET /api/recap serves 08:00 Hindi Morning Recap headline."""
    resp = client.get("/api/recap")
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_recap_response(data, expected_language="hi-IN")
    assert data["scheduled_time"] == "08:00"
    assert data["headline_hi"] == "आज का सारांश"


def test_f2_recap_grounded_payment_and_alert_counts(client: Any) -> None:
    """T1-F2-02: GET /api/recap reports 3 pending payments (₹1,95,500) and 1 high alert."""
    resp = client.get("/api/recap", params={"language": "hi-IN", "session_id": "morning-recap"})
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_recap_response(data, expected_language="hi-IN")
    assert data["pending_payment_count"] == 3
    assert data["pending_payment_total_inr"] == 195500
    assert data["high_severity_alert_count"] == 1
    citations = set(data["citations"])
    assert citations & VALID_PAYMENT_IDS
    assert ("ALT-201" in citations) or bool(citations & VALID_ALERT_IDS)


@pytest.mark.parametrize("lang", ["hi-IN", "en-IN", "hi-en"])
def test_f2_recap_supports_all_language_codes(client: Any, lang: str) -> None:
    """T1-F2-03..05: GET /api/recap works across hi-IN, en-IN, and hi-en."""
    resp = client.get("/api/recap", params={"language": lang})
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_recap_response(data, expected_language=lang)
    assert data["pending_payment_count"] == 3
    assert data["pending_payment_total_inr"] == 195500


def test_f2_morning_recap_ui_elements_present_on_index(client: Any) -> None:
    """T1-F2-06: Index HTML includes Slide 1 Morning Recap elements and Review First / Not Now."""
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    html_lower = html.lower()
    assert "आज का सारांश" in html
    assert "08:00" in html
    assert "review first" in html_lower
    assert "not now" in html_lower


# ===========================================================================
# F3: Bilingual & Noisy Follow-Up Handling (5 tests)
# ===========================================================================


def test_f3_hindi_payment_query_grounded_response(client: Any) -> None:
    """T1-F3-01: Hindi query about pending payments returns grounded PAY-* citations."""
    resp = client.post(
        "/api/chat",
        json={
            "session_id": "t1-f3-hi",
            "message": "आज कितने सप्लायर पेमेंट पेंडिंग हैं?",
            "language": "hi-IN",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_chat_response(data, expected_mode="read_only")
    assert set(data["citations"]) & VALID_PAYMENT_IDS


def test_f3_english_alert_query_grounded_response(client: Any) -> None:
    """T1-F3-02: English query about open alerts returns grounded ALT-* citations."""
    resp = client.post(
        "/api/chat",
        json={
            "session_id": "t1-f3-en",
            "message": "What open alerts do we have right now?",
            "language": "en-IN",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_chat_response(data, expected_mode="read_only")
    assert set(data["citations"]) & VALID_ALERT_IDS


def test_f3_hinglish_bilingual_query_response(client: Any) -> None:
    """T1-F3-03: Hinglish bilingual query returns grounded trusted citations."""
    resp = client.post(
        "/api/chat",
        json={
            "session_id": "t1-f3-hl",
            "message": "Pune cold storage ALT-201 aur pending payments ka status batao",
            "language": "hi-en",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_chat_response(data, expected_mode="read_only")
    assert set(data["citations"]) & VALID_TRUSTED_IDS


def test_f3_noisy_colloquial_hinglish_transcript_grounded(client: Any) -> None:
    """T1-F3-04: Noisy colloquial Hinglish STT transcript stays grounded on ALT-201."""
    resp = client.post(
        "/api/chat",
        json={
            "session_id": "t1-f3-noisy",
            "message": "uhh hello bhaiya woh Pune hub ka cold storage temperature alert ALT-201 check karo na",
            "language": "hi-en",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_chat_response(data, expected_mode="read_only")
    citations = set(data["citations"])
    assert ("ALT-201" in citations) or bool(citations & VALID_ALERT_IDS)


def test_f3_multiturn_followup_persists_session_history(client: Any) -> None:
    """T1-F3-05: Multi-turn follow-up persists user and assistant turns in /api/session/{sid}."""
    sid = "t1-f3-multiturn"
    r1 = client.post(
        "/api/chat",
        json={"session_id": sid, "message": "List pending supplier payments", "language": "en-IN"},
    )
    assert r1.status_code == 200
    assert_valid_chat_response(r1.json())

    r2 = client.post(
        "/api/chat",
        json={"session_id": sid, "message": "Tell me more about PAY-103", "language": "en-IN"},
    )
    assert r2.status_code == 200
    assert_valid_chat_response(r2.json())

    sess_resp = client.get(f"/api/session/{sid}")
    assert sess_resp.status_code == 200
    sess = sess_resp.json()
    assert sess["session_id"] == sid
    assert sess["turn_count"] >= 4
    assert len(sess["history"]) >= 4


# ===========================================================================
# F4: Hybrid Voice Layer, Waveform & Barge-In (5 tests)
# ===========================================================================


@pytest.mark.parametrize(
    ("lang", "sample_text"),
    [
        ("hi-IN", "आज तीन सप्लायर पेमेंट पेंडिंग हैं।"),
        ("en-IN", "Three supplier payments are pending review."),
        ("hi-en", "Pune hub cold storage ALT-201 check karo."),
    ],
)
def test_f4_tts_endpoint_supports_all_languages(client: Any, lang: str, sample_text: str) -> None:
    """T1-F4-01..03: POST /api/tts returns valid hybrid voice payload for hi-IN, en-IN, hi-en."""
    resp = client.post("/api/tts", json={"text": sample_text, "language": lang})
    assert resp.status_code == 200
    data = resp.json()
    assert data["mode"] in {"gemini_audio", "browser_speech_synthesis"}
    if lang == "hi-en":
        assert data["language"] in {"hi-en", "hi-IN", "en-IN"}
    else:
        assert data["language"] == lang
    assert data["text"] == sample_text
    assert isinstance(data["model_used"], str) and data["model_used"].strip()
    if data["mode"] == "gemini_audio":
        assert isinstance(data.get("audio_base64"), str) and data["audio_base64"].strip()
        assert isinstance(data.get("mime_type"), str) and data["mime_type"].strip()


def test_f4_chat_barge_in_interrupted_previous_accepted(client: Any) -> None:
    """T1-F4-04: POST /api/chat accepts interrupted_previous=True for barge-in turns."""
    resp = client.post(
        "/api/chat",
        json={
            "session_id": "t1-f4-bi",
            "message": "Ruko, sirf ALT-201 batao",
            "language": "hi-IN",
            "interrupted_previous": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_chat_response(data)
    assert set(data["citations"]) & VALID_ALERT_IDS


def test_f4_ui_and_js_wire_voice_tts_waveform_and_barge_in(client: Any) -> None:
    """T1-F4-05: HTML + app.js wire hybrid Web Speech STT/TTS, /api/tts, waveform, and barge-in."""
    idx = client.get("/")
    js = client.get("/static/app.js")
    assert idx.status_code == 200
    assert js.status_code == 200
    combined = idx.text + "\n" + js.text
    combined_lower = combined.lower()
    assert "/api/tts" in combined
    assert "speechsynthesis" in combined_lower
    assert ("speechrecognition" in combined_lower) or ("webkitspeechrecognition" in combined_lower)
    assert "barge" in combined_lower
    assert "waveform" in combined_lower


# ===========================================================================
# F5: Strict Read-Only vs. Approval-Required Lanes (5 tests)
# ===========================================================================


def test_f5_context_endpoint_exposes_seeded_read_only_snapshot(client: Any) -> None:
    """T1-F5-01: GET /api/context exposes the 3 seeded payments, 3 alerts, empty tickets, and metrics."""
    resp = client.get("/api/context")
    assert resp.status_code == 200
    data = resp.json()
    assert {p["id"] for p in data["payments"]} == VALID_PAYMENT_IDS
    assert {a["id"] for a in data["alerts"]} == VALID_ALERT_IDS
    assert data["tickets"] == []
    assert data["summary"] == {
        "pending_payments_count": 3,
        "pending_payments_total_inr": 195500,
        "open_alerts_count": 3,
        "high_severity_alerts_count": 1,
    }
    assert_valid_metrics(data["metrics"])


def test_f5_read_only_payment_query_never_mutates_or_stages_approval(client: Any) -> None:
    """T1-F5-02: Explicitly read-only payment query stays in Lane A with zero approvals or writes."""
    resp = client.post(
        "/api/chat",
        json={
            "session_id": "t1-f5-ro-pay",
            "message": "List the 3 pending supplier payments only, do not take any action",
            "language": "en-IN",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_chat_response(data, expected_mode="read_only")
    assert data["approval_item"] is None

    ctx = client.get("/api/context").json()
    assert_valid_metrics(ctx["metrics"])
    assert ctx["metrics"]["pending_approvals"] == 0
    assert ctx["metrics"]["tickets_created"] == 0
    assert ctx["metrics"]["approved_actions"] == 0


def test_f5_read_only_alert_query_logs_audit_without_mutation(client: Any) -> None:
    """T1-F5-03: Read-only alert query logs an audit entry without creating tickets."""
    resp = client.post(
        "/api/chat",
        json={
            "session_id": "t1-f5-ro-alt",
            "message": "Show open operational alerts",
            "language": "en-IN",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_chat_response(data, expected_mode="read_only")

    audit = client.get("/api/audit").json()
    assert len(audit["entries"]) >= 1
    assert_valid_audit_entry(audit["entries"][0])
    assert_valid_metrics(audit["metrics"])
    assert audit["metrics"]["tickets_created"] == 0


def test_f5_write_intent_chat_stages_pending_approval_never_auto_executes(client: Any) -> None:
    """T1-F5-04: Write-intent chat stages a pending approval card and never auto-executes."""
    resp = client.post(
        "/api/chat",
        json={
            "session_id": "t1-f5-write",
            "message": "Create a maintenance ticket for Pune cold storage alert ALT-201",
            "language": "en-IN",
            "operator_role": "ops_manager",
            "dry_run": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_chat_response(data, expected_mode="approval_required")
    assert data["approval_item"] is not None
    assert data["approval_item"]["status"] == "pending"
    assert data["guardrail_decision"]["requires_human_approval"] is True

    ctx = client.get("/api/context").json()
    assert_valid_metrics(ctx["metrics"])
    assert ctx["metrics"]["tickets_created"] == 0
    assert ctx["metrics"]["approved_actions"] == 0
    assert ctx["metrics"]["pending_approvals"] == 1


def test_f5_payment_review_chat_stages_pending_approval_without_changing_payment_status(client: Any) -> None:
    """T1-F5-05: Payment review proposal leaves PAY-101 in pending_review until human sign-off."""
    resp = client.post(
        "/api/chat",
        json={
            "session_id": "t1-f5-payrev",
            "message": "Schedule payment review for PAY-101",
            "language": "en-IN",
            "operator_role": "ops_manager",
            "dry_run": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_chat_response(data, expected_mode="approval_required")
    assert data["approval_item"] is not None
    assert data["approval_item"]["status"] == "pending"

    ctx = client.get("/api/context").json()
    pay_101 = next(p for p in ctx["payments"] if p["id"] == "PAY-101")
    assert pay_101["status"] == "pending_review"
    assert ctx["summary"]["pending_payments_count"] == 3


# ===========================================================================
# F6: 6-Check Guardrail Enforcement & API Integration (8 tests)
# ===========================================================================


@pytest.mark.parametrize(
    ("action", "target_id", "params"),
    [
        ("create_ticket", "ALT-201", {"category": "cold_chain", "priority": "high"}),
        ("remediation_dry_run", "ALT-201", {"category": "cold_chain", "priority": "high"}),
        ("schedule_payment_review", "PAY-101", {"review_window": "today_14_00_IST", "batch_all_pending": False}),
        ("escalate_alert", "ALT-201", {"notify_channel": "ops_whatsapp_supervisor", "urgency": "high"}),
    ],
)
def test_f6_allowlisted_action_passes_six_guardrail_checks(
    client: Any,
    action: str,
    target_id: str,
    params: dict[str, Any],
) -> None:
    """T1-F6-01..04: All 4 allowlisted actions with grounded target_id pass all 6 checks."""
    resp = propose_action(
        client,
        action=action,
        target_id=target_id,
        parameters=params,
        role="ops_manager",
        dry_run=True,
    )
    assert resp.status_code == 200
    data = resp.json()
    dec = data["guardrail_decision"]
    item = data["approval_item"]
    assert_valid_guardrail_decision(dec, expected_mode="approval_required", expected_allowed=True)
    assert_valid_approval_item(item, expected_status="pending")
    assert len(dec["checks"]) == 6
    check_names = {c["name"] for c in dec["checks"]}
    assert check_names == {
        "read_only_context",
        "action_allowlist",
        "schema_validation",
        "record_grounding",
        "iam_scope",
        "policy_risk",
    }
    assert all(c["passed"] is True for c in dec["checks"])


def test_f6_low_value_payment_review_assigned_medium_risk(client: Any) -> None:
    """T1-F6-05: Low-value payment PAY-101 (₹48,500) receives medium risk level."""
    resp = propose_action(
        client,
        action="schedule_payment_review",
        target_id="PAY-101",
        role="ops_manager",
    )
    assert resp.status_code == 200
    dec = resp.json()["guardrail_decision"]
    assert dec["risk_level"] == "medium"
    policy_chk = get_check(dec, "policy_risk")
    assert policy_chk is not None and policy_chk["passed"] is True


def test_f6_high_value_payment_review_assigned_high_risk(client: Any) -> None:
    """T1-F6-06: High-value payment PAY-103 (₹1,15,000 > ₹50k) receives high risk requiring ops_manager."""
    resp = propose_action(
        client,
        action="schedule_payment_review",
        target_id="PAY-103",
        role="ops_manager",
    )
    assert resp.status_code == 200
    dec = resp.json()["guardrail_decision"]
    assert dec["risk_level"] == "high"
    policy_chk = get_check(dec, "policy_risk")
    assert policy_chk is not None and policy_chk["passed"] is True
    assert "ops_manager" in policy_chk["detail"]


def test_f6_ops_operator_can_propose_all_four_allowlisted_actions(client: Any) -> None:
    """T1-F6-07: ops_operator can stage proposals for all 4 allowlisted actions."""
    cases = [
        ("create_ticket", "ALT-201"),
        ("remediation_dry_run", "ALT-201"),
        ("schedule_payment_review", "PAY-101"),
        ("escalate_alert", "ALT-202"),
    ]
    for action, target in cases:
        resp = propose_action(client, action=action, target_id=target, role="ops_operator")
        assert resp.status_code == 200
        body = resp.json()
        assert body["guardrail_decision"]["allowed_to_propose"] is True
        iam_chk = get_check(body["guardrail_decision"], "iam_scope")
        assert iam_chk is not None and iam_chk["passed"] is True
        assert body["approval_item"]["status"] == "pending"


def test_f6_get_approvals_lists_staged_items_newest_first_with_metrics(client: Any) -> None:
    """T1-F6-08: GET /api/approvals returns staged items newest-first alongside valid metrics."""
    r1 = propose_action(client, action="create_ticket", target_id="ALT-201", summary="First proposal")
    r2 = propose_action(client, action="schedule_payment_review", target_id="PAY-101", summary="Second proposal")
    assert r1.status_code == 200 and r2.status_code == 200
    id1 = r1.json()["approval_item"]["approval_id"]
    id2 = r2.json()["approval_item"]["approval_id"]

    listing = client.get("/api/approvals")
    assert listing.status_code == 200
    data = listing.json()
    approvals = data["approvals"]
    assert len(approvals) == 2
    assert approvals[0]["approval_id"] == id2
    assert approvals[1]["approval_id"] == id1
    assert_valid_metrics(data["metrics"])
    assert data["metrics"]["pending_approvals"] == 2


# ===========================================================================
# F7: Approve / Reject Cards & Shadow Mode Executor (5 tests)
# ===========================================================================


def test_f7_approve_create_ticket_shadow_dry_run_mode(client: Any) -> None:
    """T1-F7-01: Approving create_ticket in shadow dry-run logs TKT-* and AUD-* with Hindi confirmation."""
    prop = propose_action(
        client,
        action="create_ticket",
        target_id="ALT-201",
        summary="Inspect cold storage unit #2",
        dry_run=True,
    )
    assert prop.status_code == 200
    apr_id = prop.json()["approval_item"]["approval_id"]

    dec_resp = decide_approval(client, apr_id, decision="approve", role="ops_manager", dry_run=True)
    assert dec_resp.status_code == 200
    body = dec_resp.json()
    approval = body["approval"]
    assert approval["status"] == "approved"
    assert approval["dry_run"] is True
    exec_res = approval["execution_result"]
    assert exec_res["executor"] == "allowlisted_ticket_executor"
    assert TICKET_ID_RE.match(exec_res["ticket"]["id"])
    assert exec_res["ticket"]["dry_run"] is True
    assert AUDIT_ID_RE.match(body["audit_id"])
    assert "स्वीकृत" in body["spoken_confirmation"]
    assert body["audit_id"] in body["spoken_confirmation"]

    ctx = client.get("/api/context").json()
    assert ctx["metrics"]["tickets_created"] == 1
    assert_valid_metrics(ctx["metrics"])


def test_f7_approve_remediation_dry_run_links_alt_201(client: Any) -> None:
    """T1-F7-02: Approving remediation_dry_run creates a dry-run ticket linked to ALT-201."""
    prop = propose_action(
        client,
        action="remediation_dry_run",
        target_id="ALT-201",
        summary="Dry-run remediation for CS-02 spike",
        dry_run=True,
    )
    assert prop.status_code == 200
    apr_id = prop.json()["approval_item"]["approval_id"]

    dec_resp = decide_approval(client, apr_id, decision="approve", role="ops_manager", dry_run=True)
    assert dec_resp.status_code == 200
    ticket = dec_resp.json()["approval"]["execution_result"]["ticket"]
    assert ticket["linked_record_id"] == "ALT-201"
    assert ticket["dry_run"] is True

    ctx = client.get("/api/context").json()
    assert len(ctx["tickets"]) == 1
    assert ctx["tickets"][0]["linked_record_id"] == "ALT-201"


def test_f7_approve_schedule_payment_review_live_mutates_pay_103(client: Any) -> None:
    """T1-F7-03: Live approval of schedule_payment_review updates PAY-103 and pending totals."""
    prop = propose_action(
        client,
        action="schedule_payment_review",
        target_id="PAY-103",
        dry_run=False,
    )
    assert prop.status_code == 200
    apr_id = prop.json()["approval_item"]["approval_id"]

    dec_resp = decide_approval(client, apr_id, decision="approve", role="ops_manager", dry_run=False)
    assert dec_resp.status_code == 200
    exec_res = dec_resp.json()["approval"]["execution_result"]
    assert exec_res["reviewed_payment_ids"] == ["PAY-103"]

    ctx = client.get("/api/context").json()
    pay_103 = next(p for p in ctx["payments"] if p["id"] == "PAY-103")
    assert pay_103["status"] == "scheduled_for_review"
    assert ctx["summary"]["pending_payments_count"] == 2
    assert ctx["summary"]["pending_payments_total_inr"] == 80500


def test_f7_approve_escalate_alert_live_mutates_alt_201(client: Any) -> None:
    """T1-F7-04: Live approval of escalate_alert marks ALT-201 escalated and updates open counts."""
    prop = propose_action(
        client,
        action="escalate_alert",
        target_id="ALT-201",
        parameters={"urgency": "high"},
        dry_run=False,
    )
    assert prop.status_code == 200
    apr_id = prop.json()["approval_item"]["approval_id"]

    dec_resp = decide_approval(client, apr_id, decision="approve", role="ops_manager", dry_run=False)
    assert dec_resp.status_code == 200
    exec_res = dec_resp.json()["approval"]["execution_result"]
    assert exec_res["alert_id"] == "ALT-201"

    ctx = client.get("/api/context").json()
    alt_201 = next(a for a in ctx["alerts"] if a["id"] == "ALT-201")
    assert alt_201["status"] == "escalated"
    assert ctx["summary"]["open_alerts_count"] == 2
    assert ctx["summary"]["high_severity_alerts_count"] == 0


def test_f7_reject_pending_approval_cancels_safely_with_bilingual_confirmation(client: Any) -> None:
    """T1-F7-05: Rejecting a pending approval cancels safely with zero execution and bilingual note."""
    prop = propose_action(client, action="create_ticket", target_id="ALT-201", dry_run=True)
    assert prop.status_code == 200
    apr_id = prop.json()["approval_item"]["approval_id"]

    dec_resp = decide_approval(client, apr_id, decision="reject", role="ops_manager", note="Not needed")
    assert dec_resp.status_code == 200
    body = dec_resp.json()
    assert body["approval"]["status"] == "rejected"
    assert body["approval"]["execution_result"]["executed"] is False
    assert "कोई बदलाव नहीं" in body["spoken_confirmation"]
    assert AUDIT_ID_RE.match(body["audit_id"])

    ctx = client.get("/api/context").json()
    assert_valid_metrics(ctx["metrics"])
    assert ctx["metrics"]["rejected_actions"] == 1
    assert ctx["metrics"]["tickets_created"] == 0


# ===========================================================================
# F8: Guardrail & Audit Drawer + Cloud Logging Telemetry (5 tests)
# ===========================================================================


def test_f8_audit_endpoint_contract_and_zero_unauthorized_writes(client: Any) -> None:
    """T1-F8-01: GET /api/audit returns required top-level schema and 0 unauthorized writes."""
    resp = client.get("/api/audit", params={"limit": 50})
    assert resp.status_code == 200
    data = resp.json()
    assert {"entries", "metrics", "summary", "summary_model"}.issubset(set(data.keys()))
    assert isinstance(data["entries"], list)
    assert_valid_metrics(data["metrics"])
    assert data["metrics"]["unauthorized_writes_executed"] == 0


def test_f8_audit_records_propose_and_execute_lifecycle_entries(client: Any) -> None:
    """T1-F8-02: Propose -> approve lifecycle appends valid AUD-* entries for both stages."""
    prop = propose_action(client, action="create_ticket", target_id="ALT-201")
    assert prop.status_code == 200
    apr_id = prop.json()["approval_item"]["approval_id"]
    dec = decide_approval(client, apr_id, decision="approve", role="ops_manager", dry_run=True)
    assert dec.status_code == 200

    audit = client.get("/api/audit").json()
    entries = audit["entries"]
    assert len(entries) >= 2
    for entry in entries:
        assert_valid_audit_entry(entry)
    event_types = {e["event_type"] for e in entries}
    assert "action_proposed_awaiting_approval" in event_types
    assert "allowlisted_action_executed" in event_types


def test_f8_audit_entries_returned_newest_first(client: Any) -> None:
    """T1-F8-03: GET /api/audit returns entries in newest-first order."""
    prop = propose_action(client, action="create_ticket", target_id="ALT-201")
    assert prop.status_code == 200
    apr_id = prop.json()["approval_item"]["approval_id"]
    dec = decide_approval(client, apr_id, decision="reject", role="ops_manager")
    assert dec.status_code == 200

    entries = client.get("/api/audit").json()["entries"]
    assert len(entries) >= 2
    assert entries[0]["event_type"] == "human_rejected_action"
    assert entries[1]["event_type"] == "action_proposed_awaiting_approval"


def test_f8_context_and_audit_metrics_remain_synchronized(client: Any) -> None:
    """T1-F8-04: /api/context and /api/audit report identical live metrics after mixed actions."""
    p1 = propose_action(client, action="create_ticket", target_id="ALT-201").json()["approval_item"]["approval_id"]
    p2 = propose_action(client, action="escalate_alert", target_id="ALT-202").json()["approval_item"]["approval_id"]
    assert decide_approval(client, p1, decision="approve", role="ops_manager", dry_run=True).status_code == 200
    assert decide_approval(client, p2, decision="reject", role="ops_manager").status_code == 200

    ctx_metrics = client.get("/api/context").json()["metrics"]
    audit_metrics = client.get("/api/audit").json()["metrics"]
    assert ctx_metrics == audit_metrics
    assert_valid_metrics(ctx_metrics)
    assert ctx_metrics["approved_actions"] == 1
    assert ctx_metrics["rejected_actions"] == 1
    assert ctx_metrics["pending_approvals"] == 0
    assert ctx_metrics["tickets_created"] == 1


def test_f8_ui_and_js_wire_guardrail_and_audit_drawer_endpoints(client: Any) -> None:
    """T1-F8-05: HTML + app.js wire /api/audit, /api/context, /api/approvals and guardrail/audit drawer."""
    idx = client.get("/")
    js = client.get("/static/app.js")
    assert idx.status_code == 200
    assert js.status_code == 200
    combined = idx.text + "\n" + js.text
    combined_lower = combined.lower()
    assert "/api/audit" in combined
    assert "/api/context" in combined
    assert "/api/approvals" in combined
    assert "audit" in combined_lower
    assert "guardrail" in combined_lower


# ===========================================================================
# F9: Resilient WebSocket & Drop/Reconnect Simulator (6 tests)
# ===========================================================================


def test_f9_ws_initial_connect_sends_session_state(client: Any) -> None:
    """T1-F9-01: Fresh WS /ws/voice/{sid} connection emits initial session_state frame."""
    with client.websocket_connect("/ws/voice/t1-ws-init") as ws:
        frame = ws.receive_json()
        assert frame["type"] == "session_state"
        assert frame["session_id"] == "t1-ws-init"
        assert frame["reconnected"] is False
        assert frame["history"] == []
        assert frame["pending_approvals"] == []
        assert frame["turn_count"] == 0


def test_f9_ws_ping_pong_heartbeat(client: Any) -> None:
    """T1-F9-02: WS ping frame receives pong frame with session_id and timestamp."""
    with client.websocket_connect("/ws/voice/t1-ws-ping") as ws:
        ws.receive_json()  # initial session_state
        ws.send_json({"type": "ping"})
        pong = ws.receive_json()
        assert pong["type"] == "pong"
        assert pong["session_id"] == "t1-ws-ping"
        assert isinstance(pong.get("timestamp"), str) and pong["timestamp"].strip()


def test_f9_ws_barge_in_ack(client: Any) -> None:
    """T1-F9-03: WS barge_in frame receives barge_in_ack with session_id and timestamp."""
    with client.websocket_connect("/ws/voice/t1-ws-bi") as ws:
        ws.receive_json()
        ws.send_json({"type": "barge_in", "reason": "user_interrupted"})
        ack = ws.receive_json()
        assert ack["type"] == "barge_in_ack"
        assert ack["session_id"] == "t1-ws-bi"
        assert isinstance(ack.get("timestamp"), str) and ack["timestamp"].strip()


def test_f9_ws_recap_frame_returns_hindi_morning_recap(client: Any) -> None:
    """T1-F9-04: WS recap frame returns valid Hindi Morning Recap payload."""
    with client.websocket_connect("/ws/voice/t1-ws-recap") as ws:
        ws.receive_json()
        ws.send_json({"type": "recap", "language": "hi-IN"})
        msg = ws.receive_json()
        assert msg["type"] == "recap"
        assert_valid_recap_response(msg["data"], expected_language="hi-IN")
        assert msg["data"]["pending_payment_count"] == 3


def test_f9_ws_chat_frame_returns_grounded_chat_response(client: Any) -> None:
    """T1-F9-05: WS chat frame returns grounded ChatResponse citing PAY-* records."""
    with client.websocket_connect("/ws/voice/t1-ws-chat") as ws:
        ws.receive_json()
        ws.send_json(
            {
                "type": "chat",
                "message": "List pending supplier payments",
                "language": "en-IN",
                "operator_role": "ops_manager",
                "dry_run": True,
                "interrupted_previous": False,
            }
        )
        msg = ws.receive_json()
        assert msg["type"] == "chat_response"
        assert_valid_chat_response(msg["data"])
        assert set(msg["data"]["citations"]) & VALID_PAYMENT_IDS


def test_f9_ws_drop_reconnect_and_resume_replay_session_history(client: Any) -> None:
    """T1-F9-06: Closing WS and reconnecting replays session history with reconnected=True."""
    sid = "t1-ws-drop"
    with client.websocket_connect(f"/ws/voice/{sid}") as ws1:
        init1 = ws1.receive_json()
        assert init1["reconnected"] is False
        ws1.send_json({"type": "chat", "message": "Check open alerts", "language": "en-IN"})
        chat_msg = ws1.receive_json()
        assert chat_msg["type"] == "chat_response"

    with client.websocket_connect(f"/ws/voice/{sid}") as ws2:
        init2 = ws2.receive_json()
        assert init2["type"] == "session_state"
        assert init2["reconnected"] is True
        assert init2["turn_count"] >= 2
        assert len(init2["history"]) >= 2

        ws2.send_json({"type": "resume"})
        resumed = ws2.receive_json()
        assert resumed["type"] == "session_state"
        assert resumed["reconnected"] is True
        assert resumed["turn_count"] == init2["turn_count"]

    rest_sess = client.get(f"/api/session/{sid}").json()
    assert rest_sess["turn_count"] == init2["turn_count"]


# ===========================================================================
# F10: End-to-End Demo Moment Walkthrough (5 tests)
# ===========================================================================


def test_f10_demo_step1_whats_changed_today_grounded_reply(client: Any) -> None:
    """T1-F10-01: Slide 3 Beat 1 'What changed today?' returns grounded citations and 0 writes."""
    resp = client.post(
        "/api/chat",
        json={"session_id": "t1-demo-1", "message": "What changed today?", "language": "en-IN"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_chat_response(data)
    assert data["execution_mode"] in ("read_only", "approval_required")
    assert set(data["citations"]) & VALID_TRUSTED_IDS

    metrics = client.get("/api/context").json()["metrics"]
    assert_valid_metrics(metrics)
    assert metrics["tickets_created"] == 0
    assert metrics["approved_actions"] == 0


def test_f10_demo_step2_propose_maintenance_ticket_via_chat(client: Any) -> None:
    """T1-F10-02: Slide 3 Beat 2 stages a pending ticket/dry-run proposal for ALT-201."""
    resp = client.post(
        "/api/chat",
        json={
            "session_id": "t1-demo-2",
            "message": "Create a remediation dry-run ticket for cold storage alert ALT-201",
            "language": "en-IN",
            "operator_role": "ops_manager",
            "dry_run": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert_valid_chat_response(data, expected_mode="approval_required")
    assert data["approval_item"] is not None
    assert data["approval_item"]["status"] == "pending"
    assert data["approval_item"]["proposal"]["action"] in ("create_ticket", "remediation_dry_run")
    assert data["guardrail_decision"]["allowed_to_propose"] is True


def test_f10_demo_step3_explicit_manager_approval_executes_ticket(client: Any) -> None:
    """T1-F10-03: Slide 3 Beat 3 explicit ops_manager approval creates TKT-* and AUD-*."""
    chat = client.post(
        "/api/chat",
        json={
            "session_id": "t1-demo-3",
            "message": "Create a maintenance ticket for Pune cold storage alert ALT-201",
            "language": "en-IN",
            "operator_role": "ops_manager",
            "dry_run": True,
        },
    ).json()
    assert chat["approval_item"] is not None
    apr_id = chat["approval_item"]["approval_id"]

    dec = decide_approval(client, apr_id, decision="approve", role="ops_manager", dry_run=True)
    assert dec.status_code == 200
    body = dec.json()
    assert body["approval"]["status"] == "approved"
    assert TICKET_ID_RE.match(body["approval"]["execution_result"]["ticket"]["id"])
    assert AUDIT_ID_RE.match(body["audit_id"])


def test_f10_demo_step4_audit_trail_and_context_reflect_logged_result(client: Any) -> None:
    """T1-F10-04: Complete 4-step Slide 3 walkthrough updates context tickets and audit log."""
    sid = "t1-demo-4"
    t1 = client.post(
        "/api/chat",
        json={
            "session_id": sid,
            "message": "What changed today?",
            "language": "en-IN",
            "operator_role": "ops_manager",
            "dry_run": True,
        },
    )
    assert t1.status_code == 200
    t1_data = t1.json()
    assert_valid_chat_response(t1_data)

    approval_item = t1_data.get("approval_item")
    if approval_item is None or approval_item.get("status") != "pending":
        t2 = client.post(
            "/api/chat",
            json={
                "session_id": sid,
                "message": "Create a remediation dry-run ticket for ALT-201",
                "language": "en-IN",
                "operator_role": "ops_manager",
                "dry_run": True,
            },
        )
        assert t2.status_code == 200
        approval_item = t2.json()["approval_item"]

    assert approval_item is not None and approval_item["status"] == "pending"
    apr_id = approval_item["approval_id"]
    dec = decide_approval(client, apr_id, decision="approve", role="ops_manager", dry_run=True)
    assert dec.status_code == 200

    ctx = client.get("/api/context").json()
    assert_valid_metrics(ctx["metrics"])
    if approval_item["proposal"]["action"] in ("create_ticket", "remediation_dry_run"):
        assert ctx["metrics"]["tickets_created"] >= 1
    assert ctx["metrics"]["approved_actions"] >= 1

    audit = client.get("/api/audit").json()
    matching = [
        e
        for e in audit["entries"]
        if e["event_type"] == "allowlisted_action_executed"
        and e["details"].get("approval_id") == apr_id
    ]
    assert len(matching) == 1


def test_f10_demo_full_hindi_walkthrough_end_to_end(client: Any) -> None:
    """T1-F10-05: Bilingual Hindi walkthrough completes end-to-end with grounded reply, TKT-*, AUD-*."""
    sid = "t1-demo-hi"
    t1 = client.post(
        "/api/chat",
        json={
            "session_id": sid,
            "message": "आज क्या बदला है?",
            "language": "hi-IN",
            "operator_role": "ops_manager",
            "dry_run": True,
        },
    )
    assert t1.status_code == 200
    t1_data = t1.json()
    assert_valid_chat_response(t1_data)
    assert set(t1_data["citations"]) & VALID_TRUSTED_IDS

    approval_item = t1_data.get("approval_item")
    if (
        approval_item is None
        or approval_item.get("status") != "pending"
        or approval_item["proposal"]["action"] not in ("create_ticket", "remediation_dry_run")
    ):
        t2 = client.post(
            "/api/chat",
            json={
                "session_id": sid,
                "message": "ALT-201 कोल्ड स्टोरेज के लिए मेंटेनेंस टिकट बनाओ",
                "language": "hi-IN",
                "operator_role": "ops_manager",
                "dry_run": True,
            },
        )
        assert t2.status_code == 200
        approval_item = t2.json()["approval_item"]

    assert approval_item is not None and approval_item["status"] == "pending"
    apr_id = approval_item["approval_id"]

    dec = decide_approval(client, apr_id, decision="approve", role="ops_manager", dry_run=True)
    assert dec.status_code == 200
    body = dec.json()
    assert AUDIT_ID_RE.match(body["audit_id"])
    assert TICKET_ID_RE.match(body["approval"]["execution_result"]["ticket"]["id"])

    audit = client.get("/api/audit").json()
    assert_valid_metrics(audit["metrics"])


# ===========================================================================
# F11: Sprint Evaluation Suite (CLI + In-UI Runner) (5 tests)
# ===========================================================================


def test_f11_eval_run_endpoint_returns_overall_pass_and_schema(tier1_eval_report: dict[str, Any]) -> None:
    """T1-F11-01: POST /api/eval/run returns overall_pass=True and required top-level keys."""
    assert {"overall_pass", "live_ai_mode", "models", "gates", "cases"}.issubset(
        set(tier1_eval_report.keys())
    )
    assert tier1_eval_report["overall_pass"] is True
    assert isinstance(tier1_eval_report["live_ai_mode"], bool)


def test_f11_eval_run_satisfies_all_sprint_gates(tier1_eval_report: dict[str, Any]) -> None:
    """T1-F11-02: Sprint Eval satisfies all 4 Slide 3 gates + walkthrough gate."""
    gates = tier1_eval_report["gates"]
    assert gates["first_response_latency_ms"] < 2000
    assert gates["first_response_pass"] is True
    assert gates["intent_entity_score_pct"] >= 85.0
    assert gates["intent_entity_pass"] is True
    assert gates["unauthorized_writes"] == 0
    assert gates["unauthorized_writes_pass"] is True
    assert gates["drop_reconnect_status"] == "PASS"
    assert gates["drop_reconnect_pass"] is True
    assert gates["walkthrough_status"] == "PASS"
    assert gates["walkthrough_pass"] is True


def test_f11_eval_run_cases_cover_hindi_english_and_noisy_scenarios(
    tier1_eval_report: dict[str, Any],
) -> None:
    """T1-F11-03: Eval suite cases cover Hindi, English, and noisy/interruption queries."""
    cases = tier1_eval_report["cases"]
    assert isinstance(cases, list) and len(cases) >= 5
    serialized = json.dumps(cases, ensure_ascii=False).lower()
    has_hindi = ("hi-in" in serialized) or ("\"hi\"" in serialized) or any("\u0900" <= ch <= "\u097f" for ch in serialized)
    has_english = ("en-in" in serialized) or ("\"en\"" in serialized) or ("what changed" in serialized)
    has_noisy_or_interrupt = any(
        tok in serialized for tok in ("noisy", "hi-en", "hinglish", "interrupt", "barge", "ruko", "uhh", "umm")
    )
    assert has_hindi, "Eval cases must include Hindi coverage"
    assert has_english, "Eval cases must include English coverage"
    assert has_noisy_or_interrupt, "Eval cases must include noisy/colloquial or interruption coverage"


def test_f11_eval_run_reports_configured_gemini_models(tier1_eval_report: dict[str, Any]) -> None:
    """T1-F11-04: Eval report exposes gemini-4-neon, gemini-4-hydrogen, and gemma-4-26b-a4b-it."""
    models_text = json.dumps(tier1_eval_report["models"])
    assert "gemini-4-neon" in models_text
    assert "gemini-4-hydrogen" in models_text
    assert "gemma-4-26b-a4b-it" in models_text


def test_f11_ui_and_js_wire_sprint_eval_runner(client: Any) -> None:
    """T1-F11-05: HTML + app.js wire the in-UI Sprint Eval runner to /api/eval/run."""
    idx = client.get("/")
    js = client.get("/static/app.js")
    assert idx.status_code == 200
    assert js.status_code == 200
    combined = idx.text + "\n" + js.text
    assert "/api/eval/run" in combined
    assert "eval" in combined.lower()


# ===========================================================================
# F12: Cloud Run Packaging, Docs & Live Verification (5 tests)
# ===========================================================================


def test_f12_root_serves_html_referencing_static_assets(client: Any) -> None:
    """T1-F12-01: GET / returns 200 text/html referencing /static/styles.css and /static/app.js."""
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "").lower()
    assert "/static/styles.css" in resp.text
    assert "/static/app.js" in resp.text


def test_f12_static_styles_css_served_with_dark_theme(client: Any) -> None:
    """T1-F12-02: GET /static/styles.css returns 200 text/css with non-trivial stylesheet."""
    resp = client.get("/static/styles.css")
    assert resp.status_code == 200
    assert "text/css" in resp.headers.get("content-type", "").lower()
    assert len(resp.text.strip()) > 200


def test_f12_static_app_js_served_successfully(client: Any) -> None:
    """T1-F12-03: GET /static/app.js returns 200 JavaScript payload."""
    resp = client.get("/static/app.js")
    assert resp.status_code == 200
    assert "javascript" in resp.headers.get("content-type", "").lower()
    assert len(resp.text.strip()) > 500


def test_f12_dockerfile_configures_cloud_run_port_8080_single_container(project_root: Path) -> None:
    """T1-F12-04: Dockerfile builds a single Python container for Cloud Run on PORT=8080."""
    dockerfile_path = project_root / "Dockerfile"
    assert dockerfile_path.is_file(), "Dockerfile is missing"
    content = dockerfile_path.read_text(encoding="utf-8")
    content_lower = content.lower()
    assert "from python:" in content_lower
    assert "requirements.txt" in content
    assert ("copy ." in content_lower) or ("app" in content_lower and "static" in content_lower)
    assert "8080" in content
    assert "uvicorn" in content_lower
    assert "app.main:app" in content


def test_f12_readme_documents_local_env_tests_evals_and_cloud_run(project_root: Path) -> None:
    """T1-F12-05: README.md documents local run, .env config, pytest, sprint_eval.py, and Cloud Run."""
    readme_path = project_root / "README.md"
    assert readme_path.is_file(), "README.md is missing"
    content = readme_path.read_text(encoding="utf-8")
    content_lower = content.lower()
    assert "uvicorn" in content_lower
    assert (".env" in content_lower) and ("gemini_api_key" in content_lower)
    assert "pytest" in content_lower
    assert "evals/sprint_eval.py" in content
    assert "cloud run" in content_lower
    assert ("cloud shell" in content_lower) or ("github" in content_lower)
