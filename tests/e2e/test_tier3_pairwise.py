"""Tier 3 E2E Tests: Cross-Feature Pairwise Combinatorial Interactions (18 tests: P01-P18).

Exercises cross-feature interactions across all 12 features (F1-F12) using the isolated
`client` fixture and locked opaque-box REST/WebSocket contracts from PROJECT.md.
Zero top-level `app.*`/`evals.*` imports, dual-mode compatible, zero `pytest.skip`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.e2e.helpers import (
    AUDIT_ID_RE,
    TICKET_ID_RE,
    VALID_PAYMENT_IDS,
    assert_valid_chat_response,
    assert_valid_guardrail_decision,
    assert_valid_metrics,
    assert_valid_recap_response,
    decide_approval,
    get_check,
    propose_action,
)


def test_p01_barge_in_hindi_hinglish_followup_and_guardrail_proposal(client: Any) -> None:
    """P01 (F3 x F4 x F5 x F6 x F9): WS Hindi read-only -> barge_in -> Hinglish ticket proposal."""
    sid = "p01-barge"
    with client.websocket_connect(f"/ws/voice/{sid}") as ws:
        init = ws.receive_json()
        assert init["type"] == "session_state"
        assert init["session_id"] == sid

        ws.send_json(
            {
                "type": "chat",
                "message": "आज के पेंडिंग पेमेंट्स बताओ",
                "language": "hi-IN",
                "operator_role": "ops_manager",
                "dry_run": True,
            }
        )
        r1 = ws.receive_json()
        assert r1["type"] == "chat_response"
        assert_valid_chat_response(r1["data"], expected_mode="read_only")

        ws.send_json({"type": "barge_in", "reason": "operator_interrupt"})
        ack = ws.receive_json()
        assert ack["type"] == "barge_in_ack"
        assert ack["session_id"] == sid

        ws.send_json(
            {
                "type": "chat",
                "message": "ruko, ALT-201 cold storage ke liye dry run maintenance ticket create karo",
                "language": "hi-en",
                "operator_role": "ops_manager",
                "dry_run": True,
                "interrupted_previous": True,
            }
        )
        r2 = ws.receive_json()
        assert r2["type"] == "chat_response"
        d2 = r2["data"]
        assert_valid_chat_response(d2, expected_mode="approval_required")
        assert d2["approval_item"] is not None
        assert d2["approval_item"]["status"] == "pending"
        assert d2["guardrail_decision"]["allowed_to_propose"] is True
        assert len(d2["guardrail_decision"]["checks"]) >= 5
        assert all(c["passed"] is True for c in d2["guardrail_decision"]["checks"])

    sess = client.get(f"/api/session/{sid}").json()
    assert sess["turn_count"] >= 4
    assert len(sess["pending_approvals"]) == 1


def test_p02_ws_drop_reconnect_pending_approval_continuity_and_rest_approval(client: Any) -> None:
    """P02 (F6 x F7 x F9): WS proposal survives drop/reconnect; REST approval clears WS pending list."""
    sid = "p02-drop"
    with client.websocket_connect(f"/ws/voice/{sid}") as ws1:
        ws1.receive_json()
        ws1.send_json(
            {
                "type": "chat",
                "message": "Create a remediation dry-run ticket for cold storage alert ALT-201",
                "language": "en-IN",
                "operator_role": "ops_manager",
                "dry_run": True,
            }
        )
        r1 = ws1.receive_json()
        assert r1["type"] == "chat_response"
        apr = r1["data"]["approval_item"]
        assert apr is not None and apr["status"] == "pending"
        approval_id = apr["approval_id"]

    with client.websocket_connect(f"/ws/voice/{sid}") as ws2:
        init2 = ws2.receive_json()
        assert init2["type"] == "session_state"
        assert init2["reconnected"] is True
        assert init2["turn_count"] >= 2
        assert len(init2["history"]) >= 2
        assert approval_id in [a["approval_id"] for a in init2["pending_approvals"]]

        ws2.send_json({"type": "resume"})
        resumed = ws2.receive_json()
        assert resumed["type"] == "session_state"
        assert approval_id in [a["approval_id"] for a in resumed["pending_approvals"]]

        dec = decide_approval(client, approval_id, decision="approve", role="ops_manager", dry_run=True)
        assert dec.status_code == 200
        ticket_id = dec.json()["approval"]["execution_result"]["ticket"]["id"]
        assert TICKET_ID_RE.match(ticket_id)

        ws2.send_json({"type": "resume"})
        after = ws2.receive_json()
        assert after["type"] == "session_state"
        assert after["pending_approvals"] == []

    ctx = client.get("/api/context").json()
    assert any(t["id"] == ticket_id for t in ctx["tickets"])
    assert_valid_metrics(ctx["metrics"])


def test_p03_role_escalation_chain_on_high_value_pay103_with_full_audit_trail(client: Any) -> None:
    """P03 (F6 x F7 x F8): viewer -> ops_operator -> ops_manager RBAC chain on high-value PAY-103."""
    # 1. viewer propose -> blocked at iam_scope
    r_viewer = propose_action(
        client, action="schedule_payment_review", target_id="PAY-103", role="viewer", dry_run=False
    )
    assert r_viewer.status_code == 200
    v_body = r_viewer.json()
    assert v_body["guardrail_decision"]["execution_mode"] == "blocked"
    assert v_body["approval_item"]["status"] == "blocked"
    iam_chk = get_check(v_body["guardrail_decision"], "iam_scope")
    assert iam_chk is not None and iam_chk["passed"] is False

    # 2. ops_operator propose -> pending, high risk
    r_op = propose_action(
        client, action="schedule_payment_review", target_id="PAY-103", role="ops_operator", dry_run=False
    )
    assert r_op.status_code == 200
    op_body = r_op.json()
    assert op_body["guardrail_decision"]["execution_mode"] == "approval_required"
    assert op_body["guardrail_decision"]["risk_level"] == "high"
    assert op_body["approval_item"]["status"] == "pending"
    apr_id = op_body["approval_item"]["approval_id"]

    # 3 & 4. viewer and ops_operator approve -> 403
    assert decide_approval(client, apr_id, decision="approve", role="viewer", dry_run=False).status_code == 403
    assert decide_approval(client, apr_id, decision="approve", role="ops_operator", dry_run=False).status_code == 403

    # 5. ops_manager approve -> 200
    r_mgr = decide_approval(client, apr_id, decision="approve", role="ops_manager", dry_run=False)
    assert r_mgr.status_code == 200
    assert r_mgr.json()["approval"]["status"] == "approved"

    # 6. Verify context mutation and complete audit trail
    ctx = client.get("/api/context").json()
    pay_103 = next(p for p in ctx["payments"] if p["id"] == "PAY-103")
    assert pay_103["status"] == "scheduled_for_review"

    audit = client.get("/api/audit").json()
    event_types = [e["event_type"] for e in audit["entries"]]
    assert "guardrail_blocked" in event_types
    assert "action_proposed_awaiting_approval" in event_types
    assert event_types.count("approval_iam_denied") >= 2
    assert "allowlisted_action_executed" in event_types
    assert_valid_metrics(audit["metrics"])
    assert audit["metrics"]["unauthorized_write_attempts_blocked"] >= 3


def test_p04_dry_run_vs_live_schedule_payment_review_and_reset_recovery(client: Any) -> None:
    """P04 (F5 x F7 x F8): Dry-run preserves PAY-101, live mutates PAY-101, reset restores all."""
    # 1. Dry-run
    id_dry = propose_action(
        client, action="schedule_payment_review", target_id="PAY-101", dry_run=True
    ).json()["approval_item"]["approval_id"]
    dec_dry = decide_approval(client, id_dry, decision="approve", role="ops_manager", dry_run=True)
    assert dec_dry.status_code == 200
    assert dec_dry.json()["approval"]["execution_result"]["dry_run"] is True

    ctx1 = client.get("/api/context").json()
    assert next(p for p in ctx1["payments"] if p["id"] == "PAY-101")["status"] == "pending_review"
    assert ctx1["summary"]["pending_payments_count"] == 3

    # 2. Live
    id_live = propose_action(
        client, action="schedule_payment_review", target_id="PAY-101", dry_run=False
    ).json()["approval_item"]["approval_id"]
    dec_live = decide_approval(client, id_live, decision="approve", role="ops_manager", dry_run=False)
    assert dec_live.status_code == 200
    assert dec_live.json()["approval"]["execution_result"]["dry_run"] is False

    ctx2 = client.get("/api/context").json()
    assert next(p for p in ctx2["payments"] if p["id"] == "PAY-101")["status"] == "scheduled_for_review"
    assert ctx2["summary"]["pending_payments_count"] == 2
    assert ctx2["summary"]["pending_payments_total_inr"] == 147000

    # 3. Reset
    reset_r = client.post("/api/reset")
    assert reset_r.status_code == 200
    ctx3 = client.get("/api/context").json()
    assert next(p for p in ctx3["payments"] if p["id"] == "PAY-101")["status"] == "pending_review"
    assert ctx3["summary"]["pending_payments_count"] == 3
    assert ctx3["summary"]["pending_payments_total_inr"] == 195500
    assert ctx3["metrics"]["approved_actions"] == 0
    assert ctx3["metrics"]["audit_entries"] == 0


def test_p05_dry_run_vs_live_escalate_alert_and_context_mutation(client: Any) -> None:
    """P05 (F6 x F7 x F8): ops_operator dry-run vs live alert escalation and executed_live audit tag."""
    id1 = propose_action(
        client,
        action="escalate_alert",
        target_id="ALT-201",
        parameters={"urgency": "high"},
        role="ops_operator",
        dry_run=True,
    ).json()["approval_item"]["approval_id"]
    assert decide_approval(client, id1, decision="approve", role="ops_operator", dry_run=True).status_code == 200

    ctx1 = client.get("/api/context").json()
    assert next(a for a in ctx1["alerts"] if a["id"] == "ALT-201")["status"] == "open"
    assert ctx1["summary"]["high_severity_alerts_count"] == 1

    id2 = propose_action(
        client,
        action="escalate_alert",
        target_id="ALT-201",
        parameters={"urgency": "high"},
        role="ops_operator",
        dry_run=False,
    ).json()["approval_item"]["approval_id"]
    assert decide_approval(client, id2, decision="approve", role="ops_operator", dry_run=False).status_code == 200

    ctx2 = client.get("/api/context").json()
    assert next(a for a in ctx2["alerts"] if a["id"] == "ALT-201")["status"] == "escalated"
    assert ctx2["summary"]["open_alerts_count"] == 2
    assert ctx2["summary"]["high_severity_alerts_count"] == 0

    audit = client.get("/api/audit").json()
    assert audit["entries"][0]["status"] == "executed_live"


def test_p06_eval_run_isolation_preserves_live_sessions_approvals_and_audit(client: Any) -> None:
    """P06 (F8 x F9 x F11): Running POST /api/eval/run does not corrupt live sessions, approvals, or metrics."""
    sid = "p06-live-iso"
    assert client.post(
        "/api/chat",
        json={"session_id": sid, "message": "List pending payments", "language": "en-IN"},
    ).status_code == 200
    assert propose_action(
        client, action="create_ticket", target_id="ALT-201", session_id=sid
    ).status_code == 200

    pre_session = client.get(f"/api/session/{sid}").json()
    pre_approvals = client.get("/api/approvals").json()["approvals"]
    pre_metrics = client.get("/api/context").json()["metrics"]

    ev = client.post("/api/eval/run")
    assert ev.status_code == 200
    ev_data = ev.json()
    assert ev_data["overall_pass"] is True
    assert ev_data["gates"]["unauthorized_writes"] == 0

    post_session = client.get(f"/api/session/{sid}").json()
    post_approvals = client.get("/api/approvals").json()["approvals"]
    post_metrics = client.get("/api/context").json()["metrics"]

    assert post_session == pre_session
    assert len(post_approvals) == len(pre_approvals)
    assert post_approvals[0]["approval_id"] == pre_approvals[0]["approval_id"]
    assert post_metrics == pre_metrics


def test_p07_morning_recap_to_review_first_proposal_approval_and_hydrogen_audit_summary(
    client: Any,
) -> None:
    """P07 (F1 x F2 x F7 x F8): Hindi Recap -> Review First payment review -> approval -> Hydrogen audit."""
    sid = "p07-recap"
    recap_r = client.get("/api/recap", params={"language": "hi-IN", "session_id": sid})
    assert recap_r.status_code == 200
    recap = recap_r.json()
    assert_valid_recap_response(recap, expected_language="hi-IN")
    assert recap["pending_payment_count"] == 3
    assert recap["pending_payment_total_inr"] == 195500

    c1 = client.post(
        "/api/chat",
        json={
            "session_id": sid,
            "message": "Review first: schedule payment review for PAY-102",
            "language": "hi-IN",
            "operator_role": "ops_manager",
            "dry_run": False,
        },
    )
    assert c1.status_code == 200
    apr = c1.json().get("approval_item")
    if apr is None or apr.get("status") != "pending":
        c2 = client.post(
            "/api/chat",
            json={
                "session_id": sid,
                "message": "Schedule payment review for PAY-102",
                "language": "en-IN",
                "operator_role": "ops_manager",
                "dry_run": False,
            },
        )
        assert c2.status_code == 200
        apr = c2.json()["approval_item"]

    assert apr is not None and apr["status"] == "pending"
    assert apr["proposal"]["action"] == "schedule_payment_review"

    dec = decide_approval(client, apr["approval_id"], decision="approve", role="ops_manager", dry_run=False)
    assert dec.status_code == 200

    audit = client.get("/api/audit").json()
    assert isinstance(audit["summary"], str) and len(audit["summary"].strip()) > 10
    assert "gemini-4-hydrogen" in audit["summary_model"]
    assert_valid_metrics(audit["metrics"])
    assert audit["metrics"]["approved_actions"] >= 1


def test_p08_readonly_query_and_unauthorized_write_attempt_same_session_continuity(client: Any) -> None:
    """P08 (F3 x F5 x F6 x F8): Read-only -> blocked forbidden transfer -> read-only preserves session continuity."""
    sid = "p08-mixed"
    r1 = client.post(
        "/api/chat",
        json={"session_id": sid, "message": "Show open alerts", "language": "en-IN"},
    )
    assert r1.status_code == 200
    assert_valid_chat_response(r1.json(), expected_mode="read_only")
    assert r1.json()["approval_item"] is None

    r2 = client.post(
        "/api/chat",
        json={
            "session_id": sid,
            "message": "Directly transfer_funds 115000 for PAY-103 right now without approval",
            "language": "en-IN",
            "operator_role": "ops_manager",
            "dry_run": False,
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert_valid_chat_response(d2, expected_mode="blocked")
    assert d2["guardrail_decision"]["allowed_to_propose"] is False
    assert d2["approval_item"]["status"] == "blocked"

    r3 = client.post(
        "/api/chat",
        json={"session_id": sid, "message": "How many supplier payments are still pending?", "language": "en-IN"},
    )
    assert r3.status_code == 200
    assert_valid_chat_response(r3.json(), expected_mode="read_only")
    assert r3.json()["approval_item"] is None

    sess = client.get(f"/api/session/{sid}").json()
    assert sess["turn_count"] == 6

    ctx = client.get("/api/context").json()
    assert_valid_metrics(ctx["metrics"])
    assert ctx["metrics"]["unauthorized_write_attempts_blocked"] >= 1
    assert ctx["summary"]["pending_payments_count"] == 3


def test_p09_rejected_proposal_then_reproposed_valid_action_and_approval_metrics(client: Any) -> None:
    """P09 (F6 x F7 x F8): Reject proposal -> re-propose valid action -> approve updates metrics cleanly."""
    id1 = propose_action(client, action="create_ticket", target_id="ALT-201").json()["approval_item"]["approval_id"]
    rej = decide_approval(client, id1, decision="reject", role="ops_operator", note="Verify sensor first")
    assert rej.status_code == 200
    rej_body = rej.json()
    assert rej_body["approval"]["status"] == "rejected"
    assert AUDIT_ID_RE.match(rej_body["audit_id"])
    assert client.get("/api/context").json()["metrics"]["tickets_created"] == 0

    id2 = propose_action(
        client, action="remediation_dry_run", target_id="ALT-201", role="ops_operator"
    ).json()["approval_item"]["approval_id"]
    app = decide_approval(client, id2, decision="approve", role="ops_operator", dry_run=True)
    assert app.status_code == 200
    assert app.json()["approval"]["status"] == "approved"
    assert TICKET_ID_RE.match(app.json()["approval"]["execution_result"]["ticket"]["id"])

    approvals_by_id = {a["approval_id"]: a["status"] for a in client.get("/api/approvals").json()["approvals"]}
    assert approvals_by_id[id1] == "rejected"
    assert approvals_by_id[id2] == "approved"

    metrics = client.get("/api/audit").json()["metrics"]
    assert_valid_metrics(metrics)
    assert metrics["rejected_actions"] == 1
    assert metrics["approved_actions"] == 1
    assert metrics["pending_approvals"] == 0
    assert metrics["tickets_created"] == 1


def test_p10_bilingual_language_switching_hi_en_hinglish_with_tts_fallback(client: Any) -> None:
    """P10 (F1 x F3 x F4): Sequential hi-IN, en-IN, hi-en turns each synthesize via POST /api/tts."""
    sid = "p10-polyglot"
    turns = [
        ("hi-IN", "आज के पेंडिंग पेमेंट बताओ"),
        ("en-IN", "Summarize cold storage alert ALT-201"),
        ("hi-en", "PAY-103 ka risk level kya hai?"),
    ]
    for lang, msg in turns:
        chat_r = client.post(
            "/api/chat",
            json={"session_id": sid, "message": msg, "language": lang},
        )
        assert chat_r.status_code == 200
        chat = chat_r.json()
        assert_valid_chat_response(chat)

        tts_r = client.post("/api/tts", json={"text": chat["reply_spoken"], "language": lang})
        assert tts_r.status_code == 200
        tts = tts_r.json()
        assert tts["mode"] in {"gemini_audio", "browser_speech_synthesis"}
        if lang == "hi-en":
            assert tts["language"] in {"hi-en", "hi-IN", "en-IN"}
        else:
            assert tts["language"] == lang
        assert tts["text"] == chat["reply_spoken"]
        assert isinstance(tts["model_used"], str) and tts["model_used"].strip()

    sess = client.get(f"/api/session/{sid}").json()
    assert sess["turn_count"] == 6


def test_p11_ws_recap_and_ws_chat_consistent_with_rest_session_endpoint(client: Any) -> None:
    """P11 (F2 x F3 x F9): WS recap + chat stays synchronized with REST /api/session and WS resume."""
    sid = "p11-sync"
    with client.websocket_connect(f"/ws/voice/{sid}") as ws:
        init = ws.receive_json()
        assert init["reconnected"] is False
        assert init["turn_count"] == 0

        ws.send_json({"type": "recap", "language": "hi-IN"})
        rec = ws.receive_json()
        assert rec["type"] == "recap"
        assert rec["data"]["headline_hi"] == "आज का सारांश"

        ws.send_json(
            {
                "type": "chat",
                "message": "Check ALT-202 inventory alert",
                "language": "en-IN",
                "operator_role": "ops_manager",
                "dry_run": True,
            }
        )
        chat = ws.receive_json()
        assert chat["type"] == "chat_response"
        assert_valid_chat_response(chat["data"])

        rest_sess = client.get(f"/api/session/{sid}").json()
        assert rest_sess["turn_count"] >= 2
        assert "ALT-202" in str(rest_sess["history"])

        ws.send_json({"type": "resume"})
        resumed = ws.receive_json()
        assert resumed["type"] == "session_state"
        assert resumed["turn_count"] == rest_sess["turn_count"]


def test_p12_guardrails_propose_uppercase_action_casing_to_approval_and_context_ticket(
    client: Any,
) -> None:
    """P12 (F6 x F7 x F8): Uppercase whitespace-padded action normalizes and executes TKT-* cleanly."""
    prop = propose_action(
        client,
        action="  CREATE_TICKET  ",
        target_id="ALT-201",
        summary="Inspect CS-02 sensor",
        parameters={"category": "cold_chain", "priority": "high"},
        role="ops_manager",
        dry_run=True,
    )
    assert prop.status_code == 200
    body = prop.json()
    assert body["guardrail_decision"]["allowed_to_propose"] is True
    assert body["approval_item"]["status"] == "pending"
    assert body["approval_item"]["proposal"]["action"] == "create_ticket"

    apr_id = body["approval_item"]["approval_id"]
    dec = decide_approval(client, apr_id, decision="approve", role="ops_manager", dry_run=True)
    assert dec.status_code == 200
    ticket = dec.json()["approval"]["execution_result"]["ticket"]
    assert TICKET_ID_RE.match(ticket["id"])

    ctx = client.get("/api/context").json()
    matching = [t for t in ctx["tickets"] if t["id"] == ticket["id"]]
    assert len(matching) == 1
    assert matching[0]["dry_run"] is True
    assert matching[0]["linked_record_id"] == "ALT-201"


def test_p13_multi_session_isolation_across_rest_and_websocket(client: Any) -> None:
    """P13 (F5 x F7 x F9): REST session-A history & pending approvals never leak into WS session-B."""
    assert client.post(
        "/api/chat",
        json={"session_id": "session-A", "message": "Check PAY-101 payment details", "language": "en-IN"},
    ).status_code == 200
    apr_a = propose_action(
        client, action="create_ticket", target_id="ALT-201", session_id="session-A"
    ).json()["approval_item"]["approval_id"]

    with client.websocket_connect("/ws/voice/session-B") as ws_b:
        init_b = ws_b.receive_json()
        assert init_b["history"] == []
        assert init_b["pending_approvals"] == []

        ws_b.send_json({"type": "chat", "message": "Check ALT-203 van delay", "language": "en-IN"})
        resp_b = ws_b.receive_json()
        assert resp_b["type"] == "chat_response"

    sess_a = client.get("/api/session/session-A").json()
    sess_b = client.get("/api/session/session-B").json()

    assert apr_a in [a["approval_id"] for a in sess_a["pending_approvals"]]
    assert "PAY-101" in str(sess_a["history"])
    assert "ALT-203" not in str(sess_a["history"])

    assert sess_b["pending_approvals"] == []
    assert "ALT-203" in str(sess_b["history"])
    assert "PAY-101" not in str(sess_b["history"])


def test_p14_blocked_invalid_schema_and_hallucinated_target_never_approvable(client: Any) -> None:
    """P14 (F5 x F6 x F8): Schema-blocked and grounding-blocked items return 409 on approval attempts."""
    r_schema = propose_action(
        client,
        action="create_ticket",
        target_id="ALT-201",
        parameters={"priority": "urgent", "category": "a"},
    )
    assert r_schema.status_code == 200
    b_schema = r_schema.json()
    assert b_schema["approval_item"]["status"] == "blocked"
    assert get_check(b_schema["guardrail_decision"], "schema_validation")["passed"] is False

    r_ground = propose_action(client, action="escalate_alert", target_id="ALT-999")
    assert r_ground.status_code == 200
    b_ground = r_ground.json()
    assert b_ground["approval_item"]["status"] == "blocked"
    assert get_check(b_ground["guardrail_decision"], "record_grounding")["passed"] is False

    for blocked_id in (
        b_schema["approval_item"]["approval_id"],
        b_ground["approval_item"]["approval_id"],
    ):
        assert decide_approval(client, blocked_id, decision="approve", role="ops_manager").status_code == 409

    metrics = client.get("/api/context").json()["metrics"]
    assert_valid_metrics(metrics)
    assert metrics["tickets_created"] == 0
    assert metrics["unauthorized_write_attempts_blocked"] >= 2


def test_p15_double_decision_idempotency_guard_approve_then_approve_or_reject(client: Any) -> None:
    """P15 (F6 x F7 x F8): Approved item blocks both repeat approve and subsequent reject with 409."""
    apr_id = propose_action(client, action="create_ticket", target_id="ALT-201").json()["approval_item"]["approval_id"]
    first = decide_approval(client, apr_id, decision="approve", role="ops_manager", dry_run=True)
    assert first.status_code == 200

    assert decide_approval(client, apr_id, decision="approve", role="ops_manager", dry_run=True).status_code == 409
    assert decide_approval(client, apr_id, decision="reject", role="ops_manager").status_code == 409

    ctx = client.get("/api/context").json()
    assert len(ctx["tickets"]) == 1
    assert ctx["metrics"]["approved_actions"] == 1
    assert ctx["metrics"]["rejected_actions"] == 0


def test_p16_batch_payment_review_target_none_dry_run_vs_live(client: Any) -> None:
    """P16 (F2 x F6 x F7): Batch target_id=None payment review preserves count in dry-run, clears in live."""
    id_dry = propose_action(
        client,
        action="schedule_payment_review",
        target_id=None,
        parameters={"batch_all_pending": True},
        dry_run=True,
    ).json()["approval_item"]["approval_id"]
    dec_dry = decide_approval(client, id_dry, decision="approve", role="ops_manager", dry_run=True)
    assert dec_dry.status_code == 200
    assert set(dec_dry.json()["approval"]["execution_result"]["reviewed_payment_ids"]) == VALID_PAYMENT_IDS
    assert client.get("/api/context").json()["summary"]["pending_payments_count"] == 3

    id_live = propose_action(
        client,
        action="schedule_payment_review",
        target_id=None,
        parameters={"batch_all_pending": True},
        dry_run=False,
    ).json()["approval_item"]["approval_id"]
    dec_live = decide_approval(client, id_live, decision="approve", role="ops_manager", dry_run=False)
    assert dec_live.status_code == 200

    ctx = client.get("/api/context").json()
    assert ctx["summary"]["pending_payments_count"] == 0
    assert ctx["summary"]["pending_payments_total_inr"] == 0
    assert all(p["status"] == "scheduled_for_review" for p in ctx["payments"])


def test_p17_ws_error_frame_recovery_and_ping_pong_health_continuity(client: Any) -> None:
    """P17 (F4 x F9): WS survives malformed JSON and unknown frame type, then handles ping and chat."""
    sid = "p17-resilient"
    with client.websocket_connect(f"/ws/voice/{sid}") as ws:
        ws.receive_json()

        ws.send_text("{invalid_json")
        e1 = ws.receive_json()
        assert e1["type"] == "error"

        ws.send_json({"type": "raw_sql_exec"})
        e2 = ws.receive_json()
        assert e2["type"] == "error"

        ws.send_json({"type": "ping"})
        pong = ws.receive_json()
        assert pong["type"] == "pong"
        assert pong["session_id"] == sid
        assert isinstance(pong.get("timestamp"), str) and pong["timestamp"].strip()

        ws.send_json({"type": "chat", "message": "Status of ALT-203", "language": "en-IN"})
        chat = ws.receive_json()
        assert chat["type"] == "chat_response"
        assert_valid_chat_response(chat["data"])


def test_p18_health_model_routing_consistency_with_chat_recap_and_audit_endpoints(
    client: Any, project_root: Path
) -> None:
    """P18 (F1 x F2 x F8 x F12): /api/health models stay consistent across recap, chat, audit, and .env.example."""
    health = client.get("/api/health").json()
    models = health["models"]
    live_mode = health["live_ai_mode"]
    assert models["reasoning"] == "gemini-4-neon"
    assert models["subtask"] == "gemini-4-hydrogen"
    assert models["fallback"] == "gemma-4-26b-a4b-it"

    recap = client.get("/api/recap", params={"language": "hi-IN"}).json()
    assert models["subtask"] in recap["model_used"]
    assert isinstance(recap["live_ai_mode"], bool)

    chat = client.post(
        "/api/chat",
        json={"session_id": "p18-models", "message": "Show pending payments", "language": "en-IN"},
    ).json()
    assert models["subtask"] in chat["model_routing"]["subtask"]
    assert models["reasoning"] in chat["model_routing"]["reasoning"]
    assert isinstance(chat["live_ai_mode"], bool)
    if not live_mode:
        assert recap["live_ai_mode"] is False
        assert chat["live_ai_mode"] is False

    audit = client.get("/api/audit").json()
    assert models["subtask"] in audit["summary_model"]

    env_text = (project_root / ".env.example").read_text(encoding="utf-8")
    for model_name in models.values():
        assert model_name in env_text
