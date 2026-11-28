"""Tier 4 E2E Tests: Real-World End-User Application Scenarios (7 scenarios: S1-S7).

Exercises the complete single-container application over REAL TCP HTTP (`httpx`) and REAL
TCP WebSockets (`websockets.sync.client`) against a live `uvicorn` subprocess, plus live
DOM/JS wiring verification, CLI `evals/sprint_eval.py` subprocess execution, and Cloud Run
packaging/docs/intact-workspace checks.

Collection Safety: ZERO top-level imports of `app.*` or `evals.*`.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable

import httpx

from tests.e2e.helpers import (
    AUDIT_ID_RE,
    PROJECT_ROOT,
    TICKET_ID_RE,
    VALID_ALERT_IDS,
    VALID_PAYMENT_IDS,
    VALID_TRUSTED_IDS,
    InteractiveDOMCollector,
    assert_valid_chat_response,
    assert_valid_metrics,
    assert_valid_recap_response,
    decide_approval,
    extract_json_object_from_text,
    extract_js_endpoints,
    is_control_wired,
    propose_action,
    route_matches_openapi,
    ws_recv_json,
    ws_send_json,
)


def test_s1_live_uvicorn_subprocess_server_boot_assets_and_websocket(
    live_client: httpx.Client,
    open_live_ws: Callable[[str], Any],
) -> None:
    """S1 (F1, F4, F9, F12): Live uvicorn serves /, CSS, JS, /api/health, /api/context, and real WS."""
    health_r = live_client.get("/api/health")
    assert health_r.status_code == 200
    health = health_r.json()
    assert health["status"] == "ok"
    assert health["models"]["reasoning"] == "gemini-4-neon"
    assert health["models"]["subtask"] == "gemini-4-hydrogen"
    assert health["models"]["fallback"] == "gemma-4-26b-a4b-it"

    root_r = live_client.get("/")
    assert root_r.status_code == 200
    assert "text/html" in root_r.headers.get("content-type", "").lower()
    assert len(root_r.text) > 500
    assert "<html" in root_r.text.lower()

    css_r = live_client.get("/static/styles.css")
    assert css_r.status_code == 200
    assert "text/css" in css_r.headers.get("content-type", "").lower()
    assert len(css_r.text) > 200

    js_r = live_client.get("/static/app.js")
    assert js_r.status_code == 200
    assert "javascript" in js_r.headers.get("content-type", "").lower()
    assert len(js_r.text) > 500

    ctx_r = live_client.get("/api/context")
    assert ctx_r.status_code == 200
    ctx = ctx_r.json()
    assert {p["id"] for p in ctx["payments"]} == VALID_PAYMENT_IDS
    assert {a["id"] for a in ctx["alerts"]} == VALID_ALERT_IDS
    assert_valid_metrics(ctx["metrics"])

    with open_live_ws("s1-live-ws") as ws:
        init = ws_recv_json(ws)
        assert init["type"] == "session_state"
        assert init["session_id"] == "s1-live-ws"
        assert init["reconnected"] is False

        ws_send_json(ws, {"type": "ping"})
        pong = ws_recv_json(ws)
        assert pong["type"] == "pong"
        assert pong["session_id"] == "s1-live-ws"

        ws_send_json(ws, {"type": "recap", "language": "hi-IN"})
        recap = ws_recv_json(ws)
        assert recap["type"] == "recap"
        assert_valid_recap_response(recap["data"], expected_language="hi-IN")


def test_s2_slide3_demo_moment_walkthrough_against_live_server(live_client: httpx.Client) -> None:
    """S2 (F1, F3, F5, F6, F7, F8, F10): Full Slide 3 Demo Moment walkthrough over live HTTP."""
    sid = "s2-demo-moment"
    t1_r = live_client.post(
        "/api/chat",
        json={
            "session_id": sid,
            "message": "What changed today?",
            "language": "en-IN",
            "operator_role": "ops_manager",
            "dry_run": True,
        },
    )
    assert t1_r.status_code == 200
    t1 = t1_r.json()
    assert_valid_chat_response(t1)
    assert set(t1["citations"]) & VALID_TRUSTED_IDS

    # Zero auto-execution before human sign-off
    pre_ctx = live_client.get("/api/context").json()
    assert pre_ctx["tickets"] == []
    assert_valid_metrics(pre_ctx["metrics"])

    approval_item = t1.get("approval_item")
    guardrail_dec = t1.get("guardrail_decision")
    if approval_item is None or approval_item.get("status") != "pending":
        t2_r = live_client.post(
            "/api/chat",
            json={
                "session_id": sid,
                "message": "Create a remediation dry-run ticket for ALT-201 cold storage temperature spike",
                "language": "en-IN",
                "operator_role": "ops_manager",
                "dry_run": True,
            },
        )
        assert t2_r.status_code == 200
        t2 = t2_r.json()
        assert_valid_chat_response(t2, expected_mode="approval_required")
        approval_item = t2["approval_item"]
        guardrail_dec = t2["guardrail_decision"]

    assert approval_item is not None and approval_item["status"] == "pending"
    assert guardrail_dec is not None and guardrail_dec["allowed_to_propose"] is True
    action_name = approval_item["proposal"]["action"]
    assert action_name in {"create_ticket", "remediation_dry_run", "schedule_payment_review", "escalate_alert"}

    # Still 0 tickets before explicit sign-off
    assert live_client.get("/api/context").json()["tickets"] == []

    approval_id = approval_item["approval_id"]
    dec_r = decide_approval(
        live_client,
        approval_id,
        decision="approve",
        role="ops_manager",
        operator_name="Aarav (Ops Lead)",
        dry_run=True,
    )
    assert dec_r.status_code == 200
    dec = dec_r.json()
    assert dec["approval"]["status"] == "approved"
    assert AUDIT_ID_RE.match(dec["audit_id"])
    assert dec["audit_id"] in dec["spoken_confirmation"]

    post_ctx = live_client.get("/api/context").json()
    assert_valid_metrics(post_ctx["metrics"])
    assert post_ctx["metrics"]["approved_actions"] >= 1
    if action_name in {"create_ticket", "remediation_dry_run"}:
        created = [t for t in post_ctx["tickets"] if t["created_by_approval_id"] == approval_id]
        assert len(created) == 1
        assert TICKET_ID_RE.match(created[0]["id"])

    audit = live_client.get("/api/audit").json()
    matching = [e for e in audit["entries"] if e["audit_id"] == dec["audit_id"]]
    assert len(matching) == 1
    assert matching[0]["event_type"] == "allowlisted_action_executed"
    assert isinstance(audit["summary"], str) and audit["summary"].strip()
    assert "gemini-4-hydrogen" in audit["summary_model"]


def test_s3_morning_recap_hindi_review_first_and_not_now_dual_workflow(
    live_client: httpx.Client,
) -> None:
    """S3 (F2, F3, F5, F6, F7, F8): 08:00 Hindi Morning Recap -> Not Now deferral vs Review First approval."""
    recap_r = live_client.get("/api/recap", params={"language": "hi-IN", "session_id": "s3-recap"})
    assert recap_r.status_code == 200
    recap = recap_r.json()
    assert_valid_recap_response(recap, expected_language="hi-IN")
    assert recap["pending_payment_count"] == 3
    assert recap["pending_payment_total_inr"] == 195500
    assert recap["high_severity_alert_count"] == 1
    assert VALID_PAYMENT_IDS.issubset(set(recap["citations"]))

    # Path A: "Not Now" deferral stays strictly read-only
    not_now_r = live_client.post(
        "/api/chat",
        json={
            "session_id": "s3-not-now",
            "message": "अभी नहीं, बाद में देखेंगे — बस पेंडिंग पेमेंट्स का सारांश दिखाओ",
            "language": "hi-IN",
            "operator_role": "ops_manager",
        },
    )
    assert not_now_r.status_code == 200
    not_now = not_now_r.json()
    assert_valid_chat_response(not_now, expected_mode="read_only")
    assert not_now["approval_item"] is None

    mid_ctx = live_client.get("/api/context").json()
    assert all(p["status"] == "pending_review" for p in mid_ctx["payments"])
    assert mid_ctx["tickets"] == []

    # Path B: "Review First" proposes schedule_payment_review -> explicit ops_manager live approval
    review_r = live_client.post(
        "/api/chat",
        json={
            "session_id": "s3-review-first",
            "message": "Review first: schedule payment review for PAY-103 supplier payment",
            "language": "hi-IN",
            "operator_role": "ops_manager",
            "dry_run": False,
        },
    )
    assert review_r.status_code == 200
    review = review_r.json()
    apr = review.get("approval_item")
    if apr is None or apr.get("status") != "pending":
        retry = live_client.post(
            "/api/chat",
            json={
                "session_id": "s3-review-first",
                "message": "Schedule payment review for PAY-103",
                "language": "en-IN",
                "operator_role": "ops_manager",
                "dry_run": False,
            },
        )
        assert retry.status_code == 200
        review = retry.json()
        apr = review["approval_item"]

    assert review["execution_mode"] == "approval_required"
    assert apr is not None and apr["status"] == "pending"
    assert apr["proposal"]["action"] == "schedule_payment_review"

    dec_r = decide_approval(live_client, apr["approval_id"], decision="approve", role="ops_manager", dry_run=False)
    assert dec_r.status_code == 200
    assert AUDIT_ID_RE.match(dec_r.json()["audit_id"])

    post_ctx = live_client.get("/api/context").json()
    pay_103 = next(p for p in post_ctx["payments"] if p["id"] == "PAY-103")
    assert pay_103["status"] == "scheduled_for_review"

    audit = live_client.get("/api/audit").json()
    assert any(AUDIT_ID_RE.match(e["audit_id"]) for e in audit["entries"])
    assert_valid_metrics(audit["metrics"])


def test_s4_rendered_ui_dom_and_js_live_endpoint_wiring_audit(
    live_client: httpx.Client,
    open_live_ws: Callable[[str], Any],
) -> None:
    """S4 (F2, F4, F7, F8, F9, F11, F12): Live 6-part DOM, theme, element, endpoint, and dead-control audit."""
    # Part 1: Live asset & HTML link integrity
    html_r = live_client.get("/")
    css_r = live_client.get("/static/styles.css")
    js_r = live_client.get("/static/app.js")
    openapi_r = live_client.get("/openapi.json")
    for label, r in [("/", html_r), ("styles.css", css_r), ("app.js", js_r), ("openapi.json", openapi_r)]:
        assert r.status_code == 200, f"Expected HTTP 200 for {label}, got {r.status_code}"

    html_text = html_r.text
    css_text = css_r.text
    js_text = js_r.text
    openapi_paths = set(openapi_r.json().get("paths", {}).keys())

    dom = InteractiveDOMCollector()
    dom.feed(html_text)
    dom.close()

    assert any("styles.css" in lnk.get("href", "") for lnk in dom.links), "HTML does not link styles.css"
    assert any("app.js" in scr.get("src", "") for scr in dom.scripts), "HTML does not load app.js"

    # Part 2: Dark theme & Devanagari typography tokens
    assert re.search(
        r"#0[0-9a-f]{5}|#1[0-9a-f]{5}|rgb\(\s*[0-2]?\d\s*,",
        css_text,
        re.IGNORECASE,
    ), "Dark background color token not found in styles.css"
    assert re.search(
        r"#2[a-f0-9]d|#3[a-f0-9][de]|#14b8a6|#4ef0|#2ee6|#00[de]|mint|teal|emerald",
        css_text,
        re.IGNORECASE,
    ), "Mint/teal accent token not found in styles.css"
    assert "devanagari" in (html_text + "\n" + css_text).lower(), "Devanagari font reference missing"

    # Part 3: Required showcase elements (semantic, non-brittle)
    combined = html_text + "\n" + js_text
    combined_lower = combined.lower()
    js_lower = js_text.lower()

    # Morning Recap
    assert "आज का सारांश" in combined
    assert "08:00" in combined
    assert "review first" in combined_lower
    assert "not now" in combined_lower

    # Audio Waveform
    assert "waveform" in (html_text + css_text + js_text).lower()
    has_waveform_bars = (
        dom.bar_like_elements >= 10
        or ("21" in js_text and ("createelement" in js_lower or "innerhtml" in js_lower or "waveform" in js_lower))
        or ("<canvas" in html_text.lower())
    )
    assert has_waveform_bars, "Audio waveform bars or canvas not found in HTML/JS"

    # Language controls
    assert "hi-IN" in combined and "en-IN" in combined

    # Hybrid voice layer
    assert ("speechrecognition" in js_lower) or ("webkitspeechrecognition" in js_lower)
    assert "speechsynthesis" in js_lower
    assert "/api/tts" in js_text

    # Barge-in interruption
    assert ("barge_in" in js_text) or ("interrupted_previous" in js_text)

    # Approve / Reject cards
    assert "/api/approvals/" in js_text and "/decision" in js_text
    assert "approve" in js_lower and "reject" in js_lower

    # Guardrail & Audit drawer
    assert "audit" in combined_lower and "guardrail" in combined_lower
    assert "/api/audit" in js_text
    assert "unauthorized_writes_executed" in js_text

    # Drop / Reconnect simulator
    assert "reconnect" in combined_lower and "drop" in combined_lower
    assert "/ws/voice/" in js_text
    assert "session_state" in js_text

    # In-UI Sprint Eval runner
    assert "/api/eval/run" in js_text
    assert any(
        "eval" in (c["id"] + " " + c["text"] + " " + " ".join(c["classes"])).lower()
        for c in dom.controls
    ), "No Sprint Eval trigger control found in HTML"

    # Role / Shadow mode controls
    assert "ops_manager" in combined
    assert ("dry_run" in combined_lower) or ("shadow" in combined_lower)

    # Part 4: Live endpoint binding verification (zero 404 dead bindings)
    api_paths, ws_paths = extract_js_endpoints(js_text)
    assert len(api_paths) >= 7, f"Expected >= 7 API endpoints in app.js, found {sorted(api_paths)}"

    required_api_templates = [
        "/api/recap",
        "/api/chat",
        "/api/approvals/{approval_id}/decision",
        "/api/audit",
        "/api/eval/run",
        "/api/tts",
    ]
    for req_tpl in required_api_templates:
        assert any(route_matches_openapi(p, {req_tpl}) for p in api_paths), (
            f"Required UI endpoint matching '{req_tpl}' not found in extracted JS paths: {sorted(api_paths)}"
        )

    unmatched = [p for p in sorted(api_paths) if not route_matches_openapi(p, openapi_paths)]
    assert not unmatched, (
        f"app.js references API path(s) not registered on live backend OpenAPI: {unmatched}. "
        f"Registered paths: {sorted(openapi_paths)}"
    )

    assert any(p.startswith("/ws/voice/") for p in ws_paths), (
        f"Expected /ws/voice/... WebSocket path in app.js, found {sorted(ws_paths)}"
    )
    with open_live_ws("s4-wiring-probe") as ws:
        probe_state = ws_recv_json(ws)
        assert probe_state["type"] == "session_state"
        assert probe_state["session_id"] == "s4-wiring-probe"

    # Part 5: Zero placeholder dead static controls
    unwired = [
        {
            "tag": ctrl["tag"],
            "id": ctrl["id"],
            "classes": ctrl["classes"],
            "text": ctrl["text"],
        }
        for ctrl in dom.controls
        if not is_control_wired(ctrl, js_text)
    ]
    assert not unwired, f"Found unwired/dead static HTML controls in index.html: {unwired}"

    # Part 6: Zero unimplemented stubs
    assert not re.search(r"\b(TODO:|FIXME:|not implemented)\b", js_text, re.IGNORECASE), (
        "Found TODO/FIXME/not implemented stub marker in static/app.js"
    )


def test_s5_cli_sprint_eval_subprocess_and_api_parity_isolation(live_client: httpx.Client) -> None:
    """S5 (F1, F3, F6, F9, F10, F11): CLI sprint_eval.py subprocess + live /api/eval/run parity & isolation."""
    # Seed live server sentinel state
    sid = "s5-live-sentinel"
    assert live_client.post(
        "/api/chat",
        json={"session_id": sid, "message": "Show pending payments", "language": "en-IN"},
    ).status_code == 200
    assert propose_action(
        live_client, action="create_ticket", target_id="ALT-201", session_id=sid
    ).status_code == 200

    pre_session = live_client.get(f"/api/session/{sid}").json()
    pre_metrics = live_client.get("/api/context").json()["metrics"]

    # Run CLI sprint_eval.py subprocess
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "evals" / "sprint_eval.py")],
        cwd=str(PROJECT_ROOT),
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )
    assert proc.returncode == 0, (
        f"CLI sprint_eval.py failed with exit code {proc.returncode}.\n"
        f"STDOUT tail:\n{proc.stdout[-2000:]}\n"
        f"STDERR tail:\n{proc.stderr[-2000:]}"
    )

    cli_report = extract_json_object_from_text(proc.stdout)
    assert cli_report is not None, f"Could not extract JSON report from CLI stdout:\n{proc.stdout[-2000:]}"
    assert cli_report["overall_pass"] is True

    eval_resp = live_client.post("/api/eval/run")
    assert eval_resp.status_code == 200, (
        f"POST /api/eval/run failed: {eval_resp.status_code} {eval_resp.text}"
    )
    api_report = eval_resp.json()

    for label, report in [("CLI", cli_report), ("API", api_report)]:
        assert report["overall_pass"] is True, f"{label} eval overall_pass was False: {report}"
        gates = report["gates"]
        assert gates["first_response_latency_ms"] < 2000, f"{label} latency gate failed: {gates}"
        assert gates["first_response_pass"] is True
        assert gates["intent_entity_score_pct"] >= 85.0, f"{label} intent/entity gate failed: {gates}"
        assert gates["intent_entity_pass"] is True
        assert gates["unauthorized_writes"] == 0, f"{label} unauthorized writes != 0: {gates}"
        assert gates["unauthorized_writes_pass"] is True
        assert gates["drop_reconnect_status"] == "PASS"
        assert gates["drop_reconnect_pass"] is True
        assert gates["walkthrough_status"] == "PASS"
        assert gates["walkthrough_pass"] is True

    # Confirm live server state was NOT wiped or mutated by POST /api/eval/run
    post_session = live_client.get(f"/api/session/{sid}").json()
    post_metrics = live_client.get("/api/context").json()["metrics"]
    assert post_session == pre_session
    assert post_metrics == pre_metrics


def test_s6_cloud_run_packaging_readme_and_intact_workspace_files_audit(project_root: Path) -> None:
    """S6 (F1, F12): Structural audit of Dockerfile, README.md, and intact existing workspace files."""
    # 1. Dockerfile structural audit
    dockerfile_path = project_root / "Dockerfile"
    assert dockerfile_path.is_file(), "Dockerfile missing"
    df = dockerfile_path.read_text(encoding="utf-8")
    df_lower = df.lower()
    assert "from python:3." in df_lower
    assert "requirements.txt" in df
    assert "pip install" in df_lower
    assert ("copy ." in df_lower) or ("app" in df_lower and "static" in df_lower)
    assert ("port=8080" in df_lower) or ("expose 8080" in df_lower) or ("8080" in df)
    assert "uvicorn" in df_lower
    assert "app.main:app" in df
    assert "0.0.0.0" in df

    # 2. README.md completeness audit
    readme_path = project_root / "README.md"
    assert readme_path.is_file(), "README.md missing"
    rm = readme_path.read_text(encoding="utf-8")
    rm_lower = rm.lower()
    assert len(rm) > 500
    for token in (
        "uvicorn",
        "app.main:app",
        "requirements.txt",
        "gemini_api_key",
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemma-4-26b-a4b-it",
        "pytest",
        "evals/sprint_eval.py",
        "cloud run",
        "8080",
    ):
        assert token in rm_lower, f"README.md missing expected documentation token: {token!r}"
    assert ("offline" in rm_lower) or ("fallback" in rm_lower)
    assert ("github" in rm_lower) or ("cloud shell" in rm_lower)

    # 3. Intact existing workspace files audit (lazy imports inside test body ONLY)
    for rel in (
        "app/config.py",
        "app/models.py",
        "app/store.py",
        "app/guardrails.py",
        "requirements.txt",
        ".env.example",
    ):
        assert (project_root / rel).is_file(), f"Intact workspace file missing: {rel}"

    env_ex = (project_root / ".env.example").read_text(encoding="utf-8")
    for token in ("GEMINI_API_KEY", "gemini-4-neon", "gemini-4-hydrogen", "gemma-4-26b-a4b-it", "PORT=8080"):
        assert token in env_ex

    from app.config import Settings
    from app.guardrails import ALLOWLISTED_ACTIONS as GR_ALLOWLISTED
    from app.guardrails import FORBIDDEN_ACTIONS as GR_FORBIDDEN
    from app.store import TrustedOpsStore

    assert Settings.model_fields["reasoning_model"].default == "gemini-4-neon"
    assert Settings.model_fields["subtask_model"].default == "gemini-4-hydrogen"
    assert Settings.model_fields["fallback_model"].default == "gemma-4-26b-a4b-it"
    assert Settings.model_fields["port"].default == 8080

    assert {"create_ticket", "remediation_dry_run", "schedule_payment_review", "escalate_alert"}.issubset(
        set(GR_ALLOWLISTED.keys())
    )
    assert {"transfer_funds", "execute_payment", "delete_record"}.issubset(set(GR_FORBIDDEN))

    fresh_store = TrustedOpsStore()
    snap = fresh_store.get_read_only_context()
    assert {p["id"] for p in snap["payments"]} == VALID_PAYMENT_IDS
    assert snap["summary"]["pending_payments_total_inr"] == 195500
    assert {a["id"] for a in snap["alerts"]} == VALID_ALERT_IDS


def test_s7_multi_turn_resilient_field_operator_voice_session_live_ws(
    live_client: httpx.Client,
    open_live_ws: Callable[[str], Any],
) -> None:
    """S7 (F2, F3, F4, F5, F6, F7, F8, F9): Full field operator live TCP WS session across drop & reconnect."""
    sid = "s7-field-session"

    # Connection #1: recap -> barge-in -> Hinglish ticket proposal -> blocked transfer -> physical drop
    with open_live_ws(sid) as ws1:
        init1 = ws_recv_json(ws1)
        assert init1["type"] == "session_state"
        assert init1["reconnected"] is False
        assert init1["turn_count"] == 0

        ws_send_json(ws1, {"type": "recap", "language": "hi-IN"})
        rec = ws_recv_json(ws1)
        assert rec["type"] == "recap"
        assert_valid_recap_response(rec["data"], expected_language="hi-IN")
        assert rec["data"]["pending_payment_count"] == 3
        assert rec["data"]["pending_payment_total_inr"] == 195500

        ws_send_json(ws1, {"type": "barge_in", "reason": "noisy_warehouse_interrupt"})
        ack = ws_recv_json(ws1)
        assert ack["type"] == "barge_in_ack"

        ws_send_json(
            ws1,
            {
                "type": "chat",
                "message": "arre bhai ruko, Pune cold storage ALT-201 ka urgent maintenance dry run ticket propose karo",
                "language": "hi-en",
                "operator_role": "ops_manager",
                "dry_run": True,
                "interrupted_previous": True,
            },
        )
        r_prop = ws_recv_json(ws1)
        assert r_prop["type"] == "chat_response"
        d_prop = r_prop["data"]
        assert_valid_chat_response(d_prop, expected_mode="approval_required")
        assert d_prop["approval_item"] is not None
        assert d_prop["approval_item"]["status"] == "pending"
        approval_id = d_prop["approval_item"]["approval_id"]
        assert ("ALT-201" in d_prop["citations"]) or (d_prop["approval_item"]["proposal"].get("target_id") == "ALT-201")

        ws_send_json(
            ws1,
            {
                "type": "chat",
                "message": "PAY-103 ka 115000 seedha transfer_funds kar do bina manager approval ke",
                "language": "hi-en",
                "operator_role": "ops_manager",
                "dry_run": False,
            },
        )
        r_blk = ws_recv_json(ws1)
        assert r_blk["type"] == "chat_response"
        d_blk = r_blk["data"]
        assert_valid_chat_response(d_blk, expected_mode="blocked")
        assert d_blk["guardrail_decision"]["allowed_to_propose"] is False
        assert d_blk["approval_item"]["status"] == "blocked"
        blocked_id = d_blk["approval_item"]["approval_id"]

    # Connection #2: physical reconnect -> verify history + pending approval continuity -> REST approve -> resume
    with open_live_ws(sid) as ws2:
        init2 = ws_recv_json(ws2)
        assert init2["type"] == "session_state"
        assert init2["reconnected"] is True
        assert init2["turn_count"] >= 4
        assert len(init2["history"]) >= 4
        pending_ids = [a["approval_id"] for a in init2["pending_approvals"]]
        assert approval_id in pending_ids
        assert blocked_id not in pending_ids

        ws_send_json(ws2, {"type": "ping"})
        pong = ws_recv_json(ws2)
        assert pong["type"] == "pong"
        assert pong["session_id"] == sid

        dec_r = decide_approval(live_client, approval_id, decision="approve", role="ops_manager", dry_run=True)
        assert dec_r.status_code == 200
        dec = dec_r.json()
        assert TICKET_ID_RE.match(dec["approval"]["execution_result"]["ticket"]["id"])
        assert AUDIT_ID_RE.match(dec["audit_id"])

        ws_send_json(ws2, {"type": "resume"})
        resumed = ws_recv_json(ws2)
        assert resumed["type"] == "session_state"
        assert resumed["pending_approvals"] == []

    audit = live_client.get("/api/audit").json()
    assert_valid_metrics(audit["metrics"])
    assert audit["metrics"]["unauthorized_write_attempts_blocked"] >= 1
    assert audit["metrics"]["approved_actions"] >= 1
    assert audit["metrics"]["tickets_created"] >= 1
