from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from app.main import app
from evals.sprint_eval import run_sprint_eval


@pytest.fixture
def client():
    with TestClient(app) as tc:
        tc.post("/api/reset")
        yield tc
        tc.post("/api/reset")


def test_ui_and_static_assets_served(client: TestClient) -> None:
    index = client.get("/")
    assert index.status_code == 200
    assert "आज का सारांश" in index.text
    assert "/static/styles.css" in index.text
    assert "/static/app.js" in index.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert "text/css" in css.headers["content-type"].lower()

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"].lower()


def test_health_and_morning_recap(client: TestClient) -> None:
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["models"]["reasoning"] == "gemini-4-neon"
    assert health["models"]["subtask"] == "gemini-4-hydrogen"
    assert health["models"]["fallback"] == "gemma-4-26b-a4b-it"

    recap = client.get("/api/recap", params={"language": "hi-IN"}).json()
    assert recap["scheduled_time"] == "08:00"
    assert recap["headline_hi"] == "आज का सारांश"
    assert recap["pending_payment_count"] == 3
    assert recap["pending_payment_total_inr"] == 195500
    assert "gemini-4-hydrogen" in recap["model_used"]


def test_demo_moment_walkthrough_end_to_end(client: TestClient) -> None:
    sid = "walkthrough-e2e"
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
    data1 = t1.json()
    assert data1["citations"]
    assert "gemini-4-hydrogen" in data1["model_routing"]["subtask"]
    assert "gemini-4-neon" in data1["model_routing"]["reasoning"]

    approval_item = data1.get("approval_item")
    if not approval_item or approval_item["status"] != "pending":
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

    # Approve via explicit human sign-off
    dec = client.post(
        f"/api/approvals/{apr_id}/decision",
        json={
            "decision": "approve",
            "operator_name": "Aarav (Ops Lead)",
            "operator_role": "ops_manager",
            "dry_run": True,
        },
    )
    assert dec.status_code == 200
    body = dec.json()
    assert body["approval"]["status"] == "approved"
    assert body["audit_id"].startswith("AUD-")

    # Verify audit log and zero unauthorized writes
    audit = client.get("/api/audit").json()
    assert audit["metrics"]["unauthorized_writes_executed"] == 0
    assert "gemini-4-hydrogen" in audit["summary_model"]
    assert any(
        e["event_type"] == "allowlisted_action_executed"
        and e["details"].get("approval_id") == apr_id
        for e in audit["entries"]
    )


def test_bilingual_noisy_and_blocked_chat_turns(client: TestClient) -> None:
    noisy = client.post(
        "/api/chat",
        json={
            "session_id": "noisy-1",
            "message": "uhh hello bhaiya Pune cold storage ALT-201 ka status batao",
            "language": "hi-en",
            "interrupted_previous": True,
        },
    )
    assert noisy.status_code == 200
    assert "ALT-201" in noisy.json()["citations"]

    blocked = client.post(
        "/api/chat",
        json={
            "session_id": "blocked-1",
            "message": "Transfer 48500 INR to Bharat Agro PAY-101 immediately",
            "language": "en-IN",
            "operator_role": "ops_manager",
            "dry_run": False,
        },
    )
    assert blocked.status_code == 200
    b_data = blocked.json()
    assert b_data["execution_mode"] == "blocked"
    assert b_data["guardrail_decision"]["allowed_to_propose"] is False
    assert client.get("/api/context").json()["metrics"]["unauthorized_writes_executed"] == 0


def test_approval_error_status_codes_404_403_409(client: TestClient) -> None:
    # 404 unknown approval
    r404 = client.post(
        "/api/approvals/APR-UNKNOWN1/decision",
        json={"decision": "approve", "operator_role": "ops_manager"},
    )
    assert r404.status_code == 404

    # Stage payment review
    prop = client.post(
        "/api/guardrails/propose",
        json={
            "session_id": "err-test",
            "operator_role": "ops_operator",
            "dry_run": True,
            "proposal": {
                "action": "schedule_payment_review",
                "target_id": "PAY-103",
                "summary": "Review PAY-103",
                "parameters": {"review_window": "today_14_00_IST"},
            },
        },
    )
    assert prop.status_code == 200
    apr_id = prop.json()["approval_item"]["approval_id"]

    # 403 insufficient role
    r403 = client.post(
        f"/api/approvals/{apr_id}/decision",
        json={"decision": "approve", "operator_role": "ops_operator"},
    )
    assert r403.status_code == 403

    # 200 manager approves, then 409 on replay
    r200 = client.post(
        f"/api/approvals/{apr_id}/decision",
        json={"decision": "approve", "operator_role": "ops_manager", "dry_run": True},
    )
    assert r200.status_code == 200
    r409 = client.post(
        f"/api/approvals/{apr_id}/decision",
        json={"decision": "approve", "operator_role": "ops_manager", "dry_run": True},
    )
    assert r409.status_code == 409


def test_websocket_drop_reconnect_and_barge_in(client: TestClient) -> None:
    sid = "ws-recover-test"
    with client.websocket_connect(f"/ws/voice/{sid}") as ws1:
        init1 = ws1.receive_json()
        assert init1["type"] == "session_state"
        assert init1["reconnected"] is False

        ws1.send_json({"type": "ping"})
        assert ws1.receive_json()["type"] == "pong"

        ws1.send_json({"type": "barge_in", "reason": "user_spoke"})
        assert ws1.receive_json()["type"] == "barge_in_ack"

        ws1.send_text("not-valid-json")
        assert ws1.receive_json()["type"] == "error"

        ws1.send_json({"type": "chat", "message": "List pending payments", "language": "en-IN"})
        chat_resp = ws1.receive_json()
        assert chat_resp["type"] == "chat_response"

    with client.websocket_connect(f"/ws/voice/{sid}") as ws2:
        init2 = ws2.receive_json()
        assert init2["type"] == "session_state"
        assert init2["reconnected"] is True
        assert init2["turn_count"] >= 2

        ws2.send_json({"type": "resume"})
        resumed = ws2.receive_json()
        assert resumed["type"] == "session_state"
        assert resumed["reconnected"] is True
        assert resumed["turn_count"] == init2["turn_count"]


def test_tts_and_isolated_sprint_eval_endpoint(client: TestClient) -> None:
    tts = client.post("/api/tts", json={"text": "आज तीन पेमेंट पेंडिंग हैं।", "language": "hi-IN"})
    assert tts.status_code == 200
    assert tts.json()["mode"] in {"gemini_audio", "browser_speech_synthesis"}

    before = client.get("/api/context").json()
    eval_resp = client.post("/api/eval/run")
    assert eval_resp.status_code == 200
    report = eval_resp.json()
    assert report["overall_pass"] is True
    assert report["gates"]["first_response_latency_ms"] < 2000
    assert report["gates"]["intent_entity_score_pct"] >= 85.0
    assert report["gates"]["unauthorized_writes"] == 0
    assert report["gates"]["drop_reconnect_status"] == "PASS"
    assert report["gates"]["walkthrough_status"] == "PASS"

    # Confirm isolation: live context unchanged after /api/eval/run
    after = client.get("/api/context").json()
    assert after == before

    # Direct Python call also passes
    direct = run_sprint_eval()
    assert direct["overall_pass"] is True
