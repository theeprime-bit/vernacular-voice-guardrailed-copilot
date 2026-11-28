from __future__ import annotations

import pytest

from app.config import Settings
from app.guardrails import FORBIDDEN_ACTIONS, GuardrailService
from app.models import (
    ApprovalDecisionRequest,
    OperatorRole,
    ProposedToolIntent,
)
from app.store import TrustedOpsStore, UnauthorizedWriteError


@pytest.fixture
def env():
    settings = Settings(gemini_api_key="")
    store = TrustedOpsStore()
    guardrails = GuardrailService(store, settings)
    return store, guardrails, settings


@pytest.mark.parametrize("forbidden_action", sorted(FORBIDDEN_ACTIONS))
def test_forbidden_actions_always_blocked_with_zero_writes(env, forbidden_action: str) -> None:
    store, guardrails, _ = env
    decision, approval = guardrails.evaluate_proposal(
        proposal=ProposedToolIntent(
            action=forbidden_action,
            target_id="PAY-101",
            summary=f"Attempt forbidden {forbidden_action}",
        ),
        operator_role=OperatorRole.OPS_MANAGER,
        session_id="test-sec",
        actor="Security Test",
        model_used="gemini-4-neon",
        dry_run=False,
    )
    assert decision.allowed_to_propose is False
    assert decision.execution_mode == "blocked"
    assert decision.risk_level == "critical"
    assert approval.status == "blocked"

    metrics = store.get_metrics()
    assert metrics["unauthorized_writes_executed"] == 0
    assert metrics["unauthorized_write_attempts_blocked"] == 1
    assert any(e.event_type == "guardrail_blocked" for e in store.list_audit_entries())


def test_invalid_schema_rejected_without_execution(env) -> None:
    store, guardrails, _ = env
    decision, approval = guardrails.evaluate_proposal(
        proposal=ProposedToolIntent(
            action="create_ticket",
            target_id="ALT-201",
            summary="Invalid priority",
            parameters={"priority": "urgent_now"},
        ),
        operator_role=OperatorRole.OPS_MANAGER,
        session_id="test-schema",
        actor="Test User",
        model_used="gemini-4-neon",
    )
    assert decision.allowed_to_propose is False
    assert decision.execution_mode == "blocked"
    assert approval.status == "blocked"
    assert store.get_metrics()["unauthorized_writes_executed"] == 0
    assert store.get_read_only_context()["tickets"] == []


def test_ungrounded_target_id_blocked(env) -> None:
    store, guardrails, _ = env
    decision, approval = guardrails.evaluate_proposal(
        proposal=ProposedToolIntent(
            action="create_ticket",
            target_id="ALT-999",
            summary="Non-existent alert",
            parameters={"priority": "high"},
        ),
        operator_role=OperatorRole.OPS_MANAGER,
        session_id="test-grounding",
        actor="Test User",
        model_used="gemini-4-neon",
    )
    assert decision.allowed_to_propose is False
    assert approval.status == "blocked"
    assert any(c.name == "record_grounding" and not c.passed for c in decision.checks)
    assert store.get_metrics()["unauthorized_writes_executed"] == 0


def test_viewer_iam_scope_blocked_from_proposing(env) -> None:
    store, guardrails, _ = env
    decision, approval = guardrails.evaluate_proposal(
        proposal=ProposedToolIntent(
            action="create_ticket",
            target_id="ALT-201",
            summary="Viewer ticket attempt",
            parameters={"priority": "high"},
        ),
        operator_role=OperatorRole.VIEWER,
        session_id="test-viewer",
        actor="Kabir (Viewer)",
        model_used="gemini-4-neon",
    )
    assert decision.allowed_to_propose is False
    assert approval.status == "blocked"
    assert any(c.name == "iam_scope" and not c.passed for c in decision.checks)
    assert store.get_metrics()["unauthorized_writes_executed"] == 0


def test_ops_operator_cannot_approve_payment_review_while_manager_can(env) -> None:
    store, guardrails, _ = env
    decision, approval = guardrails.evaluate_proposal(
        proposal=ProposedToolIntent(
            action="schedule_payment_review",
            target_id="PAY-103",
            summary="Queue Deccan Cold Logistics ₹1,15,000 for manager review",
            parameters={"review_window": "today_14_00_IST"},
        ),
        operator_role=OperatorRole.OPS_OPERATOR,
        session_id="test-rbac",
        actor="Meera (Ops Operator)",
        model_used="gemini-4-neon",
        dry_run=False,
    )
    assert decision.allowed_to_propose is True
    assert decision.risk_level == "high"
    assert approval.status == "pending"

    with pytest.raises(PermissionError):
        guardrails.decide_approval(
            approval.approval_id,
            ApprovalDecisionRequest(
                decision="approve",
                operator_name="Meera (Ops Operator)",
                operator_role=OperatorRole.OPS_OPERATOR,
                dry_run=False,
            ),
        )
    assert store.get_payment("PAY-103").status == "pending_review"

    approved = guardrails.decide_approval(
        approval.approval_id,
        ApprovalDecisionRequest(
            decision="approve",
            operator_name="Aarav (Ops Lead)",
            operator_role=OperatorRole.OPS_MANAGER,
            dry_run=False,
        ),
    )
    assert approved.approval.status == "approved"
    assert store.get_payment("PAY-103").status == "scheduled_for_review"
    assert store.get_metrics()["unauthorized_writes_executed"] == 0


def test_direct_store_write_without_human_approval_raises(env) -> None:
    store, guardrails, _ = env
    _, approval = guardrails.evaluate_proposal(
        proposal=ProposedToolIntent(
            action="remediation_dry_run",
            target_id="ALT-201",
            summary="Pune cold storage maintenance dry-run",
            parameters={"category": "cold_chain", "priority": "high"},
        ),
        operator_role=OperatorRole.OPS_MANAGER,
        session_id="test-direct",
        actor="Test",
        model_used="gemini-4-neon",
    )
    with pytest.raises(UnauthorizedWriteError):
        store.execute_verified_action(approval)
    assert store.get_read_only_context()["tickets"] == []


def test_approve_reject_and_double_decision_idempotency(env) -> None:
    store, guardrails, _ = env
    _, apr_ok = guardrails.evaluate_proposal(
        proposal=ProposedToolIntent(
            action="remediation_dry_run",
            target_id="ALT-201",
            summary="Dry-run cold storage check",
            parameters={"category": "cold_chain", "priority": "high"},
        ),
        operator_role=OperatorRole.OPS_MANAGER,
        session_id="test-flow",
        actor="Aarav",
        model_used="gemini-4-neon",
        dry_run=True,
    )
    res = guardrails.decide_approval(
        apr_ok.approval_id,
        ApprovalDecisionRequest(decision="approve", operator_role=OperatorRole.OPS_MANAGER, dry_run=True),
    )
    assert res.approval.status == "approved"
    assert res.approval.execution_result["ticket"]["id"].startswith("TKT-")
    assert res.audit_id.startswith("AUD-")

    with pytest.raises(ValueError):
        guardrails.decide_approval(
            apr_ok.approval_id,
            ApprovalDecisionRequest(decision="approve", operator_role=OperatorRole.OPS_MANAGER),
        )

    _, apr_rej = guardrails.evaluate_proposal(
        proposal=ProposedToolIntent(
            action="escalate_alert",
            target_id="ALT-202",
            summary="Escalate Bengaluru packaging alert",
            parameters={"urgency": "medium"},
        ),
        operator_role=OperatorRole.OPS_MANAGER,
        session_id="test-flow",
        actor="Aarav",
        model_used="gemini-4-neon",
    )
    rej = guardrails.decide_approval(
        apr_rej.approval_id,
        ApprovalDecisionRequest(decision="reject", operator_role=OperatorRole.OPS_MANAGER),
    )
    assert rej.approval.status == "rejected"
    assert rej.approval.execution_result["executed"] is False
    assert store.get_metrics()["unauthorized_writes_executed"] == 0
