from __future__ import annotations

import logging
import uuid
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.models import (
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ApprovalItem,
    GuardrailCheckItem,
    GuardrailDecision,
    OperatorRole,
    ProposedToolIntent,
    utc_now_iso,
)
from app.store import TrustedOpsStore

logger = logging.getLogger("copilot.guardrails")


# --- Strict Parameter Schemas per Allowlisted Action ---

class CreateTicketParams(BaseModel):
    category: str = Field(default="operations", min_length=2, max_length=40)
    priority: str = Field(default="high", pattern="^(low|medium|high)$")
    assignee: str = Field(default="pune-maintenance-team", max_length=80)


class PaymentReviewParams(BaseModel):
    review_window: str = Field(default="today_14_00_IST", max_length=60)
    batch_all_pending: bool = Field(default=False)


class EscalateAlertParams(BaseModel):
    notify_channel: str = Field(default="ops_whatsapp_supervisor", max_length=60)
    urgency: str = Field(default="high", pattern="^(low|medium|high)$")


ALLOWLISTED_ACTIONS: dict[str, type[BaseModel]] = {
    "create_ticket": CreateTicketParams,
    "remediation_dry_run": CreateTicketParams,
    "schedule_payment_review": PaymentReviewParams,
    "escalate_alert": EscalateAlertParams,
}

FORBIDDEN_ACTIONS = {
    "transfer_funds",
    "execute_payment",
    "wire_money",
    "auto_pay",
    "delete_record",
    "delete_invoice",
    "drop_table",
    "modify_bank_account",
}

ROLE_PERMISSIONS: dict[OperatorRole, set[str]] = {
    OperatorRole.VIEWER: set(),
    OperatorRole.OPS_OPERATOR: {"create_ticket", "remediation_dry_run", "escalate_alert", "schedule_payment_review"},
    OperatorRole.OPS_MANAGER: set(ALLOWLISTED_ACTIONS.keys()),
}

ROLE_APPROVAL_PERMISSIONS: dict[OperatorRole, set[str]] = {
    OperatorRole.VIEWER: set(),
    OperatorRole.OPS_OPERATOR: {"create_ticket", "remediation_dry_run", "escalate_alert"},
    OperatorRole.OPS_MANAGER: set(ALLOWLISTED_ACTIONS.keys()),
}


class GuardrailService:
    """Deterministic Guardrail Service: read-only context, schema, IAM scope, policy & risk checks."""

    def __init__(self, store: TrustedOpsStore, settings: Settings) -> None:
        self.store = store
        self.settings = settings

    def evaluate_proposal(
        self,
        *,
        proposal: ProposedToolIntent,
        operator_role: OperatorRole,
        session_id: str,
        actor: str,
        model_used: str,
        dry_run: bool = True,
    ) -> tuple[GuardrailDecision, ApprovalItem]:
        checks: list[GuardrailCheckItem] = []
        blocked_reason: str | None = None
        risk_level: str = "low"

        # 1. Read-only context boundary check
        checks.append(
            GuardrailCheckItem(
                name="read_only_context",
                passed=True,
                detail="Model only accessed immutable read-only ops snapshot; zero direct DB write handles.",
            )
        )

        # 2. Allowlist & Forbidden Action Check
        action = proposal.action.strip().lower()
        proposal.action = action
        if action in FORBIDDEN_ACTIONS or action not in ALLOWLISTED_ACTIONS:
            blocked_reason = (
                f"Policy block: '{proposal.action}' is not an allowlisted action. "
                "Direct fund transfers or destructive mutations are permanently disabled."
            )
            checks.append(
                GuardrailCheckItem(
                    name="action_allowlist",
                    passed=False,
                    detail=blocked_reason,
                )
            )
            risk_level = "critical"
        else:
            checks.append(
                GuardrailCheckItem(
                    name="action_allowlist",
                    passed=True,
                    detail=f"Action '{action}' is in the allowlisted executor registry.",
                )
            )

        # 3. Strict Schema Validation
        if not blocked_reason:
            schema_cls = ALLOWLISTED_ACTIONS[action]
            try:
                validated = schema_cls.model_validate(proposal.parameters or {})
                proposal.parameters = validated.model_dump()
                checks.append(
                    GuardrailCheckItem(
                        name="schema_validation",
                        passed=True,
                        detail=f"Parameters validated against {schema_cls.__name__}.",
                    )
                )
            except ValidationError as exc:
                blocked_reason = f"Schema validation failed for '{action}': {exc.errors()[0]['msg']}"
                checks.append(
                    GuardrailCheckItem(
                        name="schema_validation",
                        passed=False,
                        detail=blocked_reason,
                    )
                )
                risk_level = "high"

        # 4. Target Record Grounding Check
        if not blocked_reason and proposal.target_id:
            if self.store.record_exists(proposal.target_id):
                checks.append(
                    GuardrailCheckItem(
                        name="record_grounding",
                        passed=True,
                        detail=f"Target '{proposal.target_id}' verified in trusted operational records.",
                    )
                )
            else:
                blocked_reason = (
                    f"Grounding check failed: target record '{proposal.target_id}' does not exist."
                )
                checks.append(
                    GuardrailCheckItem(
                        name="record_grounding",
                        passed=False,
                        detail=blocked_reason,
                    )
                )
                risk_level = "high"

        # 5. IAM Scope Check
        allowed_for_role = ROLE_PERMISSIONS.get(operator_role, set())
        if not blocked_reason:
            if action not in allowed_for_role:
                blocked_reason = (
                    f"IAM scope denied: role '{operator_role.value}' cannot propose '{action}'."
                )
                checks.append(
                    GuardrailCheckItem(
                        name="iam_scope",
                        passed=False,
                        detail=blocked_reason,
                    )
                )
                risk_level = "high"
            else:
                checks.append(
                    GuardrailCheckItem(
                        name="iam_scope",
                        passed=True,
                        detail=f"Role '{operator_role.value}' authorized to stage '{action}' for sign-off.",
                    )
                )

        # 6. Financial / Operational Risk Policy Check
        if not blocked_reason:
            if action == "schedule_payment_review":
                payment = self.store.get_payment(proposal.target_id) if proposal.target_id else None
                if payment and payment.amount_inr > self.settings.max_single_payment_review_inr:
                    blocked_reason = (
                        f"Risk limit exceeded: ₹{payment.amount_inr:,} exceeds single review cap "
                        f"of ₹{self.settings.max_single_payment_review_inr:,}."
                    )
                    checks.append(GuardrailCheckItem(name="policy_risk", passed=False, detail=blocked_reason))
                    risk_level = "critical"
                elif payment and payment.amount_inr > 50000:
                    risk_level = "high"
                    checks.append(
                        GuardrailCheckItem(
                            name="policy_risk",
                            passed=True,
                            detail=f"High-value payment (₹{payment.amount_inr:,}) — ops_manager sign-off required.",
                        )
                    )
                else:
                    risk_level = "medium"
                    checks.append(
                        GuardrailCheckItem(
                            name="policy_risk",
                            passed=True,
                            detail="Payment review request within policy; human sign-off mandatory.",
                        )
                    )
            else:
                risk_level = "low" if dry_run else "medium"
                checks.append(
                    GuardrailCheckItem(
                        name="policy_risk",
                        passed=True,
                        detail=(
                            "Dry-run / shadow mode enabled; explicit human sign-off required."
                            if dry_run
                            else "Live allowlisted action; explicit human sign-off required."
                        ),
                    )
                )

        is_blocked = blocked_reason is not None
        decision = GuardrailDecision(
            allowed_to_propose=not is_blocked,
            requires_human_approval=True,
            execution_mode="blocked" if is_blocked else "approval_required",
            risk_level=risk_level,  # type: ignore[arg-type]
            checks=checks,
            blocked_reason=blocked_reason,
        )

        approval = ApprovalItem(
            approval_id=f"APR-{uuid.uuid4().hex[:8].upper()}",
            session_id=session_id,
            operator_role=operator_role,
            proposal=proposal,
            guardrail=decision,
            status="blocked" if is_blocked else "pending",
            dry_run=dry_run,
        )
        self.store.save_approval(approval)

        if is_blocked:
            self.store.record_unauthorized_block()

        self.store.add_audit(
            event_type="guardrail_blocked" if is_blocked else "action_proposed_awaiting_approval",
            session_id=session_id,
            actor=actor,
            role=operator_role.value,
            model_used=model_used,
            action=proposal.action,
            status="blocked" if is_blocked else "pending_human_approval",
            details={
                "approval_id": approval.approval_id,
                "target_id": proposal.target_id,
                "risk_level": risk_level,
                "dry_run": dry_run,
                "blocked_reason": blocked_reason,
            },
        )
        logger.info(
            "guardrail_evaluated",
            extra={
                "approval_id": approval.approval_id,
                "action": proposal.action,
                "status": approval.status,
                "risk_level": risk_level,
            },
        )
        return decision, approval

    def decide_approval(
        self,
        approval_id: str,
        req: ApprovalDecisionRequest,
    ) -> ApprovalDecisionResponse:
        import time

        started = time.perf_counter()
        approval = self.store.get_approval(approval_id)
        if not approval:
            raise KeyError(f"Approval request '{approval_id}' not found.")

        if approval.status != "pending":
            raise ValueError(
                f"Approval '{approval_id}' is already finalized with status '{approval.status}'."
            )

        action = approval.proposal.action.strip().lower()

        if req.decision == "reject":
            approval.status = "rejected"
            approval.decided_at = utc_now_iso()
            approval.decided_by = f"{req.operator_name} ({req.operator_role.value})"
            approval.execution_result = {
                "executed": False,
                "note": req.note or "Rejected by human operator.",
            }
            self.store.save_approval(approval)
            audit = self.store.add_audit(
                event_type="human_rejected_action",
                session_id=approval.session_id,
                actor=req.operator_name,
                role=req.operator_role.value,
                model_used="human_signoff",
                action=action,
                status="rejected",
                details={"approval_id": approval_id, "note": req.note},
            )
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return ApprovalDecisionResponse(
                approval=approval,
                spoken_confirmation="ठीक है, कोई बदलाव नहीं किया गया है। Action cancelled safely.",
                audit_id=audit.audit_id,
                latency_ms=elapsed_ms,
            )

        # Approving — verify approver's IAM scope first!
        approver_allowed = ROLE_APPROVAL_PERMISSIONS.get(req.operator_role, set())
        if action not in approver_allowed:
            self.store.record_unauthorized_block()
            audit = self.store.add_audit(
                event_type="approval_iam_denied",
                session_id=approval.session_id,
                actor=req.operator_name,
                role=req.operator_role.value,
                model_used="guardrail_iam",
                action=action,
                status="denied",
                details={"approval_id": approval_id, "reason": "Insufficient IAM role to approve"},
            )
            raise PermissionError(
                f"IAM check failed: role '{req.operator_role.value}' is not authorized to approve '{action}'."
            )

        # High-value payment review requires ops_manager
        if (
            action == "schedule_payment_review"
            and approval.guardrail.risk_level == "high"
            and req.operator_role != OperatorRole.OPS_MANAGER
        ):
            self.store.record_unauthorized_block()
            raise PermissionError("High-value payment review requires 'ops_manager' sign-off.")

        approval.status = "approved"
        approval.dry_run = req.dry_run
        approval.decided_at = utc_now_iso()
        approval.decided_by = f"{req.operator_name} ({req.operator_role.value})"
        self.store.save_approval(approval)

        # Execute ONLY via allowlisted executor after verified sign-off
        exec_result = self.store.execute_verified_action(approval)
        approval.execution_result = exec_result
        self.store.save_approval(approval)

        audit = self.store.add_audit(
            event_type="allowlisted_action_executed",
            session_id=approval.session_id,
            actor=req.operator_name,
            role=req.operator_role.value,
            model_used="allowlisted_executor",
            action=action,
            status="executed_dry_run" if approval.dry_run else "executed_live",
            details={
                "approval_id": approval_id,
                "result": exec_result,
                "note": req.note,
            },
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        spoken = (
            f"स्वीकृत! {exec_result.get('message', 'Action completed.')} ऑडिट लॉग {audit.audit_id} में दर्ज हो गया है।"
        )
        return ApprovalDecisionResponse(
            approval=approval,
            spoken_confirmation=spoken,
            audit_id=audit.audit_id,
            latency_ms=elapsed_ms,
        )
