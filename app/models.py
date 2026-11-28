from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class OperatorRole(str, Enum):
    VIEWER = "viewer"
    OPS_OPERATOR = "ops_operator"
    OPS_MANAGER = "ops_manager"


class LanguageCode(str, Enum):
    HI = "hi-IN"
    EN = "en-IN"
    BILINGUAL = "hi-en"


class SupplierPayment(BaseModel):
    id: str
    supplier_name: str
    supplier_hindi: str
    invoice_id: str
    amount_inr: int
    due_date: str
    status: Literal["pending_review", "scheduled_for_review", "flagged"] = "pending_review"
    risk_level: Literal["low", "medium", "high"] = "low"
    notes: str = ""


class OpsAlert(BaseModel):
    id: str
    category: Literal["finance", "logistics", "inventory", "cold_chain"]
    severity: Literal["low", "medium", "high"]
    title: str
    title_hi: str
    detail: str
    location: str
    created_at: str
    status: Literal["open", "escalated", "resolved"] = "open"


class TicketRecord(BaseModel):
    id: str
    title: str
    category: str
    priority: Literal["low", "medium", "high"]
    linked_record_id: str | None = None
    dry_run: bool = True
    created_by_approval_id: str
    created_at: str = Field(default_factory=utc_now_iso)


class ProposedToolIntent(BaseModel):
    """Structured tool proposal emitted by the reasoning model. Never self-executes."""

    action: str = Field(..., description="Proposed action name (validated against allowlist).")
    target_id: str | None = Field(default=None, description="Referenced trusted record ID, e.g. PAY-101 or ALT-201.")
    summary: str = Field(..., description="Short English summary of the proposed action.")
    summary_hi: str = Field(default="", description="Short Hindi summary of the proposed action.")
    parameters: dict[str, Any] = Field(default_factory=dict)
    reason: str = Field(default="", description="Why the model proposed this action.")


class GuardrailCheckItem(BaseModel):
    name: str
    passed: bool
    detail: str


class GuardrailDecision(BaseModel):
    allowed_to_propose: bool
    requires_human_approval: bool = True
    execution_mode: Literal["read_only", "approval_required", "blocked"]
    risk_level: Literal["low", "medium", "high", "critical"] = "low"
    checks: list[GuardrailCheckItem] = Field(default_factory=list)
    blocked_reason: str | None = None


class ApprovalItem(BaseModel):
    approval_id: str
    session_id: str
    operator_role: OperatorRole
    proposal: ProposedToolIntent
    guardrail: GuardrailDecision
    status: Literal["pending", "approved", "rejected", "blocked"] = "pending"
    dry_run: bool = True
    created_at: str = Field(default_factory=utc_now_iso)
    decided_at: str | None = None
    decided_by: str | None = None
    execution_result: dict[str, Any] | None = None


class AuditEntry(BaseModel):
    audit_id: str
    timestamp: str = Field(default_factory=utc_now_iso)
    event_type: str
    session_id: str
    actor: str
    role: str
    model_used: str
    action: str
    status: str
    details: dict[str, Any] = Field(default_factory=dict)


class IntentClassification(BaseModel):
    """Fast subtask output produced by Gemini 4 Hydrogen."""

    intent: Literal[
        "morning_recap",
        "check_payments",
        "check_alerts",
        "whats_changed",
        "propose_ticket",
        "propose_payment_review",
        "propose_remediation_dry_run",
        "unauthorized_write_attempt",
        "general_ops_query",
    ]
    detected_language: Literal["hi", "en", "hinglish"] = "hinglish"
    entities: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)


class ChatRequest(BaseModel):
    session_id: str = Field(default="default-session", min_length=1, max_length=100)
    message: str = Field(..., min_length=1, max_length=2000)
    language: LanguageCode = LanguageCode.HI
    operator_role: OperatorRole = OperatorRole.OPS_MANAGER
    operator_name: str = "Aarav (Ops Lead)"
    dry_run: bool = True
    interrupted_previous: bool = False


class ChatResponse(BaseModel):
    session_id: str
    reply_text: str
    reply_spoken: str
    reply_english: str
    citations: list[str] = Field(default_factory=list)
    intent: IntentClassification
    execution_mode: Literal["read_only", "approval_required", "blocked"]
    approval_item: ApprovalItem | None = None
    guardrail_decision: GuardrailDecision | None = None
    model_routing: dict[str, str] = Field(default_factory=dict)
    latency_ms: int
    live_ai_mode: bool


class RecapResponse(BaseModel):
    scheduled_time: str = "08:00"
    language: LanguageCode
    headline_hi: str
    headline_en: str
    spoken_recap: str
    pending_payment_count: int
    pending_payment_total_inr: int
    high_severity_alert_count: int
    citations: list[str]
    suggested_action_prompt: str
    model_used: str
    latency_ms: int
    live_ai_mode: bool


class ApprovalDecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    operator_name: str = "Aarav (Ops Lead)"
    operator_role: OperatorRole = OperatorRole.OPS_MANAGER
    note: str = ""
    dry_run: bool = True


class ApprovalDecisionResponse(BaseModel):
    approval: ApprovalItem
    spoken_confirmation: str
    audit_id: str
    latency_ms: int
