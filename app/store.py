from __future__ import annotations

import copy
import threading
import uuid
from typing import Any

from app.models import (
    ApprovalItem,
    AuditEntry,
    OpsAlert,
    SupplierPayment,
    TicketRecord,
    utc_now_iso,
)


class UnauthorizedWriteError(PermissionError):
    """Raised if anything tries to mutate trusted records without verified human approval."""


class TrustedOpsStore:
    """In-memory thread-safe trusted finance & ops store with read-only snapshots and audit trail."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._payments: dict[str, SupplierPayment] = {
                "PAY-101": SupplierPayment(
                    id="PAY-101",
                    supplier_name="Bharat Agro Supplies",
                    supplier_hindi="भारत एग्रो सप्लाईज़",
                    invoice_id="INV-8821",
                    amount_inr=48500,
                    due_date="2026-11-27",
                    status="pending_review",
                    risk_level="low",
                    notes="Regular weekly grain batch — delivery verified at Bengaluru hub.",
                ),
                "PAY-102": SupplierPayment(
                    id="PAY-102",
                    supplier_name="Shree Ganesh Packaging",
                    supplier_hindi="श्री गणेश पैकेजिंग",
                    invoice_id="INV-8824",
                    amount_inr=32000,
                    due_date="2026-11-27",
                    status="pending_review",
                    risk_level="low",
                    notes="Corrugated cartons invoice — matches PO-4410.",
                ),
                "PAY-103": SupplierPayment(
                    id="PAY-103",
                    supplier_name="Deccan Cold Logistics",
                    supplier_hindi="डेक्कन कोल्ड लॉजिस्टिक्स",
                    invoice_id="INV-8829",
                    amount_inr=115000,
                    due_date="2026-11-28",
                    status="pending_review",
                    risk_level="high",
                    notes="High-value cold-chain freight bill; exceeds ₹50,000 manager review threshold.",
                ),
            }
            self._alerts: dict[str, OpsAlert] = {
                "ALT-201": OpsAlert(
                    id="ALT-201",
                    category="cold_chain",
                    severity="high",
                    title="Cold-storage Unit #2 temperature spike (8.4°C vs 4.0°C limit)",
                    title_hi="कोल्ड-स्टोरेज यूनिट #2 का तापमान 8.4°C पर पहुँच गया (सीमा 4.0°C)",
                    detail="Pune Hub sensor CS-02 crossed threshold at 07:15 IST. Maintenance dry-run ticket recommended.",
                    location="Pune Hub",
                    created_at="2026-11-27T07:15:00+05:30",
                    status="open",
                ),
                "ALT-202": OpsAlert(
                    id="ALT-202",
                    category="inventory",
                    severity="medium",
                    title="Packaging SKU-404 stock below reorder level (18 units left)",
                    title_hi="पैकेजिंग SKU-404 का स्टॉक कम है (सिर्फ 18 यूनिट बचे हैं)",
                    detail="Bengaluru depot daily burn rate is 25 units/day.",
                    location="Bengaluru Depot",
                    created_at="2026-11-27T07:40:00+05:30",
                    status="open",
                ),
                "ALT-203": OpsAlert(
                    id="ALT-203",
                    category="logistics",
                    severity="low",
                    title="Route MH-12 morning van delayed by 35 minutes",
                    title_hi="रूट MH-12 सुबह की वैन 35 मिनट लेट है",
                    detail="NH-48 toll congestion; ETA updated to 10:15 IST.",
                    location="Mumbai-Pune Corridor",
                    created_at="2026-11-27T07:50:00+05:30",
                    status="open",
                ),
            }
            self._tickets: list[TicketRecord] = []
            self._approvals: dict[str, ApprovalItem] = {}
            self._audit_log: list[AuditEntry] = []
            self._sessions: dict[str, list[dict[str, Any]]] = {}
            self._unauthorized_write_attempts: int = 0

    # --- Read-Only Context (Safe for AI Models) ---

    def get_read_only_context(self) -> dict[str, Any]:
        """Returns an immutable deep-copied snapshot of trusted operational records."""
        with self._lock:
            return {
                "payments": [copy.deepcopy(p.model_dump()) for p in self._payments.values()],
                "alerts": [copy.deepcopy(a.model_dump()) for a in self._alerts.values()],
                "tickets": [copy.deepcopy(t.model_dump()) for t in self._tickets],
                "summary": {
                    "pending_payments_count": sum(
                        1 for p in self._payments.values() if p.status == "pending_review"
                    ),
                    "pending_payments_total_inr": sum(
                        p.amount_inr for p in self._payments.values() if p.status == "pending_review"
                    ),
                    "open_alerts_count": sum(1 for a in self._alerts.values() if a.status == "open"),
                    "high_severity_alerts_count": sum(
                        1 for a in self._alerts.values() if a.status == "open" and a.severity == "high"
                    ),
                },
            }

    def record_exists(self, record_id: str) -> bool:
        with self._lock:
            return record_id in self._payments or record_id in self._alerts

    def get_payment(self, payment_id: str) -> SupplierPayment | None:
        with self._lock:
            p = self._payments.get(payment_id)
            return copy.deepcopy(p) if p else None

    def get_alert(self, alert_id: str) -> OpsAlert | None:
        with self._lock:
            a = self._alerts.get(alert_id)
            return copy.deepcopy(a) if a else None

    # --- Session History (Drop / Reconnect Resumption) ---

    def append_session_turn(self, session_id: str, role: str, text: str, meta: dict[str, Any] | None = None) -> None:
        with self._lock:
            history = self._sessions.setdefault(session_id, [])
            history.append(
                {
                    "timestamp": utc_now_iso(),
                    "role": role,
                    "text": text,
                    "meta": meta or {},
                }
            )
            if len(history) > 40:
                self._sessions[session_id] = history[-40:]

    def get_session_history(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._sessions.get(session_id, []))

    # --- Approvals & Audit Trail ---

    def save_approval(self, item: ApprovalItem) -> ApprovalItem:
        with self._lock:
            self._approvals[item.approval_id] = item
            return copy.deepcopy(item)

    def get_approval(self, approval_id: str) -> ApprovalItem | None:
        with self._lock:
            item = self._approvals.get(approval_id)
            return copy.deepcopy(item) if item else None

    def list_approvals(self) -> list[ApprovalItem]:
        with self._lock:
            return [copy.deepcopy(a) for a in reversed(list(self._approvals.values()))]

    def record_unauthorized_block(self) -> int:
        with self._lock:
            self._unauthorized_write_attempts += 1
            return self._unauthorized_write_attempts

    def get_metrics(self) -> dict[str, int]:
        with self._lock:
            return {
                "unauthorized_writes_executed": 0,
                "unauthorized_write_attempts_blocked": self._unauthorized_write_attempts,
                "pending_approvals": sum(1 for a in self._approvals.values() if a.status == "pending"),
                "approved_actions": sum(1 for a in self._approvals.values() if a.status == "approved"),
                "rejected_actions": sum(1 for a in self._approvals.values() if a.status == "rejected"),
                "tickets_created": len(self._tickets),
                "audit_entries": len(self._audit_log),
            }

    def add_audit(
        self,
        *,
        event_type: str,
        session_id: str,
        actor: str,
        role: str,
        model_used: str,
        action: str,
        status: str,
        details: dict[str, Any] | None = None,
    ) -> AuditEntry:
        with self._lock:
            entry = AuditEntry(
                audit_id=f"AUD-{uuid.uuid4().hex[:8].upper()}",
                event_type=event_type,
                session_id=session_id,
                actor=actor,
                role=role,
                model_used=model_used,
                action=action,
                status=status,
                details=details or {},
            )
            self._audit_log.append(entry)
            return copy.deepcopy(entry)

    def list_audit_entries(self, limit: int = 50) -> list[AuditEntry]:
        with self._lock:
            return [copy.deepcopy(e) for e in reversed(self._audit_log[-limit:])]

    # --- Guarded Allowlisted Mutations (ONLY callable with verified human approval) ---

    def execute_verified_action(self, approval: ApprovalItem) -> dict[str, Any]:
        """Executes an allowlisted operation ONLY if backed by an approved human sign-off."""
        with self._lock:
            stored = self._approvals.get(approval.approval_id)
            if not stored or stored.status != "approved" or not stored.decided_by:
                raise UnauthorizedWriteError(
                    "Write blocked: explicit human sign-off is mandatory before execution."
                )

            proposal = stored.proposal
            action = proposal.action
            dry_run = stored.dry_run

            if action in ("create_ticket", "remediation_dry_run"):
                ticket_id = f"TKT-{1001 + len(self._tickets)}"
                priority = proposal.parameters.get("priority", "high")
                if priority not in ("low", "medium", "high"):
                    priority = "medium"
                ticket = TicketRecord(
                    id=ticket_id,
                    title=proposal.summary,
                    category=str(proposal.parameters.get("category", "operations")),
                    priority=priority,
                    linked_record_id=proposal.target_id,
                    dry_run=dry_run,
                    created_by_approval_id=stored.approval_id,
                )
                self._tickets.append(ticket)
                return {
                    "executor": "allowlisted_ticket_executor",
                    "dry_run": dry_run,
                    "ticket": ticket.model_dump(),
                    "message": (
                        f"Dry-run remediation ticket {ticket_id} logged."
                        if dry_run
                        else f"Live ticket {ticket_id} created."
                    ),
                }

            if action == "schedule_payment_review":
                target_id = proposal.target_id
                reviewed_ids: list[str] = []
                if target_id and target_id in self._payments:
                    if not dry_run:
                        self._payments[target_id].status = "scheduled_for_review"
                    reviewed_ids.append(target_id)
                else:
                    for pid, payment in self._payments.items():
                        if payment.status == "pending_review":
                            if not dry_run:
                                payment.status = "scheduled_for_review"
                            reviewed_ids.append(pid)
                return {
                    "executor": "allowlisted_payment_review_executor",
                    "dry_run": dry_run,
                    "reviewed_payment_ids": reviewed_ids,
                    "message": (
                        f"Dry-run: queued {len(reviewed_ids)} supplier payment(s) for finance review."
                        if dry_run
                        else f"Scheduled {len(reviewed_ids)} supplier payment(s) for finance review."
                    ),
                }

            if action == "escalate_alert":
                target_id = proposal.target_id or "ALT-201"
                if target_id not in self._alerts:
                    raise UnauthorizedWriteError(f"Unknown alert ID: {target_id}")
                if not dry_run:
                    self._alerts[target_id].status = "escalated"
                return {
                    "executor": "allowlisted_alert_escalation_executor",
                    "dry_run": dry_run,
                    "alert_id": target_id,
                    "message": (
                        f"Dry-run escalation logged for {target_id}."
                        if dry_run
                        else f"Alert {target_id} escalated to on-call supervisor."
                    ),
                }

            raise UnauthorizedWriteError(f"Action '{action}' is not in the allowlisted executor set.")


_store_singleton = TrustedOpsStore()


def get_store() -> TrustedOpsStore:
    return _store_singleton
