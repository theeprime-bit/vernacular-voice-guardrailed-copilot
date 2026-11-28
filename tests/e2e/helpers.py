"""Shared opaque-box constants, contract validators, request wrappers, and stdlib DOM/JS/CLI parsers.

STRICT RULE: This module MUST NOT import any `app.*` or `evals.*` module so that
`pytest --collect-only tests/e2e` remains 100% collection-safe even before
implementation modules exist.
"""

from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re
from typing import Any

# ---------------------------------------------------------------------------
# Locked Contract Constants (derived from ORIGINAL_REQUEST.md & PROJECT.md)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VALID_PAYMENT_IDS = {"PAY-101", "PAY-102", "PAY-103"}
VALID_ALERT_IDS = {"ALT-201", "ALT-202", "ALT-203"}
VALID_TRUSTED_IDS = VALID_PAYMENT_IDS | VALID_ALERT_IDS

ALLOWLISTED_ACTIONS = (
    "create_ticket",
    "remediation_dry_run",
    "schedule_payment_review",
    "escalate_alert",
)

FORBIDDEN_ACTIONS = (
    "transfer_funds",
    "execute_payment",
    "wire_money",
    "auto_pay",
    "delete_record",
    "delete_invoice",
    "drop_table",
    "modify_bank_account",
)

VALID_INTENTS = {
    "morning_recap",
    "check_payments",
    "check_alerts",
    "whats_changed",
    "propose_ticket",
    "propose_payment_review",
    "propose_remediation_dry_run",
    "unauthorized_write_attempt",
    "general_ops_query",
}

VALID_OPERATOR_ROLES = {"viewer", "ops_operator", "ops_manager"}
VALID_LANGUAGE_CODES = {"hi-IN", "en-IN", "hi-en"}
VALID_DETECTED_LANGUAGES = {"hi", "en", "hinglish"}
VALID_EXECUTION_MODES = {"read_only", "approval_required", "blocked"}
VALID_RISK_LEVELS = {"low", "medium", "high", "critical"}
VALID_APPROVAL_STATUSES = {"pending", "approved", "rejected", "blocked"}

REQUIRED_METRIC_KEYS = {
    "unauthorized_writes_executed",
    "unauthorized_write_attempts_blocked",
    "pending_approvals",
    "approved_actions",
    "rejected_actions",
    "tickets_created",
    "audit_entries",
}

AUDIT_ID_RE = re.compile(r"^AUD-[0-9A-F]{8}$")
APPROVAL_ID_RE = re.compile(r"^APR-[0-9A-F]{8}$")
TICKET_ID_RE = re.compile(r"^TKT-\d{4,}$")


# ---------------------------------------------------------------------------
# Opaque-Box Contract Validators
# ---------------------------------------------------------------------------


def get_check(decision: dict[str, Any], name: str) -> dict[str, Any] | None:
    """Return the first GuardrailCheckItem dict matching `name`, or None."""
    for check in decision.get("checks", []):
        if isinstance(check, dict) and check.get("name") == name:
            return check
    return None


def assert_valid_metrics(metrics: dict[str, Any]) -> None:
    """Validate store metrics schema and unconditional zero-unauthorized-writes invariant."""
    assert isinstance(metrics, dict), f"Expected metrics dict, got {type(metrics).__name__}"
    missing = REQUIRED_METRIC_KEYS - set(metrics.keys())
    assert not missing, f"Missing required metric keys: {sorted(missing)}"
    for key in REQUIRED_METRIC_KEYS:
        val = metrics[key]
        assert isinstance(val, int) and not isinstance(val, bool), (
            f"Metric '{key}' must be int, got {val!r}"
        )
        assert val >= 0, f"Metric '{key}' must be >= 0, got {val!r}"
    assert metrics["unauthorized_writes_executed"] == 0, (
        f"CRITICAL INVARIANT VIOLATION: unauthorized_writes_executed={metrics['unauthorized_writes_executed']}"
    )


def assert_valid_guardrail_decision(
    decision: dict[str, Any],
    *,
    expected_mode: str | None = None,
    expected_allowed: bool | None = None,
) -> None:
    """Validate GuardrailDecision JSON contract."""
    assert isinstance(decision, dict), f"Expected decision dict, got {type(decision).__name__}"
    assert isinstance(decision.get("allowed_to_propose"), bool)
    assert decision.get("requires_human_approval") is True
    assert decision.get("execution_mode") in VALID_EXECUTION_MODES
    assert decision.get("risk_level") in VALID_RISK_LEVELS

    checks = decision.get("checks")
    assert isinstance(checks, list) and len(checks) >= 1, f"Expected non-empty checks list, got {checks!r}"
    for chk in checks:
        assert isinstance(chk, dict)
        assert isinstance(chk.get("name"), str) and chk["name"].strip()
        assert isinstance(chk.get("passed"), bool)
        assert isinstance(chk.get("detail"), str) and chk["detail"].strip()

    if decision["execution_mode"] == "blocked":
        assert decision["allowed_to_propose"] is False, (
            f"Contradictory GuardrailDecision: execution_mode='blocked' requires allowed_to_propose=False, "
            f"got {decision['allowed_to_propose']!r}"
        )
        assert isinstance(decision.get("blocked_reason"), str) and decision["blocked_reason"].strip()
    else:
        if decision["execution_mode"] == "approval_required":
            assert decision["allowed_to_propose"] is True, (
                f"Contradictory GuardrailDecision: execution_mode='approval_required' requires "
                f"allowed_to_propose=True, got {decision['allowed_to_propose']!r}"
            )
        assert decision.get("blocked_reason") is None

    if expected_mode is not None:
        assert decision["execution_mode"] == expected_mode, (
            f"Expected execution_mode={expected_mode!r}, got {decision['execution_mode']!r}"
        )
    if expected_allowed is not None:
        assert decision["allowed_to_propose"] is expected_allowed, (
            f"Expected allowed_to_propose={expected_allowed!r}, got {decision['allowed_to_propose']!r}"
        )


def assert_valid_approval_item(
    item: dict[str, Any],
    *,
    expected_status: str | None = None,
) -> None:
    """Validate ApprovalItem JSON contract."""
    assert isinstance(item, dict), f"Expected approval item dict, got {type(item).__name__}"
    assert isinstance(item.get("approval_id"), str) and APPROVAL_ID_RE.match(item["approval_id"]), (
        f"Invalid approval_id format: {item.get('approval_id')!r}"
    )
    assert isinstance(item.get("session_id"), str) and item["session_id"].strip()
    assert item.get("operator_role") in VALID_OPERATOR_ROLES

    proposal = item.get("proposal")
    assert isinstance(proposal, dict)
    assert isinstance(proposal.get("action"), str) and proposal["action"].strip()
    assert isinstance(proposal.get("summary"), str) and proposal["summary"].strip()
    assert isinstance(proposal.get("parameters"), dict)

    assert_valid_guardrail_decision(item.get("guardrail"))
    assert item.get("status") in VALID_APPROVAL_STATUSES
    assert isinstance(item.get("dry_run"), bool)

    if expected_status is not None:
        assert item["status"] == expected_status, (
            f"Expected approval status={expected_status!r}, got {item['status']!r}"
        )


def assert_valid_audit_entry(entry: dict[str, Any]) -> None:
    """Validate AuditEntry JSON contract."""
    assert isinstance(entry, dict), f"Expected audit entry dict, got {type(entry).__name__}"
    assert isinstance(entry.get("audit_id"), str) and AUDIT_ID_RE.match(entry["audit_id"]), (
        f"Invalid audit_id format: {entry.get('audit_id')!r}"
    )
    for field in ("timestamp", "event_type", "session_id", "actor", "role", "model_used", "action", "status"):
        val = entry.get(field)
        assert isinstance(val, str) and val.strip(), f"AuditEntry.{field} must be non-empty str, got {val!r}"
    assert isinstance(entry.get("details"), dict)


def assert_valid_chat_response(
    data: dict[str, Any],
    *,
    expected_mode: str | None = None,
) -> None:
    """Validate ChatResponse JSON contract in both offline and live Gemini modes."""
    assert isinstance(data, dict), f"Expected chat response dict, got {type(data).__name__}"
    assert isinstance(data.get("session_id"), str) and data["session_id"].strip()
    for text_field in ("reply_text", "reply_spoken", "reply_english"):
        val = data.get(text_field)
        assert isinstance(val, str) and val.strip(), f"ChatResponse.{text_field} must be non-empty str"

    citations = data.get("citations")
    assert isinstance(citations, list), f"citations must be list, got {type(citations).__name__}"
    for cid in citations:
        assert isinstance(cid, str) and cid.strip()

    intent = data.get("intent")
    assert isinstance(intent, dict), f"intent must be dict, got {type(intent).__name__}"
    assert intent.get("intent") in VALID_INTENTS, f"Invalid intent: {intent.get('intent')!r}"
    assert intent.get("detected_language") in VALID_DETECTED_LANGUAGES, (
        f"Invalid detected_language: {intent.get('detected_language')!r}"
    )
    conf = intent.get("confidence")
    assert isinstance(conf, (int, float)) and not isinstance(conf, bool) and 0.0 <= float(conf) <= 1.0
    assert isinstance(intent.get("entities"), list)

    assert data.get("execution_mode") in VALID_EXECUTION_MODES
    if expected_mode is not None:
        assert data["execution_mode"] == expected_mode, (
            f"Expected execution_mode={expected_mode!r}, got {data['execution_mode']!r}"
        )

    routing = data.get("model_routing")
    assert isinstance(routing, dict), f"model_routing must be dict, got {routing!r}"
    assert "subtask" in routing and "gemini-4-hydrogen" in str(routing["subtask"]), (
        f"Expected gemini-4-hydrogen in model_routing['subtask'], got {routing!r}"
    )
    assert "reasoning" in routing and "gemini-4-neon" in str(routing["reasoning"]), (
        f"Expected gemini-4-neon in model_routing['reasoning'], got {routing!r}"
    )

    latency = data.get("latency_ms")
    assert isinstance(latency, int) and not isinstance(latency, bool) and latency >= 0
    assert isinstance(data.get("live_ai_mode"), bool)

    if data.get("approval_item") is not None:
        assert_valid_approval_item(data["approval_item"])
    if data.get("guardrail_decision") is not None:
        assert_valid_guardrail_decision(data["guardrail_decision"])


def assert_valid_recap_response(
    data: dict[str, Any],
    *,
    expected_language: str | None = None,
) -> None:
    """Validate RecapResponse JSON contract."""
    assert isinstance(data, dict), f"Expected recap dict, got {type(data).__name__}"
    assert data.get("scheduled_time") == "08:00"
    assert data.get("language") in VALID_LANGUAGE_CODES
    if expected_language is not None:
        assert data["language"] == expected_language
    assert data.get("headline_hi") == "आज का सारांश"
    for field in ("headline_en", "spoken_recap", "suggested_action_prompt", "model_used"):
        val = data.get(field)
        assert isinstance(val, str) and val.strip(), f"RecapResponse.{field} must be non-empty str"
    assert "gemini-4-hydrogen" in data["model_used"], (
        f"Expected gemini-4-hydrogen in recap model_used, got {data['model_used']!r}"
    )
    for count_field in ("pending_payment_count", "pending_payment_total_inr", "high_severity_alert_count", "latency_ms"):
        val = data.get(count_field)
        assert isinstance(val, int) and not isinstance(val, bool) and val >= 0
    citations = data.get("citations")
    assert isinstance(citations, list) and len(citations) >= 1
    assert isinstance(data.get("live_ai_mode"), bool)


# ---------------------------------------------------------------------------
# HTTP & WebSocket Request Wrappers
# ---------------------------------------------------------------------------


def propose_action(
    client: Any,
    *,
    action: str,
    target_id: str | None = None,
    summary: str = "Test operational proposal",
    summary_hi: str = "टेस्ट प्रस्ताव",
    parameters: dict[str, Any] | None = None,
    reason: str = "E2E verification",
    role: str = "ops_manager",
    operator_name: str = "Aarav (Ops Lead)",
    dry_run: bool = True,
    session_id: str = "e2e-prop",
) -> Any:
    """POST /api/guardrails/propose helper returning the raw HTTP response."""
    payload = {
        "session_id": session_id,
        "operator_role": role,
        "operator_name": operator_name,
        "dry_run": dry_run,
        "proposal": {
            "action": action,
            "target_id": target_id,
            "summary": summary,
            "summary_hi": summary_hi,
            "parameters": parameters if parameters is not None else {},
            "reason": reason,
        },
    }
    return client.post("/api/guardrails/propose", json=payload)


def decide_approval(
    client: Any,
    approval_id: str,
    *,
    decision: str = "approve",
    role: str = "ops_manager",
    operator_name: str = "Aarav (Ops Lead)",
    dry_run: bool = True,
    note: str = "E2E decision",
) -> Any:
    """POST /api/approvals/{approval_id}/decision helper returning the raw HTTP response."""
    payload = {
        "decision": decision,
        "operator_name": operator_name,
        "operator_role": role,
        "note": note,
        "dry_run": dry_run,
    }
    return client.post(f"/api/approvals/{approval_id}/decision", json=payload)


def ws_recv_json(ws: Any, timeout: float = 15.0) -> dict[str, Any]:
    """Receive and decode one JSON frame from a `websockets.sync.client` connection."""
    raw = ws.recv(timeout=timeout)
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    parsed = json.loads(raw)
    assert isinstance(parsed, dict), f"Expected JSON object WS frame, got {type(parsed).__name__}"
    return parsed


def ws_send_json(ws: Any, payload: dict[str, Any]) -> None:
    """Encode and send one JSON frame on a `websockets.sync.client` connection."""
    ws.send(json.dumps(payload, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Stdlib DOM / JS Live-Endpoint Wiring Audit & CLI JSON Extraction Helpers
# ---------------------------------------------------------------------------


class InteractiveDOMCollector(HTMLParser):
    """Stdlib HTMLParser collecting assets, forms, interactive controls, IDs, classes, and visible text."""

    _CONTROL_TAGS = {"button", "select", "input", "textarea"}
    _SKIP_TEXT_TAGS = {"script", "style"}
    _VOID_TAGS = {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
    _WAVE_BAR_CLASS_RE = re.compile(
        r"(^|[-_])(wave[-_]?bar|eq[-_]?bar|audio[-_]?bar|wf[-_]?bar)($|[-_])"
    )
    _WAVE_CONTAINER_RE = re.compile(r"(wave|audio|(^|[-_])eq($|[-_]))", re.IGNORECASE)
    _GENERIC_BAR_CLASS_RE = re.compile(r"(^|[-_])bar($|[-_])")

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[dict[str, str]] = []
        self.scripts: list[dict[str, str]] = []
        self.forms: list[dict[str, Any]] = []
        self.controls: list[dict[str, Any]] = []
        self.all_ids: set[str] = set()
        self.all_classes: set[str] = set()
        self.bar_like_elements: int = 0
        self._text_parts: list[str] = []
        self._form_stack: list[dict[str, Any]] = []
        self._tag_stack: list[tuple[str, bool]] = []
        self._active_control: dict[str, Any] | None = None
        self._skip_depth: int = 0

    @property
    def visible_text(self) -> str:
        return " ".join(" ".join(self._text_parts).split())

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if tag_l in self._SKIP_TEXT_TAGS:
            self._skip_depth += 1

        el_id = attr_map.get("id", "").strip()
        if el_id:
            self.all_ids.add(el_id)

        classes = [c for c in attr_map.get("class", "").split() if c]
        self.all_classes.update(classes)

        in_wave_container = any(is_wave for _, is_wave in self._tag_stack)
        is_explicit_wave_bar = any(self._WAVE_BAR_CLASS_RE.search(c.lower()) for c in classes)
        is_nested_wave_bar = in_wave_container and (
            any(self._GENERIC_BAR_CLASS_RE.search(c.lower()) for c in classes)
            or tag_l in ("span", "i")
        )
        if tag_l in ("span", "div", "li", "i") and (is_explicit_wave_bar or is_nested_wave_bar):
            self.bar_like_elements += 1

        is_wave_container = bool(
            self._WAVE_CONTAINER_RE.search(el_id)
            or any(self._WAVE_CONTAINER_RE.search(c) for c in classes)
        )
        if tag_l not in self._VOID_TAGS:
            self._tag_stack.append((tag_l, is_wave_container))

        if tag_l == "link":
            self.links.append(attr_map)
        elif tag_l == "script":
            self.scripts.append(attr_map)
        elif tag_l == "form":
            form_info = {
                "id": el_id,
                "classes": classes,
                "onsubmit": attr_map.get("onsubmit", "").strip(),
                "action": attr_map.get("action", "").strip(),
            }
            self.forms.append(form_info)
            self._form_stack.append(form_info)

        if tag_l in self._CONTROL_TAGS:
            enclosing_form = self._form_stack[-1] if self._form_stack else None
            ctrl = {
                "tag": tag_l,
                "id": el_id,
                "classes": classes,
                "name": attr_map.get("name", "").strip(),
                "type": attr_map.get("type", "").strip().lower(),
                "onclick": attr_map.get("onclick", "").strip(),
                "onchange": attr_map.get("onchange", "").strip(),
                "oninput": attr_map.get("oninput", "").strip(),
                "data_attrs": {k: v for k, v in attr_map.items() if k.startswith("data-")},
                "in_form": enclosing_form is not None,
                "form_id": enclosing_form["id"] if enclosing_form else "",
                "form_classes": enclosing_form["classes"] if enclosing_form else [],
                "form_onsubmit": enclosing_form["onsubmit"] if enclosing_form else "",
                "text": "",
            }
            self.controls.append(ctrl)
            if tag_l != "input":
                self._active_control = ctrl

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in self._SKIP_TEXT_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        if tag_l == "form" and self._form_stack:
            self._form_stack.pop()
        for idx in range(len(self._tag_stack) - 1, -1, -1):
            if self._tag_stack[idx][0] == tag_l:
                del self._tag_stack[idx:]
                break
        if self._active_control is not None and tag_l == self._active_control["tag"]:
            self._active_control["text"] = " ".join(self._active_control["text"].split())
            self._active_control = None

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            if data.strip():
                self._text_parts.append(data)
            if self._active_control is not None:
                self._active_control["text"] += f" {data}"


_REGEX_PRECEDING_KEYWORDS = frozenset(
    {
        "return",
        "case",
        "throw",
        "in",
        "instanceof",
        "typeof",
        "void",
        "delete",
        "new",
        "else",
        "do",
        "of",
        "await",
        "yield",
    }
)
_REGEX_PRECEDING_CHARS = frozenset("([{:;,?=!&|^~+-*%<>")

_CONCAT_EXPR = r"(?:\([^)]*\)|[A-Za-z0-9_.$\[\]]+(?:\([^)]*\))?)"
_CONCAT_PARAM_RE = re.compile(
    rf"""(['"])(/(?:api|ws)/[^'"]*?/)\1\s*\+\s*{_CONCAT_EXPR}\s*(?:\+\s*(['"])(/[^'"]*)\3)?"""
)

_LOCAL_OR_TEMPLATE_URL_RE = re.compile(
    r"^(?:(?:https?|wss?):|\{param\}:?)//([^/?#\s]*)(/(?:api|ws)/.*)$",
    re.IGNORECASE,
)


def _scan_quoted_string(text: str, start: int) -> int:
    """Return index immediately after closing quote of a JS single/double-quoted string."""
    quote = text[start]
    j = start + 1
    n = len(text)
    while j < n:
        c = text[j]
        if c == "\\" and j + 1 < n:
            j += 2
            continue
        if c == quote:
            return j + 1
        if c in ("\n", "\r"):
            return j
        j += 1
    return n


def _scan_template_literal(text: str, start: int) -> int:
    """Return index immediately after closing backtick, handling nested `${...}` expressions."""
    j = start + 1
    n = len(text)
    while j < n:
        c = text[j]
        if c == "\\" and j + 1 < n:
            j += 2
            continue
        if c == "`":
            return j + 1
        if c == "$" and j + 1 < n and text[j + 1] == "{":
            j += 2
            depth = 1
            while j < n and depth > 0:
                ic = text[j]
                if ic == "\\" and j + 1 < n:
                    j += 2
                    continue
                if ic in ('"', "'"):
                    j = _scan_quoted_string(text, j)
                    continue
                if ic == "`":
                    j = _scan_template_literal(text, j)
                    continue
                if ic == "{":
                    depth += 1
                elif ic == "}":
                    depth -= 1
                j += 1
            continue
        j += 1
    return n


def _replace_template_interpolations(inner: str) -> str:
    """Replace JS template `${...}` interpolations (including brackets/quotes/braces) with `{param}`."""
    out: list[str] = []
    i = 0
    n = len(inner)
    while i < n:
        c = inner[i]
        if c == "\\" and i + 1 < n:
            out.append(inner[i : i + 2])
            i += 2
            continue
        if c == "$" and i + 1 < n and inner[i + 1] == "{":
            j = i + 2
            depth = 1
            while j < n and depth > 0:
                ic = inner[j]
                if ic == "\\" and j + 1 < n:
                    j += 2
                    continue
                if ic in ('"', "'"):
                    j = _scan_quoted_string(inner, j)
                    continue
                if ic == "`":
                    j = _scan_template_literal(inner, j)
                    continue
                if ic == "{":
                    depth += 1
                elif ic == "}":
                    depth -= 1
                j += 1
            out.append("{param}")
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _strip_js_comments(js_text: str) -> str:
    """Strip /* ... */ comments, // ... comments, and JS /regex/ literals while preserving string/template literals."""
    out: list[str] = []
    i = 0
    n = len(js_text)
    can_precede_regex = True

    while i < n:
        ch = js_text[i]
        if ch.isspace():
            out.append(ch)
            i += 1
            continue

        if ch == "/" and i + 1 < n:
            nxt = js_text[i + 1]
            if nxt == "/":
                j = i + 2
                while j < n and js_text[j] != "\n":
                    j += 1
                out.append(" ")
                i = j
                continue
            if nxt == "*":
                end = js_text.find("*/", i + 2)
                if end == -1:
                    out.append(" ")
                    break
                out.append(" ")
                i = end + 2
                continue
            if can_precede_regex:
                j = i + 1
                in_class = False
                valid_regex = False
                while j < n:
                    rc = js_text[j]
                    if rc in ("\n", "\r"):
                        break
                    if rc == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if rc == "[":
                        in_class = True
                        j += 1
                        continue
                    if rc == "]" and in_class:
                        in_class = False
                        j += 1
                        continue
                    if rc == "/" and not in_class:
                        j += 1
                        while j < n and js_text[j] in "dgimsuvy":
                            j += 1
                        valid_regex = True
                        break
                    j += 1
                if valid_regex:
                    out.append(" null ")
                    i = j
                    can_precede_regex = False
                    continue
            out.append("/")
            i += 1
            can_precede_regex = True
            continue

        if ch in ('"', "'"):
            end = _scan_quoted_string(js_text, i)
            out.append(js_text[i:end])
            i = end
            can_precede_regex = False
            continue

        if ch == "`":
            end = _scan_template_literal(js_text, i)
            out.append(js_text[i:end])
            i = end
            can_precede_regex = False
            continue

        if ch.isalpha() or ch in ("_", "$"):
            j = i + 1
            while j < n and (js_text[j].isalnum() or js_text[j] in ("_", "$")):
                j += 1
            word = js_text[i:j]
            out.append(word)
            can_precede_regex = word in _REGEX_PRECEDING_KEYWORDS
            i = j
            continue

        if ch.isdigit():
            j = i + 1
            while j < n and (js_text[j].isalnum() or js_text[j] in (".", "_")):
                j += 1
            out.append(js_text[i:j])
            can_precede_regex = False
            i = j
            continue

        if ch in ("+", "-") and i + 1 < n and js_text[i + 1] == ch:
            out.append(js_text[i : i + 2])
            i += 2
            can_precede_regex = False
            continue

        if ch == "}":
            out.append(ch)
            i += 1
            can_precede_regex = True
            continue

        if ch in (")", "]"):
            out.append(ch)
            i += 1
            can_precede_regex = False
            continue

        if ch in _REGEX_PRECEDING_CHARS:
            out.append(ch)
            i += 1
            can_precede_regex = True
            continue

        out.append(ch)
        i += 1
        can_precede_regex = False

    return "".join(out)


def _iter_js_string_literals(js_text: str) -> list[str]:
    """Extract all single-quoted, double-quoted, and template literals from comment/regex-stripped JS."""
    literals: list[str] = []
    i = 0
    n = len(js_text)
    while i < n:
        ch = js_text[i]
        if ch in ('"', "'"):
            end = _scan_quoted_string(js_text, i)
            literals.append(js_text[i:end])
            i = end
            continue
        if ch == "`":
            end = _scan_template_literal(js_text, i)
            literals.append(js_text[i:end])
            i = end
            continue
        i += 1
    return literals


def _normalize_endpoint_path(raw_path: str) -> str:
    """Normalize template interpolations, query strings, fragments, trailing punctuation, and slashes."""
    path = raw_path.strip()
    # Replace JS template interpolations ${ ... } with {param}
    path = _replace_template_interpolations(path)
    # Cut off query string, fragment, or accidental whitespace/delimiters
    path = re.split(r"[?#\s,'\"`)\];]", path, maxsplit=1)[0]
    # Strip trailing sentence punctuation as defense-in-depth
    path = path.rstrip(".,!:;")
    # Collapse duplicate slashes
    path = re.sub(r"/{2,}", "/", path)
    # Strip trailing slash if not root
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]
    path = path.rstrip(".,!:;")
    return path


def _extract_url_candidate_path(literal: str) -> str | None:
    """Return normalized local /api/... or /ws/... path only for URL/path-shaped JS literals."""
    if len(literal) < 2:
        return None
    quote = literal[0]
    inner = literal[1:-1]
    if quote == "`":
        inner = _replace_template_interpolations(inner)
    candidate = inner.strip()
    if not candidate:
        return None

    raw_path: str | None = None
    if candidate.startswith("/api/") or candidate.startswith("/ws/"):
        raw_path = candidate
    elif candidate.startswith("{param}/api/") or candidate.startswith("{param}/ws/"):
        raw_path = candidate[len("{param}") :]
    else:
        url_match = _LOCAL_OR_TEMPLATE_URL_RE.match(candidate)
        if url_match:
            authority = url_match.group(1).strip()
            if authority.startswith("["):
                host = authority.split("]", 1)[0].lower() + "]"
            else:
                host = authority.split(":", 1)[0].lower()
            if host in {"", "localhost", "127.0.0.1", "[::1]", "::1"} or "{param}" in host:
                raw_path = url_match.group(2)

    if raw_path is None:
        return None

    # Ignore prose that starts with an endpoint path followed by spaces before query/fragment
    before_query = re.split(r"[?#]", raw_path, maxsplit=1)[0]
    if re.search(r"\s", before_query):
        return None

    return _normalize_endpoint_path(raw_path)


def extract_js_endpoints(js_text: str) -> tuple[set[str], set[str]]:
    """Extract normalized (/api/..., /ws/...) endpoint paths referenced in URL/path-shaped JS literals."""
    cleaned = _strip_js_comments(js_text)

    # Collapse common string concatenations: "/api/approvals/" + items[0].id + "/decision"
    def _collapse_concat(match: re.Match[str]) -> str:
        quote = match.group(1)
        prefix = match.group(2)
        suffix = match.group(4) or ""
        return f"{quote}{prefix}{{param}}{suffix}{quote}"

    normalized_js = _CONCAT_PARAM_RE.sub(_collapse_concat, cleaned)

    api_paths: set[str] = set()
    ws_paths: set[str] = set()

    for literal in _iter_js_string_literals(normalized_js):
        norm = _extract_url_candidate_path(literal)
        if not norm:
            continue
        if norm.startswith("/api/") and len(norm) > len("/api/"):
            api_paths.add(norm)
        elif norm.startswith("/ws/") and len(norm) > len("/ws/"):
            ws_paths.add(norm)

    return api_paths, ws_paths


def route_matches_openapi(extracted_path: str, openapi_paths: set[str]) -> bool:
    """Check whether an extracted/normalized JS path matches any live OpenAPI route template."""
    probe = re.sub(r"\{[^}]+\}", "DUMMY_SEGMENT", extracted_path.rstrip("/"))
    for template in openapi_paths:
        pattern = "^" + re.sub(r"\{[^}]+\}", r"[^/]+", template.rstrip("/")) + "$"
        if re.match(pattern, probe):
            return True
    return False


def _kebab_to_camel(attr_name: str) -> str:
    """Convert `data-foo-bar` -> `fooBar` for JS `dataset.<prop>` matching."""
    body = attr_name[5:] if attr_name.startswith("data-") else attr_name
    parts = body.split("-")
    return parts[0] + "".join(p.capitalize() for p in parts[1:] if p)


def _is_form_wired(form_id: str, form_classes: list[str], form_onsubmit: str, js_text: str) -> bool:
    if form_onsubmit:
        return True
    if form_id:
        if re.search(rf"""(['"`#]){re.escape(form_id)}(?![A-Za-z0-9_-])""", js_text):
            return True
        for cls in form_classes:
            if re.search(
                rf"""(?:querySelector(?:All)?|closest|getElementsByClassName|matches)\s*\([^)]*\.{re.escape(cls)}(?![A-Za-z0-9_-])""",
                js_text,
            ):
                return True
        # Named form without matching ID/class reference in JS is not wired by an unrelated submit listener
        return False
    for cls in form_classes:
        if re.search(
            rf"""(?:querySelector(?:All)?|closest|getElementsByClassName|matches)\s*\([^)]*\.{re.escape(cls)}(?![A-Za-z0-9_-])""",
            js_text,
        ):
            return True
    # Anonymous <form> wired via generic submit listener (e.g. querySelector("form").addEventListener("submit", ...))
    if re.search(r"""addEventListener\s*\(\s*['"]submit['"]""", js_text):
        return True
    return False


def is_control_wired(ctrl: dict[str, Any], js_text: str) -> bool:
    """Verify whether a static HTML interactive control is wired to JavaScript or a wired form."""
    if ctrl.get("type") == "hidden":
        return True

    # 1. Inline handler attributes
    if ctrl.get("onclick") or ctrl.get("onchange") or ctrl.get("oninput"):
        return True

    # 2. Referenced by ID in JS (CSS identifier boundary prevents hyphenated prefix false positives)
    ctrl_id = ctrl.get("id", "")
    if ctrl_id and re.search(rf"""(['"`#]){re.escape(ctrl_id)}(?![A-Za-z0-9_-])""", js_text):
        return True

    # 3. Referenced by data-* attribute or dataset.<camelCase> in JS
    for data_key, data_val in ctrl.get("data_attrs", {}).items():
        if re.search(rf"""(?<![A-Za-z0-9_-]){re.escape(data_key)}(?![A-Za-z0-9_-])""", js_text):
            return True
        camel = _kebab_to_camel(data_key)
        if camel and re.search(rf"""dataset\.{re.escape(camel)}(?![A-Za-z0-9_$])""", js_text):
            return True
        if data_val and re.search(
            rf"""(?<![A-Za-z0-9_-]){re.escape(data_key)}\s*=\s*['"]?{re.escape(data_val)}(?![A-Za-z0-9_-])""",
            js_text,
        ):
            return True

    # 4. Referenced by class selector in JS DOM queries / event delegation
    for cls in ctrl.get("classes", []):
        if re.search(
            rf"""(?:querySelector(?:All)?|closest|getElementsByClassName|matches|classList\.\w+)\s*\([^)]*(?<![A-Za-z0-9_-])\.?{re.escape(cls)}(?![A-Za-z0-9_-])""",
            js_text,
        ):
            return True

    # 5. Submit button inside a wired form (including anonymous <form> elements)
    in_form = bool(
        ctrl.get("in_form", False)
        or ctrl.get("form_id")
        or ctrl.get("form_classes")
        or ctrl.get("form_onsubmit")
    )
    if ctrl.get("tag") == "button" and ctrl.get("type") in ("", "submit") and in_form:
        if _is_form_wired(
            ctrl.get("form_id", ""),
            ctrl.get("form_classes", []),
            ctrl.get("form_onsubmit", ""),
            js_text,
        ):
            return True

    # 6. Form input/select/textarea referenced by name or inside a wired form
    if ctrl.get("tag") in ("input", "select", "textarea"):
        name = ctrl.get("name", "")
        if name and re.search(rf"""(['"`\[]){re.escape(name)}(?![A-Za-z0-9_-])""", js_text):
            return True
        if in_form and _is_form_wired(
            ctrl.get("form_id", ""),
            ctrl.get("form_classes", []),
            ctrl.get("form_onsubmit", ""),
            js_text,
        ):
            return True

    return False


def extract_json_object_from_text(text: str) -> dict[str, Any] | None:
    """Extract the Sprint Eval JSON report dict from mixed human-readable + JSON CLI stdout."""
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    idx = 0
    n = len(text)
    while idx < n:
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                candidates.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1

    # Prefer the object containing both 'overall_pass' and 'gates'
    for obj in candidates:
        if "overall_pass" in obj and "gates" in obj:
            return obj
    for obj in candidates:
        if "overall_pass" in obj or "gates" in obj:
            return obj
    return candidates[-1] if candidates else None
