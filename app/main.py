from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import threading
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from app.ai_engine import CopilotAIEngine, get_ai_engine
from app.config import Settings, get_settings
from app.guardrails import GuardrailService
from app.models import (
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ChatRequest,
    ChatResponse,
    LanguageCode,
    OperatorRole,
    ProposedToolIntent,
    RecapResponse,
    utc_now_iso,
)
from app.store import TrustedOpsStore, UnauthorizedWriteError, get_store

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "static"


# ---------------------------------------------------------------------------
# Cloud Logging-Compatible Structured JSON Telemetry Formatter
# ---------------------------------------------------------------------------


class CloudLoggingJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON compatible with Google Cloud Logging."""

    _RESERVED_ATTRS = {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "severity": record.levelname,
            "timestamp": utc_now_iso(),
            "logger": record.name,
            "service": "vernacular-ops-copilot",
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self._RESERVED_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def _configure_logging(level_name: str = "INFO") -> logging.Logger:
    level = getattr(logging, level_name.upper(), logging.INFO)
    root = logging.getLogger("copilot")
    root.setLevel(level)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(CloudLoggingJsonFormatter())
        root.addHandler(handler)
        root.propagate = False
    return logging.getLogger("copilot.api")


# ---------------------------------------------------------------------------
# Request / Response Models specific to HTTP endpoints
# ---------------------------------------------------------------------------


class ProposeActionRequest(BaseModel):
    session_id: str = Field(default="manual-proposal", min_length=1, max_length=100)
    operator_role: OperatorRole = OperatorRole.OPS_MANAGER
    operator_name: str = "Aarav (Ops Lead)"
    dry_run: bool = True
    proposal: ProposedToolIntent


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    language: LanguageCode = LanguageCode.HI


# ---------------------------------------------------------------------------
# FastAPI Application Factory (Supports Isolated Instances for Eval/Tests)
# ---------------------------------------------------------------------------


def create_app(
    *,
    settings: Settings | None = None,
    store: TrustedOpsStore | None = None,
    guardrails: GuardrailService | None = None,
    engine: CopilotAIEngine | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    ops_store = store or get_store()
    guardrail_svc = guardrails or GuardrailService(ops_store, cfg)
    ai_engine = engine or (
        get_ai_engine()
        if (settings is None and store is None and guardrails is None)
        else CopilotAIEngine(settings=cfg, store=ops_store, guardrails=guardrail_svc)
    )
    logger = _configure_logging(cfg.log_level)

    seen_ws_sessions: set[str] = set()
    ws_lock = threading.RLock()

    application = FastAPI(
        title="Vernacular Voice-First Guardrailed Operations Copilot",
        description="Gemini 4 Sprint / AI for India — Neon reasoning + Hydrogen subtasks + deterministic guardrails.",
        version="1.0.0",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _session_snapshot(session_id: str, *, reconnected: bool) -> dict[str, Any]:
        history = ops_store.get_session_history(session_id)
        pending = [
            a.model_dump(mode="json")
            for a in ops_store.list_approvals()
            if a.session_id == session_id and a.status == "pending"
        ]
        return {
            "type": "session_state",
            "session_id": session_id,
            "reconnected": reconnected,
            "history": history,
            "pending_approvals": pending,
            "turn_count": len(history),
        }

    # --- Static Showcase Route ---

    @application.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="UI index.html not found.")
        return FileResponse(str(index_path), media_type="text/html; charset=utf-8")

    # --- REST Endpoints (12) ---

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "vernacular-ops-copilot",
            "live_ai_mode": ai_engine.live_mode,
            "models": {
                "reasoning": cfg.reasoning_model,
                "subtask": cfg.subtask_model,
                "fallback": cfg.fallback_model,
            },
            "shadow_mode_default": cfg.shadow_mode_default,
            "default_operator_role": cfg.default_operator_role,
        }

    @application.get("/api/context")
    def get_context() -> dict[str, Any]:
        ctx = ops_store.get_read_only_context()
        ctx["metrics"] = ops_store.get_metrics()
        return ctx

    @application.post("/api/reset")
    def reset_demo() -> dict[str, Any]:
        ops_store.reset()
        with ws_lock:
            seen_ws_sessions.clear()
        logger.info("demo_state_reset")
        return {
            "status": "reset",
            "context": ops_store.get_read_only_context(),
            "metrics": ops_store.get_metrics(),
        }

    @application.get("/api/recap", response_model=RecapResponse)
    def get_recap(
        language: LanguageCode = Query(default=LanguageCode.HI),
        session_id: str = Query(default="morning-recap", min_length=1, max_length=100),
    ) -> RecapResponse:
        recap = ai_engine.generate_morning_recap(language=language, session_id=session_id)
        logger.info(
            "morning_recap_generated",
            extra={
                "session_id": session_id,
                "language": language.value,
                "model_used": recap.model_used,
                "latency_ms": recap.latency_ms,
                "live_ai_mode": recap.live_ai_mode,
            },
        )
        return recap

    @application.post("/api/chat", response_model=ChatResponse)
    def post_chat(req: ChatRequest) -> ChatResponse:
        resp = ai_engine.handle_chat(req)
        logger.info(
            "chat_turn_completed",
            extra={
                "session_id": req.session_id,
                "language": req.language.value,
                "operator_role": req.operator_role.value,
                "execution_mode": resp.execution_mode,
                "intent": resp.intent.intent,
                "latency_ms": resp.latency_ms,
                "live_ai_mode": resp.live_ai_mode,
            },
        )
        return resp

    @application.post("/api/guardrails/propose")
    def propose_guardrailed_action(req: ProposeActionRequest) -> dict[str, Any]:
        decision, approval = guardrail_svc.evaluate_proposal(
            proposal=req.proposal,
            operator_role=req.operator_role,
            session_id=req.session_id,
            actor=req.operator_name,
            model_used="manual_or_agent_proposal",
            dry_run=req.dry_run,
        )
        return {
            "guardrail_decision": decision.model_dump(mode="json"),
            "approval_item": approval.model_dump(mode="json"),
        }

    @application.get("/api/approvals")
    def list_approvals() -> dict[str, Any]:
        return {
            "approvals": [a.model_dump(mode="json") for a in ops_store.list_approvals()],
            "metrics": ops_store.get_metrics(),
        }

    @application.post("/api/approvals/{approval_id}/decision", response_model=ApprovalDecisionResponse)
    def decide_approval(approval_id: str, req: ApprovalDecisionRequest) -> ApprovalDecisionResponse:
        try:
            result = guardrail_svc.decide_approval(approval_id, req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (PermissionError, UnauthorizedWriteError) as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        logger.info(
            "approval_decided",
            extra={
                "approval_id": approval_id,
                "decision": req.decision,
                "operator_role": req.operator_role.value,
                "status": result.approval.status,
                "audit_id": result.audit_id,
                "latency_ms": result.latency_ms,
            },
        )
        return result

    @application.get("/api/audit")
    def get_audit(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        entries = ops_store.list_audit_entries(limit=limit)
        summary, summary_model = ai_engine.summarize_audit(entries)
        return {
            "entries": [e.model_dump(mode="json") for e in entries],
            "metrics": ops_store.get_metrics(),
            "summary": summary,
            "summary_model": summary_model,
        }

    @application.get("/api/session/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        history = ops_store.get_session_history(session_id)
        pending = [
            a.model_dump(mode="json")
            for a in ops_store.list_approvals()
            if a.session_id == session_id and a.status == "pending"
        ]
        return {
            "session_id": session_id,
            "history": history,
            "pending_approvals": pending,
            "turn_count": len(history),
        }

    @application.post("/api/tts")
    def post_tts(req: TTSRequest) -> dict[str, Any]:
        return ai_engine.synthesize_speech(text=req.text, language=req.language)

    @application.post("/api/eval/run")
    def post_eval_run() -> dict[str, Any]:
        from evals.sprint_eval import run_sprint_eval

        report = run_sprint_eval(settings=cfg)
        logger.info(
            "sprint_eval_completed",
            extra={
                "overall_pass": report["overall_pass"],
                "live_ai_mode": report["live_ai_mode"],
                "gates": report["gates"],
            },
        )
        return report

    # --- Resilient WebSocket Endpoint ---

    @application.websocket("/ws/voice/{session_id}")
    async def ws_voice(websocket: WebSocket, session_id: str) -> None:
        await websocket.accept()
        with ws_lock:
            existing_history = ops_store.get_session_history(session_id)
            is_reconnected = (session_id in seen_ws_sessions) or (len(existing_history) > 0)
            seen_ws_sessions.add(session_id)

        logger.info(
            "ws_connected",
            extra={"session_id": session_id, "reconnected": is_reconnected},
        )
        await websocket.send_json(_session_snapshot(session_id, reconnected=is_reconnected))

        try:
            while True:
                raw_text = await websocket.receive_text()
                try:
                    frame = json.loads(raw_text)
                except json.JSONDecodeError:
                    await websocket.send_json(
                        {"type": "error", "detail": "Invalid JSON payload received."}
                    )
                    continue

                if not isinstance(frame, dict):
                    await websocket.send_json(
                        {"type": "error", "detail": "WebSocket frame must be a JSON object."}
                    )
                    continue

                msg_type = str(frame.get("type", "")).strip().lower()

                if msg_type == "ping":
                    await websocket.send_json(
                        {
                            "type": "pong",
                            "timestamp": utc_now_iso(),
                            "session_id": session_id,
                        }
                    )
                elif msg_type == "resume":
                    await websocket.send_json(_session_snapshot(session_id, reconnected=True))
                elif msg_type == "barge_in":
                    logger.info(
                        "ws_barge_in",
                        extra={
                            "session_id": session_id,
                            "reason": str(frame.get("reason", "user_interrupted")),
                        },
                    )
                    await websocket.send_json(
                        {
                            "type": "barge_in_ack",
                            "session_id": session_id,
                            "timestamp": utc_now_iso(),
                        }
                    )
                elif msg_type == "recap":
                    raw_lang = frame.get("language", LanguageCode.HI.value)
                    try:
                        lang = LanguageCode(raw_lang)
                    except ValueError:
                        await websocket.send_json(
                            {"type": "error", "detail": f"Unsupported language code: {raw_lang!r}"}
                        )
                        continue
                    recap = ai_engine.generate_morning_recap(language=lang, session_id=session_id)
                    await websocket.send_json(
                        {"type": "recap", "data": recap.model_dump(mode="json")}
                    )
                elif msg_type == "chat":
                    try:
                        chat_req = ChatRequest(
                            session_id=session_id,
                            message=frame.get("message", ""),
                            language=frame.get("language", LanguageCode.HI),
                            operator_role=frame.get("operator_role", OperatorRole.OPS_MANAGER),
                            operator_name=frame.get("operator_name", "Aarav (Ops Lead)"),
                            dry_run=bool(frame.get("dry_run", True)),
                            interrupted_previous=bool(frame.get("interrupted_previous", False)),
                        )
                    except ValidationError as exc:
                        await websocket.send_json(
                            {"type": "error", "detail": f"Invalid chat frame: {exc.errors()[0]['msg']}"}
                        )
                        continue
                    chat_resp = ai_engine.handle_chat(chat_req)
                    await websocket.send_json(
                        {"type": "chat_response", "data": chat_resp.model_dump(mode="json")}
                    )
                else:
                    await websocket.send_json(
                        {"type": "error", "detail": f"Unsupported message type: {msg_type!r}"}
                    )
        except WebSocketDisconnect:
            logger.info("ws_disconnected", extra={"session_id": session_id})

    return application


app = create_app()
