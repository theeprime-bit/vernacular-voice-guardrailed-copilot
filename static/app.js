(() => {
  "use strict";

  /* =========================================================================
     Constants & Canonical Definitions
     ========================================================================= */
  const SESSION_STORAGE_KEY = "copilot_session_id";
  const WS_PING_INTERVAL_MS = 25000;
  const WS_CHAT_FAILOVER_MS = 32000;
  const WS_RECOVERY_FALLBACK_MS = 1500;
  const MAX_MESSAGE_LEN = 2000;

  const CANONICAL_CHECKS = [
    { name: "read_only_context", label: "Read-Only Context" },
    { name: "action_allowlist", label: "Action Allowlist" },
    { name: "schema_validation", label: "Schema Validation" },
    { name: "record_grounding", label: "Record Grounding" },
    { name: "iam_scope", label: "IAM Scope" },
    { name: "policy_risk", label: "Policy & Risk" },
  ];

  const OPERATOR_ROLE_NAMES = {
    ops_manager: "Aarav (Ops Lead)",
    ops_operator: "Meera (Ops Operator)",
    viewer: "Kabir (Read-Only Viewer)",
  };

  const LANGUAGE_LABELS = {
    "hi-IN": "HINDI",
    "en-IN": "ENGLISH",
    "hi-en": "HINGLISH",
  };

  const DETECTED_LANG_LABELS = {
    hi: "Hindi",
    en: "English",
    hinglish: "Hinglish",
  };

  /* =========================================================================
     Session ID & Formatting Helpers
     ========================================================================= */
  function createFreshSessionId() {
    const rand = Math.random().toString(36).slice(2, 8);
    return `ops-${Date.now().toString(36)}-${rand}`;
  }

  function loadOrCreateSessionId() {
    try {
      const existing = window.localStorage.getItem(SESSION_STORAGE_KEY);
      if (existing && existing.length >= 3 && existing.length <= 100) {
        return existing;
      }
      const fresh = createFreshSessionId();
      window.localStorage.setItem(SESSION_STORAGE_KEY, fresh);
      return fresh;
    } catch (_err) {
      return createFreshSessionId();
    }
  }

  function saveSessionId(sessionId) {
    try {
      window.localStorage.setItem(SESSION_STORAGE_KEY, sessionId);
    } catch (_err) {
      // Ignore storage failures in restricted contexts
    }
  }

  function formatInr(amount) {
    const num = Number(amount);
    if (!Number.isFinite(num)) return "\u20B90";
    try {
      return `\u20B9${num.toLocaleString("en-IN")}`;
    } catch (_err) {
      return `\u20B9${num}`;
    }
  }

  function formatTimestamp(isoString) {
    if (!isoString) return "";
    const parsed = new Date(isoString);
    if (Number.isNaN(parsed.getTime())) return String(isoString);
    try {
      return parsed.toLocaleTimeString("en-IN", {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
    } catch (_err) {
      return parsed.toISOString();
    }
  }

  /* =========================================================================
     Safe DOM Builder (Strict createElement + textContent; Zero HTML String Sinks)
     ========================================================================= */
  function el(tag, options, children) {
    const node = document.createElement(tag);
    if (options) {
      if (options.className) node.className = options.className;
      if (options.id) node.id = options.id;
      if (options.text !== undefined && options.text !== null) {
        node.textContent = String(options.text);
      }
      if (options.type) node.type = options.type;
      if (options.title) node.title = options.title;
      if (options.lang) node.lang = options.lang;
      if (options.hidden) node.hidden = true;
      if (options.disabled) node.disabled = true;
      if (options.attrs) {
        Object.entries(options.attrs).forEach(([k, v]) => {
          if (v !== undefined && v !== null) {
            node.setAttribute(k, String(v));
          }
        });
      }
      if (options.dataset) {
        Object.entries(options.dataset).forEach(([k, v]) => {
          if (v !== undefined && v !== null) {
            node.dataset[k] = String(v);
          }
        });
      }
      if (options.on) {
        Object.entries(options.on).forEach(([evt, handler]) => {
          node.addEventListener(evt, handler);
        });
      }
    }
    if (Array.isArray(children)) {
      children.forEach((child) => {
        if (child === null || child === undefined || child === false) return;
        if (typeof child === "string" || typeof child === "number") {
          node.appendChild(document.createTextNode(String(child)));
        } else {
          node.appendChild(child);
        }
      });
    } else if (children !== null && children !== undefined && children !== false) {
      if (typeof children === "string" || typeof children === "number") {
        node.appendChild(document.createTextNode(String(children)));
      } else {
        node.appendChild(children);
      }
    }
    return node;
  }

  /* =========================================================================
     Central Application State
     ========================================================================= */
  const AppState = {
    sessionId: loadOrCreateSessionId(),
    language: "hi-IN",
    operatorRole: "ops_manager",
    operatorName: OPERATOR_ROLE_NAMES.ops_manager,
    dryRun: true,
    interruptedPrevious: false,

    health: {
      liveAiMode: false,
      models: {
        reasoning: "gemini-4-neon",
        subtask: "gemini-4-hydrogen",
        fallback: "gemma-4-26b-a4b-it",
      },
    },
    recap: null,
    context: {
      payments: [],
      alerts: [],
      tickets: [],
      summary: {
        pending_payments_count: 3,
        pending_payments_total_inr: 195500,
        open_alerts_count: 3,
        high_severity_alerts_count: 1,
      },
      metrics: {
        unauthorized_writes_executed: 0,
        unauthorized_write_attempts_blocked: 0,
        pending_approvals: 0,
        approved_actions: 0,
        rejected_actions: 0,
        tickets_created: 0,
        audit_entries: 0,
      },
    },
    messages: [],
    approvals: new Map(),
    audit: {
      entries: [],
      summary: "",
      summaryModel: "gemini-4-hydrogen",
      metrics: {},
    },
    evalReport: null,
    evalRunning: false,

    ws: {
      socket: null,
      status: "connecting",
      simulatedDrop: false,
      hasConnectedOnce: false,
      recoveringFromDrop: false,
      recoveryAnnounced: false,
      reconnectAttempts: 0,
      reconnectTimer: null,
      pingTimer: null,
      recoveryFallbackTimer: null,
      lastPongAt: null,
      inFlightChat: null,
      offlineQueue: [],
      lastRecoveredTurnCount: 0,
    },

    voice: {
      ttsEnabled: true,
      sttSupported: Boolean(window.SpeechRecognition || window.webkitSpeechRecognition),
      ttsSupported: typeof window.speechSynthesis !== "undefined",
      voices: [],
      recognition: null,
      activeAudio: null,
      isListening: false,
      isSpeaking: false,
      speakingSource: null,
      speechSeq: 0,
      waveformMode: "idle",
      waveformFlashTimer: null,
      lastTtsMode: "idle",
    },

    ui: {
      drawerOpen: false,
      activeDrawerTab: "audit",
      evalPanelOpen: false,
      isSending: false,
      demoStepsDone: new Set(),
      highlightedRecordId: null,
    },
  };

  /* =========================================================================
     DOM Element Registry (100% matched to static/index.html)
     ========================================================================= */
  const DOM = {};

  function cacheDom() {
    const ids = {
      modelStatusPill: "model-status-pill",
      modelStatusText: "model-status-text",
      languageSelect: "language-select",
      roleSelect: "role-select",
      dryRunToggle: "dry-run-toggle",
      dryRunLabel: "dry-run-label",
      wsStatusPill: "ws-status-pill",
      wsStatusText: "ws-status-text",
      btnNetworkDrop: "btn-network-drop",
      btnOpenDrawer: "btn-open-drawer",
      badgeUnauthorizedWrites: "badge-unauthorized-writes",
      badgeAuditCount: "badge-audit-count",
      btnRunEval: "btn-run-eval",
      btnResetDemo: "btn-reset-demo",

      morningRecapCard: "morning-recap-card",
      recapScheduleMeta: "recap-schedule-meta",
      btnPlayRecap: "btn-play-recap",
      btnPlayRecapLabel: "btn-play-recap-label",
      recapHeadlineHi: "recap-headline-hi",
      recapSubtitle: "recap-subtitle",
      audioWaveform: "audio-waveform",
      recapPromptTitle: "recap-prompt-title",
      recapPromptQuestion: "recap-prompt-question",
      recapTotalInr: "recap-total-inr",
      recapAlertSummary: "recap-alert-summary",
      recapCitations: "recap-citations",
      btnReviewFirst: "btn-review-first",
      btnNotNow: "btn-not-now",
      chipDemoMoment: "chip-demo-moment",
      chipHindiTicket: "chip-hindi-ticket",
      chipBlockTransfer: "chip-block-transfer",
      chipBargeIn: "chip-barge-in",
      recapFooterNote: "recap-footer-note",

      mainWorkspace: "main-workspace",
      sessionIdBadge: "session-id-badge",
      demoLoopBar: "demo-loop-bar",
      networkRecoveryBanner: "network-recovery-banner",
      networkRecoveryText: "network-recovery-text",
      btnReconnectRecover: "btn-reconnect-recover",
      transcriptStream: "transcript-stream",
      voiceStatusBanner: "voice-status-banner",
      bargeInArmedBadge: "barge-in-armed-badge",
      chatForm: "chat-form",
      btnMic: "btn-mic",
      btnMicLabel: "btn-mic-label",
      btnBargeIn: "btn-barge-in",
      chatInput: "chat-input",
      btnSend: "btn-send",
      btnTtsToggle: "btn-tts-toggle",
      btnTtsLabel: "btn-tts-label",

      sprintEvalPanel: "sprint-eval-panel",
      evalOverallBadge: "eval-overall-badge",
      evalWalkthroughBadge: "eval-walkthrough-badge",
      evalModeBadge: "eval-mode-badge",
      btnRerunEval: "btn-rerun-eval",
      btnCloseEval: "btn-close-eval",
      evalGateLatency: "eval-gate-latency",
      evalGateIntent: "eval-gate-intent",
      evalGateWrites: "eval-gate-writes",
      evalGateReconnect: "eval-gate-reconnect",
      evalCasesTable: "eval-cases-table",
      evalCasesTbody: "eval-cases-tbody",

      drawerBackdrop: "drawer-backdrop",
      auditDrawer: "audit-drawer",
      btnRefreshDrawer: "btn-refresh-drawer",
      btnCloseDrawer: "btn-close-drawer",
      metricUnauthorizedWrites: "metric-unauthorized-writes",
      metricBlocked: "metric-blocked",
      metricPending: "metric-pending",
      metricApproved: "metric-approved",
      metricTickets: "metric-tickets",
      auditSummaryBox: "audit-summary-box",
      auditSummaryModel: "audit-summary-model",
      auditSummaryText: "audit-summary-text",
      tabAudit: "tab-audit",
      tabApprovals: "tab-approvals",
      tabRecords: "tab-records",
      panelAudit: "panel-audit",
      panelApprovals: "panel-approvals",
      panelRecords: "panel-records",

      toastContainer: "toast-container",
    };

    Object.entries(ids).forEach(([key, id]) => {
      DOM[key] = document.getElementById(id);
    });
  }

  /* =========================================================================
     Toast & Status Helpers
     ========================================================================= */
  function showToast(message, tone = "info", durationMs = 4200) {
    if (!DOM.toastContainer || !message) return;
    const toneClass =
      tone === "mint"
        ? "toast toast--mint"
        : tone === "coral"
          ? "toast toast--coral"
          : tone === "danger"
            ? "toast toast--danger"
            : "toast";
    const toast = el("div", { className: toneClass, text: message });
    DOM.toastContainer.appendChild(toast);
    window.setTimeout(() => {
      if (toast.parentNode) {
        toast.parentNode.removeChild(toast);
      }
    }, durationMs);
  }

  function setVoiceBanner(text, tone = "idle") {
    if (!DOM.voiceStatusBanner) return;
    DOM.voiceStatusBanner.textContent = text;
    DOM.voiceStatusBanner.dataset.tone = tone;
  }

  function setWaveformState(mode) {
    AppState.voice.waveformMode = mode;
    if (!DOM.audioWaveform) return;
    DOM.audioWaveform.dataset.state = mode;
    DOM.audioWaveform.setAttribute("aria-label", `Voice audio waveform: ${mode}`);
  }

  function updateBargeInBadge() {
    if (!DOM.bargeInArmedBadge) return;
    DOM.bargeInArmedBadge.hidden = !AppState.interruptedPrevious;
  }

  function markDemoStep(stepName) {
    AppState.ui.demoStepsDone.add(stepName);
    renderDemoSteps();
  }

  function renderDemoSteps() {
    if (!DOM.demoLoopBar) return;
    const items = DOM.demoLoopBar.querySelectorAll("li[data-step]");
    items.forEach((item) => {
      const step = item.getAttribute("data-step");
      item.classList.toggle("is-done", AppState.ui.demoStepsDone.has(step));
    });
  }

  function updateSessionBadge() {
    if (DOM.sessionIdBadge) {
      DOM.sessionIdBadge.textContent = `session: ${AppState.sessionId}`;
    }
  }

  /* =========================================================================
     HTTP API Helper
     ========================================================================= */
  async function apiFetchJson(url, options = {}) {
    const config = {
      method: options.method || "GET",
      headers: Object.assign({ Accept: "application/json" }, options.headers || {}),
    };
    if (options.body !== undefined) {
      config.headers["Content-Type"] = "application/json";
      config.body = JSON.stringify(options.body);
    }

    const response = await fetch(url, config);
    let data = null;
    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      try {
        data = await response.json();
      } catch (_err) {
        data = null;
      }
    } else {
      const txt = await response.text().catch(() => "");
      data = txt ? { detail: txt } : null;
    }

    if (!response.ok) {
      const err = new Error(
        (data && typeof data.detail === "string" && data.detail) ||
          (data && Array.isArray(data.detail) && data.detail.map((d) => d.msg).join("; ")) ||
          `HTTP ${response.status}`
      );
      err.status = response.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  /* =========================================================================
     Data Fetchers (Health, Context, Recap, Approvals, Audit, Session)
     ========================================================================= */
  async function fetchHealth() {
    try {
      const data = await apiFetchJson("/api/health");
      AppState.health = {
        liveAiMode: Boolean(data.live_ai_mode),
        models: data.models || AppState.health.models,
      };
      if (typeof data.shadow_mode_default === "boolean") {
        AppState.dryRun = data.shadow_mode_default;
        syncDryRunControl();
      }
      if (data.default_operator_role && OPERATOR_ROLE_NAMES[data.default_operator_role]) {
        AppState.operatorRole = data.default_operator_role;
        AppState.operatorName = OPERATOR_ROLE_NAMES[data.default_operator_role];
        if (DOM.roleSelect) DOM.roleSelect.value = AppState.operatorRole;
      }
      renderModelStatus();
    } catch (_err) {
      if (DOM.modelStatusPill) DOM.modelStatusPill.dataset.mode = "error";
      if (DOM.modelStatusText) {
        DOM.modelStatusText.textContent = "Backend unreachable — check FastAPI server";
      }
    }
  }

  function renderModelStatus() {
    if (!DOM.modelStatusPill || !DOM.modelStatusText) return;
    const reasoning = (AppState.health.models && AppState.health.models.reasoning) || "gemini-4-neon";
    const subtask = (AppState.health.models && AppState.health.models.subtask) || "gemini-4-hydrogen";
    if (AppState.health.liveAiMode) {
      DOM.modelStatusPill.dataset.mode = "live";
      DOM.modelStatusText.textContent = `LIVE: ${reasoning} + ${subtask}`;
    } else {
      DOM.modelStatusPill.dataset.mode = "offline";
      DOM.modelStatusText.textContent = `OFFLINE FALLBACK: ${reasoning} + ${subtask}`;
    }
  }

  async function fetchContext() {
    try {
      const data = await apiFetchJson("/api/context");
      AppState.context = {
        payments: Array.isArray(data.payments) ? data.payments : [],
        alerts: Array.isArray(data.alerts) ? data.alerts : [],
        tickets: Array.isArray(data.tickets) ? data.tickets : [],
        summary: data.summary || AppState.context.summary,
        metrics: data.metrics || AppState.context.metrics,
      };
      renderMetrics(AppState.context.metrics);
      renderContextSummaryOnRecap(AppState.context.summary);
      if (AppState.ui.drawerOpen && AppState.ui.activeDrawerTab === "records") {
        renderTrustedRecordsPanel();
      }
    } catch (_err) {
      // Non-blocking background refresh
    }
  }

  async function fetchRecap() {
    try {
      const qs = new URLSearchParams({
        language: AppState.language,
        session_id: AppState.sessionId,
      });
      const data = await apiFetchJson(`/api/recap?${qs.toString()}`);
      renderRecap(data);
    } catch (_err) {
      showToast("Could not refresh Morning Recap from /api/recap.", "coral");
    }
  }

  async function fetchApprovals() {
    try {
      const data = await apiFetchJson("/api/approvals");
      const list = Array.isArray(data.approvals) ? data.approvals : [];
      list.forEach((item) => {
        if (item && item.approval_id) {
          const existing = AppState.approvals.get(item.approval_id);
          AppState.approvals.set(
            item.approval_id,
            Object.assign({}, existing || {}, item)
          );
        }
      });
      if (data.metrics) {
        AppState.context.metrics = Object.assign({}, AppState.context.metrics, data.metrics);
        renderMetrics(AppState.context.metrics);
      }
      syncAllActionCardsInDom();
      if (AppState.ui.drawerOpen && AppState.ui.activeDrawerTab === "approvals") {
        renderApprovalsPanel();
      }
      return true;
    } catch (_err) {
      // Non-blocking background refresh
      return false;
    }
  }

  async function fetchAudit() {
    try {
      const data = await apiFetchJson("/api/audit?limit=50");
      AppState.audit = {
        entries: Array.isArray(data.entries) ? data.entries : [],
        summary: data.summary || "No audit events recorded yet.",
        summaryModel: data.summary_model || "gemini-4-hydrogen",
        metrics: data.metrics || AppState.context.metrics,
      };
      if (data.metrics) {
        AppState.context.metrics = Object.assign({}, AppState.context.metrics, data.metrics);
        renderMetrics(AppState.context.metrics);
      }
      renderAuditSummary();
      if (AppState.ui.drawerOpen && AppState.ui.activeDrawerTab === "audit") {
        renderAuditLogPanel();
      }
    } catch (_err) {
      // Non-blocking background refresh
    }
  }

  async function fetchSessionRecoveryRest() {
    try {
      const data = await apiFetchJson(
        `/api/session/${encodeURIComponent(AppState.sessionId)}`
      );
      applySessionRecoveryState({
        session_id: data.session_id || AppState.sessionId,
        reconnected: true,
        history: Array.isArray(data.history) ? data.history : [],
        pending_approvals: Array.isArray(data.pending_approvals) ? data.pending_approvals : [],
        turn_count: typeof data.turn_count === "number" ? data.turn_count : 0,
      });
    } catch (_err) {
      showToast("Session recovery via /api/session failed — retry reconnect.", "danger");
    }
  }

  /* =========================================================================
     Rendering: Morning Recap Card (Slide 1) & Metrics
     ========================================================================= */
  function formatHighAlertSummary(highAlertCount, citations) {
    const count = Number.isFinite(Number(highAlertCount)) ? Number(highAlertCount) : 0;
    const alertNoun = count === 1 ? "High Alert" : "High Alerts";
    if (count <= 0) {
      return `${count} ${alertNoun}`;
    }
    const openHighIds = (AppState.context.alerts || [])
      .filter((a) => a && a.severity === "high" && a.status === "open" && a.id)
      .map((a) => a.id);
    if (openHighIds.length > 0) {
      return `${count} ${alertNoun} \u00B7 ${openHighIds.join(", ")}`;
    }
    const citedAltIds = Array.isArray(citations)
      ? citations.filter((cid) => typeof cid === "string" && cid.startsWith("ALT-"))
      : [];
    if (citedAltIds.length > 0) {
      return `${count} ${alertNoun} \u00B7 ${citedAltIds.join(", ")}`;
    }
    return `${count} ${alertNoun}`;
  }

  function renderRecap(recap) {
    if (!recap) return;
    AppState.recap = recap;

    // Trap 1: RecapResponse uses SINGULAR keys (pending_payment_count, pending_payment_total_inr, high_severity_alert_count)
    const paymentCount =
      typeof recap.pending_payment_count === "number" ? recap.pending_payment_count : 3;
    const totalInr =
      typeof recap.pending_payment_total_inr === "number" ? recap.pending_payment_total_inr : 195500;
    const highAlertCount =
      typeof recap.high_severity_alert_count === "number" ? recap.high_severity_alert_count : 1;

    const scheduledTime = recap.scheduled_time || "08:00";
    const langTag = LANGUAGE_LABELS[recap.language || AppState.language] || "HINDI";
    if (DOM.recapScheduleMeta) {
      DOM.recapScheduleMeta.textContent = `${scheduledTime} \u00B7 ${langTag}`;
    }
    if (DOM.recapHeadlineHi) {
      DOM.recapHeadlineHi.textContent = recap.headline_hi || "\u0906\u091C \u0915\u093E \u0938\u093E\u0930\u093E\u0902\u0936";
    }
    if (DOM.recapSubtitle) {
      DOM.recapSubtitle.textContent = "Your business, in your language";
    }
    if (DOM.recapPromptTitle) {
      const noun = paymentCount === 1 ? "supplier payment is" : "supplier payments are";
      DOM.recapPromptTitle.textContent = `${paymentCount} ${noun} pending.`;
    }
    if (DOM.recapPromptQuestion) {
      DOM.recapPromptQuestion.textContent = "Would you like to review them?";
    }
    if (DOM.recapTotalInr) {
      DOM.recapTotalInr.textContent = `${formatInr(totalInr)} Pending`;
    }
    if (DOM.recapAlertSummary) {
      DOM.recapAlertSummary.textContent = formatHighAlertSummary(
        highAlertCount,
        recap.citations
      );
    }
    if (DOM.recapCitations) {
      DOM.recapCitations.replaceChildren();
      const citations = Array.isArray(recap.citations) ? recap.citations : [];
      citations.forEach((cid) => {
        DOM.recapCitations.appendChild(createCitationChip(cid));
      });
    }
    if (DOM.recapFooterNote) {
      const model = recap.model_used || "gemini-4-hydrogen";
      const latency = typeof recap.latency_ms === "number" ? `${recap.latency_ms} ms` : "ready";
      DOM.recapFooterNote.textContent = `Recap via ${model} (${latency}) \u00B7 Mock finance & ops records`;
    }
  }

  function renderContextSummaryOnRecap(summary) {
    if (!summary) return;
    // Trap 1: GET /api/context summary uses PLURAL keys (pending_payments_count, pending_payments_total_inr, high_severity_alerts_count)
    if (typeof summary.pending_payments_count === "number" && DOM.recapPromptTitle) {
      const count = summary.pending_payments_count;
      const noun = count === 1 ? "supplier payment is" : "supplier payments are";
      DOM.recapPromptTitle.textContent = `${count} ${noun} pending.`;
    }
    if (typeof summary.pending_payments_total_inr === "number" && DOM.recapTotalInr) {
      DOM.recapTotalInr.textContent = `${formatInr(summary.pending_payments_total_inr)} Pending`;
    }
    if (typeof summary.high_severity_alerts_count === "number" && DOM.recapAlertSummary) {
      DOM.recapAlertSummary.textContent = formatHighAlertSummary(
        summary.high_severity_alerts_count,
        AppState.recap && AppState.recap.citations
      );
    }
  }

  function renderMetrics(metrics) {
    if (!metrics) return;
    const unauth = Number(metrics.unauthorized_writes_executed || 0);
    const blocked = Number(metrics.unauthorized_write_attempts_blocked || 0);
    const pending = Number(metrics.pending_approvals || 0);
    const approved = Number(metrics.approved_actions || 0);
    const tickets = Number(metrics.tickets_created || 0);
    const auditEntries = Number(metrics.audit_entries || 0);

    if (DOM.badgeUnauthorizedWrites) {
      DOM.badgeUnauthorizedWrites.textContent = `${unauth} Unauthorized Writes`;
    }
    if (DOM.badgeAuditCount) {
      DOM.badgeAuditCount.textContent = String(auditEntries);
    }
    if (DOM.metricUnauthorizedWrites) {
      DOM.metricUnauthorizedWrites.textContent = String(unauth);
    }
    if (DOM.metricBlocked) {
      DOM.metricBlocked.textContent = String(blocked);
    }
    if (DOM.metricPending) {
      DOM.metricPending.textContent = String(pending);
    }
    if (DOM.metricApproved) {
      DOM.metricApproved.textContent = String(approved);
    }
    if (DOM.metricTickets) {
      DOM.metricTickets.textContent = String(tickets);
    }
  }

  function renderAuditSummary() {
    if (DOM.auditSummaryText) {
      DOM.auditSummaryText.textContent =
        AppState.audit.summary || "No audit events recorded yet.";
    }
    if (DOM.auditSummaryModel) {
      DOM.auditSummaryModel.textContent =
        AppState.audit.summaryModel || "gemini-4-hydrogen";
    }
  }

  /* =========================================================================
     Rendering: Citation Chips, Guardrail Checks, Action & Blocked Cards
     ========================================================================= */
  function createCitationChip(recordId) {
    return el("button", {
      type: "button",
      className: "citation-chip",
      text: recordId,
      dataset: { recordId },
      attrs: { "aria-label": `Inspect trusted record ${recordId}` },
      on: {
        click: () => openRecordInDrawer(recordId),
      },
    });
  }

  function buildGuardrailChecksGrid(guardrail) {
    const checksList = Array.isArray(guardrail && guardrail.checks) ? guardrail.checks : [];
    const byName = new Map();
    checksList.forEach((chk) => {
      if (chk && chk.name) {
        byName.set(chk.name, chk);
      }
    });

    // Trap 4: guardrail.checks has 2..6 items (short-circuits on failure; omits record_grounding when target_id is null).
    // Render all 6 canonical check pills with pass / fail / n/a-short-circuited states and detail tooltips.
    const pills = CANONICAL_CHECKS.map((def) => {
      const found = byName.get(def.name);
      if (found && found.passed === true) {
        return el("span", {
          className: "check-pill check-pill--pass",
          title: found.detail || `${def.label}: Passed`,
          text: `\u2713 ${def.label}`,
        });
      }
      if (found && found.passed === false) {
        return el("span", {
          className: "check-pill check-pill--fail",
          title: found.detail || `${def.label}: Failed`,
          text: `\u2715 ${def.label}`,
        });
      }
      return el("span", {
        className: "check-pill check-pill--na",
        title: "Not applicable or short-circuited after an earlier guardrail block",
        text: `\u2014 ${def.label}`,
      });
    });

    return el("div", { className: "guardrail-checks-grid" }, pills);
  }

  function findFailedCheckName(guardrail) {
    const checks = Array.isArray(guardrail && guardrail.checks) ? guardrail.checks : [];
    const failed = checks.find((c) => c && c.passed === false);
    return failed ? failed.name : "guardrail_policy";
  }

  function buildActionOrBlockedCard(approvalItem, contextSlot) {
    if (!approvalItem || !approvalItem.approval_id) return null;
    const approval = AppState.approvals.get(approvalItem.approval_id) || approvalItem;
    const proposal = approval.proposal || {};
    const guardrail = approval.guardrail || {};
    const status = approval.status || "pending";
    const isBlocked =
      status === "blocked" || guardrail.execution_mode === "blocked";

    // Distinct Guardrail Blocked Card — ZERO Approve/Execute buttons!
    if (isBlocked) {
      const failedCheck = findFailedCheckName(guardrail);
      const blockedReason =
        guardrail.blocked_reason ||
        "Action blocked by deterministic guardrail policy. Zero unauthorized writes executed.";

      return el(
        "article",
        {
          className: "action-card action-card--blocked",
          dataset: { approvalId: approval.approval_id, slot: contextSlot || "stream" },
          attrs: { role: "alert" },
        },
        [
          el("div", { className: "action-card-header" }, [
            el("div", { className: "action-header-left" }, [
              el("span", { className: "lane-badge lane-badge--blocked", text: "GUARDRAIL BLOCKED" }),
              el("span", { className: "pill-metric pill-metric--mint", text: "0 UNAUTHORIZED WRITES" }),
              el("span", {
                className: "action-code action-code--blocked",
                text: proposal.action || "forbidden_action",
              }),
              proposal.target_id ? createCitationChip(proposal.target_id) : null,
            ]),
            el("div", { className: "action-header-right" }, [
              el("span", {
                className: `risk-badge risk--${guardrail.risk_level || "critical"}`,
                text: `Risk: ${guardrail.risk_level || "critical"}`,
              }),
              el("span", { className: "mono-pill", text: approval.approval_id }),
            ]),
          ]),
          proposal.summary
            ? el("p", { className: "action-summary-en", text: proposal.summary })
            : null,
          proposal.summary_hi
            ? el("p", { className: "action-summary-hi", lang: "hi", text: proposal.summary_hi })
            : null,
          el("div", { className: "blocked-reason-box" }, [
            el("strong", { text: `Failed (${failedCheck}): ` }),
            blockedReason,
          ]),
          buildGuardrailChecksGrid(guardrail),
        ]
      );
    }

    // Standard Approve / Reject Action Card
    const cardStateClass =
      status === "approved"
        ? "action-card--approved"
        : status === "rejected"
          ? "action-card--rejected"
          : "action-card--pending";

    const laneBadgeClass =
      status === "approved"
        ? "lane-badge lane-badge--read-only"
        : status === "rejected"
          ? "lane-badge lane-badge--blocked"
          : "lane-badge lane-badge--approval";

    const laneBadgeText =
      status === "approved"
        ? "APPROVED & EXECUTED"
        : status === "rejected"
          ? "REJECTED"
          : "APPROVAL REQUIRED";

    const params = proposal.parameters && typeof proposal.parameters === "object"
      ? Object.entries(proposal.parameters)
      : [];

    const paramNode =
      params.length > 0
        ? el(
            "div",
            { className: "action-params" },
            params.map(([k, v]) =>
              el("span", {
                className: "param-pill",
                text: `${k}: ${typeof v === "object" ? JSON.stringify(v) : String(v)}`,
              })
            )
          )
        : null;

    let footerChildren;
    if (status === "pending") {
      const errorBox = el("div", {
        className: "action-card-error",
        attrs: { role: "alert" },
        hidden: !approval._lastError,
        text: approval._lastError || "",
      });

      footerChildren = [
        el("button", {
          type: "button",
          className: "btn btn-mint-primary",
          text: "Approve & Execute",
          dataset: { decision: "approve", approvalId: approval.approval_id },
          on: {
            click: (evt) => handleApprovalDecision(approval.approval_id, "approve", evt.currentTarget),
          },
        }),
        el("button", {
          type: "button",
          className: "btn btn-reject",
          text: "Reject",
          dataset: { decision: "reject", approvalId: approval.approval_id },
          on: {
            click: (evt) => handleApprovalDecision(approval.approval_id, "reject", evt.currentTarget),
          },
        }),
        errorBox,
      ];
    } else {
      const exec = approval.execution_result || {};
      const ticketId = exec.ticket && exec.ticket.id ? exec.ticket.id : null;
      const outcomeTop = el("div", { className: "decision-outcome-top" }, [
        el("span", {
          className: status === "approved" ? "lane-badge lane-badge--read-only" : "lane-badge lane-badge--blocked",
          text: status === "approved" ? "EXECUTED" : "CANCELLED",
        }),
        approval.decided_by
          ? el("span", { className: "entry-meta", text: `By: ${approval.decided_by}` })
          : null,
        approval._auditId
          ? el("span", { className: "mono-pill", text: approval._auditId })
          : null,
        ticketId ? createCitationChip(ticketId) : null,
      ]);

      const msgText =
        exec.message ||
        (status === "rejected"
          ? "Action rejected by operator — no write executed."
          : "Allowlisted action completed and logged.");

      footerChildren = [
        el("div", { className: "decision-outcome-box" }, [
          outcomeTop,
          el("p", { className: "decision-outcome-msg", text: msgText }),
        ]),
      ];
    }

    return el(
      "article",
      {
        className: `action-card ${cardStateClass}`,
        dataset: { approvalId: approval.approval_id, slot: contextSlot || "stream" },
      },
      [
        el("div", { className: "action-card-header" }, [
          el("div", { className: "action-header-left" }, [
            el("span", { className: laneBadgeClass, text: laneBadgeText }),
            el("span", { className: "action-code", text: proposal.action || "allowlisted_action" }),
            proposal.target_id ? createCitationChip(proposal.target_id) : null,
          ]),
          el("div", { className: "action-header-right" }, [
            el("span", {
              className: `risk-badge risk--${guardrail.risk_level || "low"}`,
              text: `Risk: ${guardrail.risk_level || "low"}`,
            }),
            el("span", {
              className: "mode-badge",
              text: approval.dry_run ? "SHADOW DRY-RUN" : "LIVE ALLOWLISTED",
            }),
            el("span", { className: "mono-pill", text: approval.approval_id }),
          ]),
        ]),
        proposal.summary
          ? el("p", { className: "action-summary-en", text: proposal.summary })
          : null,
        proposal.summary_hi
          ? el("p", { className: "action-summary-hi", lang: "hi", text: proposal.summary_hi })
          : null,
        proposal.reason
          ? el("p", { className: "action-reason", text: `Reason: ${proposal.reason}` })
          : null,
        paramNode,
        buildGuardrailChecksGrid(guardrail),
        el("div", { className: "action-card-footer" }, footerChildren),
      ]
    );
  }

  function syncAllActionCardsInDom(specificApprovalId) {
    const selector = specificApprovalId
      ? `[data-approval-id="${CSS.escape(specificApprovalId)}"]`
      : ".action-card[data-approval-id]";

    const nodes = document.querySelectorAll(selector);
    nodes.forEach((existingCard) => {
      if (!existingCard.classList.contains("action-card")) return;
      const approvalId = existingCard.dataset.approvalId;
      const slot = existingCard.dataset.slot || "stream";
      const updated = AppState.approvals.get(approvalId);
      if (!updated) return;
      const replacement = buildActionOrBlockedCard(updated, slot);
      if (replacement && existingCard.parentNode) {
        existingCard.parentNode.replaceChild(replacement, existingCard);
      }
    });
  }

  function markActionCardsStaleInDom(approvalId, noticeText, badgeText = "NOT FOUND (404)") {
    const cards = document.querySelectorAll(
      `.action-card[data-approval-id="${CSS.escape(approvalId)}"]`
    );
    cards.forEach((card) => {
      card.classList.remove("action-card--pending");
      card.classList.add("action-card--rejected");
      const laneBadge = card.querySelector(".action-header-left .lane-badge");
      if (laneBadge) {
        laneBadge.className = "lane-badge lane-badge--blocked";
        laneBadge.textContent = badgeText;
      }
      const footer = card.querySelector(".action-card-footer");
      if (footer) {
        const outcomeBox = el("div", { className: "decision-outcome-box" }, [
          el("div", { className: "decision-outcome-top" }, [
            el("span", { className: "lane-badge lane-badge--blocked", text: badgeText }),
          ]),
          el("p", {
            className: "decision-outcome-msg",
            text:
              noticeText ||
              "Approval no longer exists on server (404) — session may have been reset.",
          }),
        ]);
        footer.replaceChildren(outcomeBox);
      }
    });
  }

  /* =========================================================================
     Rendering: Transcript Stream
     ========================================================================= */
  function renderEmptyStreamIfNeeded() {
    if (!DOM.transcriptStream) return;
    if (AppState.messages.length === 0) {
      DOM.transcriptStream.replaceChildren(
        el("div", { className: "empty-stream-card" }, [
          el("h3", { text: "Voice-First Operations Stream Ready" }),
          el("p", {
            text: 'Click "REVIEW FIRST", tap "Demo Moment: What changed today?", or speak in Hindi/English to begin.',
          }),
        ])
      );
    }
  }

  function clearEmptyStreamCard() {
    if (!DOM.transcriptStream) return;
    const empty = DOM.transcriptStream.querySelector(".empty-stream-card");
    if (empty && empty.parentNode) {
      empty.parentNode.removeChild(empty);
    }
  }

  function scrollTranscriptToBottom() {
    if (!DOM.transcriptStream) return;
    DOM.transcriptStream.scrollTop = DOM.transcriptStream.scrollHeight;
  }

  function appendUserMessageToDom(entry) {
    if (!DOM.transcriptStream) return;
    clearEmptyStreamCard();

    const metaPills = [];
    if (entry.language) {
      metaPills.push(el("span", { className: "mono-pill", text: entry.language }));
    }
    if (entry.interrupted) {
      metaPills.push(el("span", { className: "chip-tag chip-tag--coral", text: "BARGE-IN" }));
    }
    if (entry.recovered) {
      metaPills.push(el("span", { className: "mono-pill", text: "Recovered" }));
    }

    const node = el("div", { className: "message-item message-item--user" }, [
      el("div", { className: "message-bubble" }, [
        el("div", { className: "message-meta-row" }, [
          el("span", { className: "message-sender", text: entry.actor || AppState.operatorName }),
          el("div", { className: "message-meta-right" }, metaPills),
        ]),
        el("p", { className: "message-text", text: entry.text }),
      ]),
    ]);

    DOM.transcriptStream.appendChild(node);
    scrollTranscriptToBottom();
  }

  function appendAssistantMessageToDom(entry) {
    if (!DOM.transcriptStream) return;
    clearEmptyStreamCard();

    const mode = entry.executionMode || "read_only";
    const laneClass =
      mode === "blocked"
        ? "lane-badge lane-badge--blocked"
        : mode === "approval_required"
          ? "lane-badge lane-badge--approval"
          : "lane-badge lane-badge--read-only";
    const laneText =
      mode === "blocked"
        ? "BLOCKED"
        : mode === "approval_required"
          ? "APPROVAL REQUIRED"
          : "READ-ONLY";

    const citations = Array.isArray(entry.citations) ? entry.citations : [];
    const citationRow =
      citations.length > 0
        ? el(
            "div",
            { className: "citation-row" },
            citations.map((cid) => createCitationChip(cid))
          )
        : null;

    const routing = entry.modelRouting || {};
    const telemetryPills = [];
    if (routing.subtask || routing.reasoning) {
      const modelsLabel = [routing.subtask, routing.reasoning].filter(Boolean).join(" \u2192 ");
      telemetryPills.push(el("span", { className: "mono-pill", text: modelsLabel }));
    }
    if (typeof entry.latencyMs === "number") {
      telemetryPills.push(el("span", { className: "mono-pill", text: `${entry.latencyMs} ms` }));
    }
    if (entry.intent && entry.intent.intent) {
      // Trap 3: intent.detected_language is "hi" | "en" | "hinglish"
      const langName =
        DETECTED_LANG_LABELS[entry.intent.detected_language] ||
        entry.intent.detected_language ||
        "";
      const intentLabel = langName
        ? `${entry.intent.intent} (${langName})`
        : entry.intent.intent;
      telemetryPills.push(el("span", { className: "mono-pill", text: intentLabel }));
    }
    if (entry.transport) {
      telemetryPills.push(el("span", { className: "mono-pill", text: entry.transport }));
    }
    if (entry.recovered) {
      telemetryPills.push(el("span", { className: "mono-pill", text: "Recovered" }));
    }

    const spokenText = entry.replySpoken || entry.text;
    const replayBtn = el("button", {
      type: "button",
      className: "btn-replay-turn",
      text: "Replay Audio",
      attrs: { "aria-label": "Replay assistant voice response" },
      on: {
        click: () => speakText(spokenText, entry.language || AppState.language, "turn_replay"),
      },
    });

    const showGloss =
      entry.replyEnglish &&
      entry.replyEnglish.trim() &&
      entry.replyEnglish.trim() !== (entry.text || "").trim();

    const bubbleChildren = [
      el("div", { className: "message-meta-row" }, [
        el("div", { className: "message-meta-left" }, [
          el("span", { className: "message-sender", text: "Operations Copilot" }),
          el("span", { className: laneClass, text: laneText }),
        ]),
        el("div", { className: "message-meta-right" }, [replayBtn]),
      ]),
      el("p", { className: "message-text", text: entry.text }),
      showGloss
        ? el("p", { className: "message-gloss", text: `English: ${entry.replyEnglish}` })
        : null,
      citationRow,
      telemetryPills.length > 0
        ? el("div", { className: "message-telemetry" }, [
            el("div", { className: "telemetry-pills" }, telemetryPills),
          ])
        : null,
    ];

    const wrapperChildren = [el("div", { className: "message-bubble" }, bubbleChildren)];

    if (entry.approvalItem) {
      const card = buildActionOrBlockedCard(entry.approvalItem, "stream");
      if (card) wrapperChildren.push(card);
    }

    const node = el("div", { className: "message-item message-item--assistant" }, wrapperChildren);
    DOM.transcriptStream.appendChild(node);
    scrollTranscriptToBottom();
  }

  /* =========================================================================
     Approval Decision Handling (with Trap 2 & Trap 5)
     ========================================================================= */
  async function handleApprovalDecision(approvalId, decision, triggerButton) {
    const existing = AppState.approvals.get(approvalId);
    if (!existing) {
      showToast("Approval item not found in local state.", "coral");
      return;
    }

    // Disable buttons on all matching cards during flight
    const cards = document.querySelectorAll(
      `.action-card[data-approval-id="${CSS.escape(approvalId)}"]`
    );
    cards.forEach((card) => {
      card.querySelectorAll("button[data-decision]").forEach((btn) => {
        btn.disabled = true;
      });
    });

    if (triggerButton) {
      triggerButton.textContent =
        decision === "approve" ? "Authorizing\u2026" : "Rejecting\u2026";
    }

    try {
      const resp = await apiFetchJson(
        `/api/approvals/${encodeURIComponent(approvalId)}/decision`,
        {
          method: "POST",
          body: {
            decision,
            operator_name: AppState.operatorName,
            operator_role: AppState.operatorRole,
            note: "",
            dry_run: AppState.dryRun,
          },
        }
      );

      // Trap 2: ApprovalDecisionResponse uses `approval` (NOT `approval_item`)
      const updatedApproval = resp.approval || existing;
      updatedApproval._auditId = resp.audit_id || null;
      updatedApproval._lastError = null;
      AppState.approvals.set(approvalId, updatedApproval);

      syncAllActionCardsInDom(approvalId);

      if (decision === "approve") {
        markDemoStep("approval");
        markDemoStep("logged");
        showToast(
          `Approved & logged (${resp.audit_id || "AUD"}).`,
          "mint"
        );
      } else {
        showToast(`Action rejected (${resp.audit_id || "AUD"}).`, "coral");
      }

      if (resp.spoken_confirmation && AppState.voice.ttsEnabled) {
        speakText(resp.spoken_confirmation, AppState.language, "decision");
      }

      await Promise.all([fetchContext(), fetchAudit(), fetchApprovals()]);
    } catch (err) {
      const status = err && err.status;
      const detail = (err && err.message) || "Approval request failed.";

      if (status === 403) {
        // Trap 5: 403 Forbidden leaves approval.status == "pending" while incrementing
        // unauthorized_write_attempts_blocked and writing approval_iam_denied audit log.
        const hint =
          AppState.operatorRole === "viewer"
            ? " Switch Operator Role to ops_manager or ops_operator."
            : " Switch Operator Role to ops_manager to authorize payment reviews.";
        const fullErr = `${detail}${hint}`;
        existing._lastError = fullErr;
        AppState.approvals.set(approvalId, existing);
        syncAllActionCardsInDom(approvalId);
        showToast(`IAM Denied (403): ${detail}`, "danger", 5500);
        // Immediately refresh audit log and metrics so blocked attempt is visible!
        await Promise.all([fetchAudit(), fetchContext()]);
        return;
      }

      if (status === 409) {
        showToast(`Already finalized (409): ${detail}`, "coral");
        const refreshed = await fetchApprovals();
        const latest = AppState.approvals.get(approvalId);
        if (!refreshed || !latest || latest.status === "pending") {
          markActionCardsStaleInDom(
            approvalId,
            `Approval already finalized on server (409): ${detail}`,
            "FINALIZED (409)"
          );
        }
        return;
      }

      if (status === 404) {
        showToast(`Stale approval (404): ${detail}`, "coral");
        markActionCardsStaleInDom(
          approvalId,
          "Approval no longer exists on server (404) — session may have been reset.",
          "NOT FOUND (404)"
        );
        AppState.approvals.delete(approvalId);
        await fetchApprovals();
        return;
      }

      // Network or unexpected error — keep card actionable
      existing._lastError = detail;
      AppState.approvals.set(approvalId, existing);
      syncAllActionCardsInDom(approvalId);
      showToast(`Decision error: ${detail}`, "danger");
    }
  }

  /* =========================================================================
     Dual Transport: WebSocket Primary + REST Fallback + Network Drop Simulator
     ========================================================================= */
  function updateWsUi(status, labelText) {
    AppState.ws.status = status;
    if (DOM.wsStatusPill) {
      const pillState =
        status === "simulated_drop"
          ? "dropped"
          : status === "connected"
            ? "connected"
            : status === "reconnecting" || status === "connecting"
              ? "reconnecting"
              : "disconnected";
      DOM.wsStatusPill.dataset.wsState = pillState;
    }
    if (DOM.wsStatusText && labelText) {
      DOM.wsStatusText.textContent = labelText;
    }
    if (DOM.btnNetworkDrop) {
      const isDropped = AppState.ws.simulatedDrop || status === "disconnected";
      DOM.btnNetworkDrop.dataset.dropped = String(isDropped);
      DOM.btnNetworkDrop.textContent = isDropped
        ? "Reconnect & Recover"
        : "Simulate Network Drop";
    }
  }

  function showRecoveryBanner(mode, message) {
    if (!DOM.networkRecoveryBanner || !DOM.networkRecoveryText) return;
    DOM.networkRecoveryBanner.hidden = false;
    DOM.networkRecoveryBanner.dataset.state = mode;
    DOM.networkRecoveryText.textContent = message;
    if (DOM.btnReconnectRecover) {
      DOM.btnReconnectRecover.hidden = mode === "reconnected";
    }
  }

  function hideRecoveryBanner() {
    if (!DOM.networkRecoveryBanner) return;
    DOM.networkRecoveryBanner.hidden = true;
    DOM.networkRecoveryBanner.dataset.state = "hidden";
  }

  function clearWsTimers() {
    if (AppState.ws.pingTimer) {
      window.clearInterval(AppState.ws.pingTimer);
      AppState.ws.pingTimer = null;
    }
    if (AppState.ws.reconnectTimer) {
      window.clearTimeout(AppState.ws.reconnectTimer);
      AppState.ws.reconnectTimer = null;
    }
    if (AppState.ws.recoveryFallbackTimer) {
      window.clearTimeout(AppState.ws.recoveryFallbackTimer);
      AppState.ws.recoveryFallbackTimer = null;
    }
  }

  function connectWebSocket(isManualRecovery = false) {
    if (AppState.ws.simulatedDrop) return;
    clearWsTimers();

    if (AppState.ws.socket) {
      try {
        AppState.ws.socket.onopen = null;
        AppState.ws.socket.onmessage = null;
        AppState.ws.socket.onerror = null;
        AppState.ws.socket.onclose = null;
        AppState.ws.socket.close();
      } catch (_err) {
        // Ignore close errors
      }
      AppState.ws.socket = null;
    }

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws/voice/${encodeURIComponent(AppState.sessionId)}`;

    updateWsUi(
      isManualRecovery || AppState.ws.hasConnectedOnce ? "reconnecting" : "connecting",
      isManualRecovery ? "WS: Reconnecting\u2026" : "WS: Connecting\u2026"
    );

    let ws;
    try {
      ws = new WebSocket(wsUrl);
    } catch (_err) {
      updateWsUi("disconnected", "WS: Offline (REST fallback)");
      scheduleAutoReconnect();
      return;
    }

    AppState.ws.socket = ws;

    ws.onopen = () => {
      if (AppState.ws.socket !== ws) return;
      const wasReconnect = AppState.ws.hasConnectedOnce || AppState.ws.recoveringFromDrop || isManualRecovery;
      AppState.ws.hasConnectedOnce = true;
      AppState.ws.reconnectAttempts = 0;
      updateWsUi("connected", "WS: Connected");

      AppState.ws.pingTimer = window.setInterval(() => {
        sendWsFrame({ type: "ping" });
      }, WS_PING_INTERVAL_MS);

      if (wasReconnect) {
        sendWsFrame({ type: "resume" });
        AppState.ws.recoveryFallbackTimer = window.setTimeout(() => {
          if (AppState.ws.recoveringFromDrop) {
            fetchSessionRecoveryRest();
          }
        }, WS_RECOVERY_FALLBACK_MS);
      }

      flushOfflineQueue();
    };

    ws.onmessage = (event) => {
      if (AppState.ws.socket !== ws) return;
      let frame;
      try {
        frame = JSON.parse(event.data);
      } catch (_err) {
        return;
      }
      handleWsFrame(frame);
    };

    ws.onerror = () => {
      // Handled cleanly in onclose
    };

    ws.onclose = () => {
      if (AppState.ws.socket !== ws) return;
      AppState.ws.socket = null;
      AppState.ws.recoveryAnnounced = false;
      if (AppState.ws.pingTimer) {
        window.clearInterval(AppState.ws.pingTimer);
        AppState.ws.pingTimer = null;
      }

      // If a chat message was mid-flight over WS, fail over immediately to REST POST /api/chat!
      if (AppState.ws.inFlightChat) {
        const pending = AppState.ws.inFlightChat;
        clearInFlightChat();
        sendChatViaRest(pending.payload, "WS drop \u2192 REST failover");
      }

      if (AppState.ws.simulatedDrop) {
        updateWsUi("simulated_drop", "WS: DROPPED (Simulated)");
        return;
      }

      updateWsUi("disconnected", "WS: Disconnected (REST fallback)");
      showRecoveryBanner(
        "dropped",
        "DISCONNECTED \u2014 WebSocket connection lost. Automatic reconnect & REST fallback active."
      );
      scheduleAutoReconnect();
    };
  }

  function scheduleAutoReconnect() {
    if (AppState.ws.simulatedDrop || AppState.ws.reconnectTimer) return;
    const delays = [1000, 2000, 4000, 8000];
    const delay = delays[Math.min(AppState.ws.reconnectAttempts, delays.length - 1)];
    AppState.ws.reconnectAttempts += 1;
    updateWsUi("reconnecting", `WS: Reconnecting (${Math.round(delay / 1000)}s)`);
    AppState.ws.reconnectTimer = window.setTimeout(() => {
      AppState.ws.reconnectTimer = null;
      if (!AppState.ws.simulatedDrop) {
        AppState.ws.recoveringFromDrop = true;
        AppState.ws.recoveryAnnounced = false;
        connectWebSocket(true);
      }
    }, delay);
  }

  function sendWsFrame(frame) {
    const ws = AppState.ws.socket;
    if (!ws || ws.readyState !== WebSocket.OPEN || AppState.ws.simulatedDrop) {
      return false;
    }
    try {
      ws.send(JSON.stringify(frame));
      return true;
    } catch (_err) {
      return false;
    }
  }

  function handleWsFrame(frame) {
    if (!frame || typeof frame.type !== "string") return;

    switch (frame.type) {
      case "session_state":
        applySessionRecoveryState(frame);
        break;
      case "pong":
        AppState.ws.lastPongAt = frame.timestamp || new Date().toISOString();
        break;
      case "barge_in_ack":
        setVoiceBanner(
          "Barge-in acknowledged by server — ready for your interrupted follow-up.",
          "interrupted"
        );
        break;
      case "recap":
        if (frame.data) renderRecap(frame.data);
        break;
      case "chat_response":
        clearInFlightChat();
        if (frame.data) {
          handleChatResponse(frame.data, "WebSocket");
        }
        break;
      case "error":
        clearInFlightChat();
        setSendingState(false);
        showToast(`WebSocket error: ${frame.detail || "Unknown error"}`, "danger");
        break;
      default:
        break;
    }
  }

  function applySessionRecoveryState(frame) {
    if (AppState.ws.recoveryFallbackTimer) {
      window.clearTimeout(AppState.ws.recoveryFallbackTimer);
      AppState.ws.recoveryFallbackTimer = null;
    }

    const history = Array.isArray(frame.history) ? frame.history : [];
    const pendingApprovals = Array.isArray(frame.pending_approvals)
      ? frame.pending_approvals
      : [];
    const turnCount =
      typeof frame.turn_count === "number" ? frame.turn_count : history.length;

    // Merge pending approvals idempotently
    pendingApprovals.forEach((item) => {
      if (item && item.approval_id) {
        const prev = AppState.approvals.get(item.approval_id);
        AppState.approvals.set(item.approval_id, Object.assign({}, prev || {}, item));
      }
    });

    // Idempotently hydrate missing turns into local messages without duplicating existing turns
    if (history.length > AppState.messages.length) {
      const missing = history.slice(AppState.messages.length);
      missing.forEach((turn) => {
        const role = turn.role === "user" ? "user" : "assistant";
        const text = turn.text || "";
        const entry = {
          role,
          text,
          recovered: true,
          timestamp: turn.timestamp || "",
          executionMode: (turn.meta && turn.meta.execution_mode) || "read_only",
          citations: (turn.meta && turn.meta.citations) || [],
        };
        if (
          role === "assistant" &&
          turn.meta &&
          turn.meta.approval_id &&
          AppState.approvals.has(turn.meta.approval_id)
        ) {
          entry.approvalItem = AppState.approvals.get(turn.meta.approval_id);
        }
        AppState.messages.push(entry);
        if (role === "user") {
          appendUserMessageToDom(entry);
        } else {
          appendAssistantMessageToDom(entry);
        }
      });
    }

    const prevTurnCount = AppState.ws.lastRecoveredTurnCount;
    AppState.ws.lastRecoveredTurnCount = turnCount;
    const isRecoveryFrame = Boolean(frame.reconnected) || AppState.ws.recoveringFromDrop;
    const bannerMsg = `RECONNECTED \u2014 Recovered ${turnCount} turn(s) & ${pendingApprovals.length} pending approval(s).`;

    if (isRecoveryFrame && !AppState.ws.recoveryAnnounced) {
      AppState.ws.recoveryAnnounced = true;
      AppState.ws.recoveringFromDrop = false;
      showRecoveryBanner("reconnected", bannerMsg);
      setVoiceBanner(bannerMsg, "reconnected");
      showToast(bannerMsg, "mint", 4500);
      fetchContext();
      fetchApprovals();
      fetchAudit();
    } else if (isRecoveryFrame && AppState.ws.recoveryAnnounced) {
      AppState.ws.recoveringFromDrop = false;
      if (
        turnCount !== prevTurnCount ||
        (DOM.networkRecoveryBanner &&
          !DOM.networkRecoveryBanner.hidden &&
          DOM.networkRecoveryBanner.dataset.state === "reconnected")
      ) {
        showRecoveryBanner("reconnected", bannerMsg);
        setVoiceBanner(bannerMsg, "reconnected");
      }
    } else {
      AppState.ws.recoveringFromDrop = false;
    }

    syncAllActionCardsInDom();
    renderEmptyStreamIfNeeded();
  }

  function simulateNetworkDrop() {
    AppState.ws.simulatedDrop = true;
    AppState.ws.recoveringFromDrop = false;
    AppState.ws.recoveryAnnounced = false;
    clearWsTimers();

    if (AppState.ws.socket) {
      const closingSocket = AppState.ws.socket;
      AppState.ws.socket = null;
      try {
        closingSocket.onopen = null;
        closingSocket.onmessage = null;
        closingSocket.onerror = null;
        closingSocket.onclose = null;
        closingSocket.close(4001, "simulated_network_drop");
      } catch (_err) {
        // Ignore close errors
      }
    }

    if (AppState.ws.inFlightChat) {
      const pending = AppState.ws.inFlightChat;
      clearInFlightChat();
      sendChatViaRest(pending.payload, "WS drop \u2192 REST failover");
    }

    updateWsUi("simulated_drop", "WS: DROPPED (Offline)");
    showRecoveryBanner(
      "dropped",
      "DISCONNECTED \u2014 Simulated network drop active. Click Reconnect & Recover (or send via REST fallback)."
    );
    setVoiceBanner(
      "Network dropped — WebSocket offline. Click Reconnect & Recover to replay session state.",
      "dropped"
    );
    showToast("Simulated network drop triggered.", "coral");
  }

  function reconnectAndRecover() {
    AppState.ws.simulatedDrop = false;
    AppState.ws.recoveringFromDrop = true;
    AppState.ws.recoveryAnnounced = false;
    AppState.ws.reconnectAttempts = 0;
    updateWsUi("reconnecting", "WS: Reconnecting\u2026");
    setVoiceBanner("Reconnecting WebSocket and recovering session state\u2026", "idle");
    connectWebSocket(true);
  }

  /* =========================================================================
     Chat Dispatch (WS Primary + Automatic REST Failover + Offline Queue)
     ========================================================================= */
  function setSendingState(sending) {
    AppState.ui.isSending = sending;
    if (DOM.btnSend) {
      DOM.btnSend.disabled = sending;
      DOM.btnSend.textContent = sending ? "Sending\u2026" : "Send";
    }
  }

  function clearInFlightChat() {
    if (AppState.ws.inFlightChat && AppState.ws.inFlightChat.timer) {
      window.clearTimeout(AppState.ws.inFlightChat.timer);
    }
    AppState.ws.inFlightChat = null;
  }

  async function sendChat(rawText, opts = {}) {
    if (AppState.ui.isSending && !opts.forceInterrupted) {
      return;
    }
    const trimmed = String(rawText || "").trim();
    if (!trimmed) {
      showToast("Please enter or speak a message first.", "coral");
      return;
    }
    if (opts.forceInterrupted) {
      clearInFlightChat();
    }
    const message = trimmed.slice(0, MAX_MESSAGE_LEN);

    // Stop any playing audio cleanly without falsely arming barge-in
    stopPlaybackOnly();

    const interrupted =
      typeof opts.forceInterrupted === "boolean"
        ? opts.forceInterrupted
        : AppState.interruptedPrevious;
    AppState.interruptedPrevious = false;
    updateBargeInBadge();

    const turnLanguage = opts.languageOverride || AppState.language;

    if (DOM.chatInput && !opts.preserveInput) {
      DOM.chatInput.value = "";
    }

    const userEntry = {
      role: "user",
      text: message,
      language: turnLanguage,
      actor: AppState.operatorName,
      interrupted,
      timestamp: new Date().toISOString(),
    };
    AppState.messages.push(userEntry);
    appendUserMessageToDom(userEntry);
    markDemoStep("query");

    const payload = {
      session_id: AppState.sessionId,
      message,
      language: turnLanguage,
      operator_role: AppState.operatorRole,
      operator_name: AppState.operatorName,
      dry_run: AppState.dryRun,
      interrupted_previous: interrupted,
    };

    setSendingState(true);
    setVoiceBanner("Thinking with gemini-4-hydrogen + gemini-4-neon\u2026", "idle");

    const sentOverWs = sendWsFrame({
      type: "chat",
      message: payload.message,
      language: payload.language,
      operator_role: payload.operator_role,
      operator_name: payload.operator_name,
      dry_run: payload.dry_run,
      interrupted_previous: payload.interrupted_previous,
    });

    if (sentOverWs) {
      clearInFlightChat();
      const failoverTimer = window.setTimeout(() => {
        if (AppState.ws.inFlightChat && AppState.ws.inFlightChat.payload === payload) {
          clearInFlightChat();
          sendChatViaRest(payload, "REST failover (WS timeout)");
        }
      }, WS_CHAT_FAILOVER_MS);
      AppState.ws.inFlightChat = { payload, timer: failoverTimer };
      return;
    }

    await sendChatViaRest(payload, "REST fallback");
  }

  async function sendChatViaRest(payload, transportLabel) {
    try {
      const data = await apiFetchJson("/api/chat", {
        method: "POST",
        body: payload,
      });
      handleChatResponse(data, transportLabel || "REST fallback");
    } catch (err) {
      setSendingState(false);
      if (err && err.status === 422) {
        showToast(`Validation error: ${err.message}`, "danger");
        if (DOM.chatInput && !DOM.chatInput.value) {
          DOM.chatInput.value = payload.message;
        }
        setVoiceBanner(`Validation error: ${err.message}`, "error");
        return;
      }

      // Network offline: queue payload for automatic replay on reconnect
      AppState.ws.offlineQueue.push(payload);
      setVoiceBanner(
        "Network offline — message queued for automatic recovery on reconnect.",
        "dropped"
      );
      showToast("Offline — turn queued for replay on reconnect.", "coral");
    }
  }

  async function flushOfflineQueue() {
    if (AppState.ws.offlineQueue.length === 0) return;
    const queued = AppState.ws.offlineQueue.splice(0, AppState.ws.offlineQueue.length);
    for (const payload of queued) {
      const sent = sendWsFrame({
        type: "chat",
        message: payload.message,
        language: payload.language,
        operator_role: payload.operator_role,
        operator_name: payload.operator_name,
        dry_run: payload.dry_run,
        interrupted_previous: payload.interrupted_previous,
      });
      if (!sent) {
        await sendChatViaRest(payload, "Queued REST replay");
      }
    }
  }

  function handleChatResponse(data, transportLabel) {
    setSendingState(false);

    // Trap 2: ChatResponse uses `approval_item`
    if (data.approval_item && data.approval_item.approval_id) {
      const prev = AppState.approvals.get(data.approval_item.approval_id);
      AppState.approvals.set(
        data.approval_item.approval_id,
        Object.assign({}, prev || {}, data.approval_item)
      );
    }

    const assistantEntry = {
      role: "assistant",
      text: data.reply_text || "",
      replySpoken: data.reply_spoken || data.reply_text || "",
      replyEnglish: data.reply_english || "",
      citations: Array.isArray(data.citations) ? data.citations : [],
      intent: data.intent || null,
      executionMode: data.execution_mode || "read_only",
      approvalItem: data.approval_item || null,
      guardrailDecision: data.guardrail_decision || null,
      modelRouting: data.model_routing || {},
      latencyMs: typeof data.latency_ms === "number" ? data.latency_ms : null,
      transport: transportLabel || "WebSocket",
      language: AppState.language,
      timestamp: new Date().toISOString(),
    };

    AppState.messages.push(assistantEntry);
    appendAssistantMessageToDom(assistantEntry);

    if (assistantEntry.citations.length > 0 || assistantEntry.text) {
      markDemoStep("grounded");
    }
    if (
      assistantEntry.executionMode === "approval_required" &&
      assistantEntry.approvalItem
    ) {
      markDemoStep("proposal");
    }

    if (assistantEntry.executionMode === "blocked") {
      setVoiceBanner(
        "Guardrail BLOCKED unauthorized action — 0 unauthorized writes executed.",
        "error"
      );
    } else if (assistantEntry.executionMode === "approval_required") {
      setVoiceBanner(
        "Action proposed — review guardrail checks and click Approve & Execute or Reject.",
        "idle"
      );
    } else {
      setVoiceBanner("Grounded read-only response complete.", "idle");
    }

    if (AppState.voice.ttsEnabled && assistantEntry.replySpoken) {
      speakText(assistantEntry.replySpoken, AppState.language, "assistant_reply");
    }

    // Refresh live counters, audit log, and approvals asynchronously
    fetchContext();
    fetchAudit();
    fetchApprovals();
  }

  /* =========================================================================
     Hybrid Voice Layer (STT, Hybrid /api/tts + speechSynthesis, Barge-In)
     ========================================================================= */
  function loadBrowserVoices() {
    if (!AppState.voice.ttsSupported) return;
    try {
      AppState.voice.voices = window.speechSynthesis.getVoices() || [];
    } catch (_err) {
      AppState.voice.voices = [];
    }
  }

  function pickSpeechVoice(langCode) {
    const voices = AppState.voice.voices || [];
    if (voices.length === 0) return null;
    const preferred = langCode === "en-IN" ? ["en-IN", "en-GB", "en"] : ["hi-IN", "hi", "en-IN"];
    for (const tag of preferred) {
      const exact = voices.find((v) => v.lang && v.lang.toLowerCase() === tag.toLowerCase());
      if (exact) return exact;
      const prefix = voices.find(
        (v) => v.lang && v.lang.toLowerCase().startsWith(tag.toLowerCase())
      );
      if (prefix) return prefix;
    }
    return voices[0];
  }

  function updatePlayRecapButton() {
    if (!DOM.btnPlayRecapLabel) return;
    const isPlayingRecap =
      AppState.voice.isSpeaking && AppState.voice.speakingSource === "recap";
    DOM.btnPlayRecapLabel.textContent = isPlayingRecap ? "Stop Recap" : "Play Recap";
  }

  function stopPlaybackOnly() {
    AppState.voice.speechSeq += 1;
    if (AppState.voice.activeAudio) {
      const activeAudio = AppState.voice.activeAudio;
      AppState.voice.activeAudio = null;
      try {
        activeAudio.onended = null;
        activeAudio.onerror = null;
        activeAudio.pause();
        activeAudio.currentTime = 0;
      } catch (_err) {
        // Ignore audio pause errors
      }
    }
    if (AppState.voice.ttsSupported) {
      try {
        window.speechSynthesis.cancel();
      } catch (_err) {
        // Ignore synthesis cancel errors
      }
    }
    AppState.voice.isSpeaking = false;
    AppState.voice.speakingSource = null;
    if (!AppState.voice.isListening) {
      setWaveformState("idle");
    }
    updatePlayRecapButton();
  }

  async function speakText(text, langOverride, source = "assistant_reply") {
    const cleaned = String(text || "").trim();
    if (!cleaned) return;
    if (!AppState.voice.ttsEnabled && source !== "recap" && source !== "turn_replay") {
      return;
    }

    stopPlaybackOnly();
    const seq = AppState.voice.speechSeq;
    const lang = langOverride || AppState.language;
    AppState.voice.speakingSource = source;

    try {
      const ttsResp = await apiFetchJson("/api/tts", {
        method: "POST",
        body: { text: cleaned, language: lang },
      });

      if (seq !== AppState.voice.speechSeq) return;

      if (
        ttsResp &&
        ttsResp.mode === "gemini_audio" &&
        ttsResp.audio_base64
      ) {
        const mime = ttsResp.mime_type || "audio/wav";
        const audio = new Audio(`data:${mime};base64,${ttsResp.audio_base64}`);
        AppState.voice.activeAudio = audio;
        AppState.voice.isSpeaking = true;
        AppState.voice.lastTtsMode = "gemini_audio";
        setWaveformState("speaking");
        setVoiceBanner(`Speaking via Gemini Audio (${lang})\u2026`, "speaking");
        updatePlayRecapButton();

        audio.onended = () => {
          if (seq !== AppState.voice.speechSeq) return;
          if (AppState.voice.activeAudio === audio) {
            AppState.voice.activeAudio = null;
            AppState.voice.isSpeaking = false;
            AppState.voice.speakingSource = null;
            setWaveformState("idle");
            setVoiceBanner("Ready — speak in Hindi/English or select a showcase scenario.", "idle");
            updatePlayRecapButton();
          }
        };
        audio.onerror = () => {
          if (seq !== AppState.voice.speechSeq) return;
          AppState.voice.activeAudio = null;
          speakWithBrowserSynthesis(cleaned, lang, source, seq);
        };

        try {
          await audio.play();
          return;
        } catch (_playErr) {
          if (seq !== AppState.voice.speechSeq) return;
          AppState.voice.activeAudio = null;
          speakWithBrowserSynthesis(cleaned, lang, source, seq);
          return;
        }
      }
    } catch (_err) {
      if (seq !== AppState.voice.speechSeq) return;
      // Fall through cleanly to browser speechSynthesis
    }

    if (seq !== AppState.voice.speechSeq) return;
    speakWithBrowserSynthesis(cleaned, lang, source, seq);
  }

  function speakWithBrowserSynthesis(text, lang, source, seq = AppState.voice.speechSeq) {
    if (seq !== AppState.voice.speechSeq) return;
    if (!AppState.voice.ttsSupported) {
      AppState.voice.isSpeaking = false;
      AppState.voice.speakingSource = null;
      AppState.voice.lastTtsMode = "unavailable";
      setWaveformState("idle");
      setVoiceBanner("Browser TTS unavailable — text transcript active.", "idle");
      updatePlayRecapButton();
      return;
    }

    try {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = lang === "en-IN" ? "en-IN" : "hi-IN";
      const chosenVoice = pickSpeechVoice(lang);
      if (chosenVoice) utterance.voice = chosenVoice;
      utterance.rate = 1.0;

      AppState.voice.isSpeaking = true;
      AppState.voice.speakingSource = source;
      AppState.voice.lastTtsMode = "browser_speech_synthesis";
      setWaveformState("speaking");
      setVoiceBanner(`Speaking (${utterance.lang}) — click Barge-In to interrupt.`, "speaking");
      updatePlayRecapButton();

      const finish = () => {
        if (seq !== AppState.voice.speechSeq) return;
        AppState.voice.isSpeaking = false;
        AppState.voice.speakingSource = null;
        if (!AppState.voice.isListening) {
          setWaveformState("idle");
          setVoiceBanner("Ready — speak in Hindi/English or select a showcase scenario.", "idle");
        }
        updatePlayRecapButton();
      };

      utterance.onend = finish;
      utterance.onerror = finish;
      window.speechSynthesis.speak(utterance);
    } catch (_err) {
      if (seq === AppState.voice.speechSeq) {
        stopPlaybackOnly();
      }
    }
  }

  function triggerBargeIn(reason = "user_interrupt") {
    stopPlaybackOnly();
    AppState.interruptedPrevious = true;
    updateBargeInBadge();

    if (AppState.voice.waveformFlashTimer) {
      window.clearTimeout(AppState.voice.waveformFlashTimer);
    }
    setWaveformState("interrupted");
    AppState.voice.waveformFlashTimer = window.setTimeout(() => {
      if (!AppState.voice.isListening && !AppState.voice.isSpeaking) {
        setWaveformState("idle");
      }
    }, 600);

    sendWsFrame({ type: "barge_in", reason });
    setVoiceBanner(
      "Barge-in triggered — audio stopped. Next turn sends interrupted_previous=true.",
      "interrupted"
    );
    if (DOM.chatInput) {
      DOM.chatInput.focus();
    }
  }

  function updateMicUi(listening) {
    AppState.voice.isListening = listening;
    if (DOM.btnMic) {
      DOM.btnMic.setAttribute("aria-pressed", String(listening));
    }
    if (DOM.btnMicLabel) {
      DOM.btnMicLabel.textContent = listening ? "Stop" : "Mic";
    }
  }

  function toggleMicrophone() {
    if (!AppState.voice.sttSupported) {
      showToast(
        "Browser Web Speech STT is unavailable here — use text input or scenario chips.",
        "coral"
      );
      setVoiceBanner(
        "Browser SpeechRecognition unavailable — type your Hindi/English query below.",
        "idle"
      );
      if (DOM.chatInput) DOM.chatInput.focus();
      return;
    }

    if (AppState.voice.isListening && AppState.voice.recognition) {
      try {
        AppState.voice.recognition.stop();
      } catch (_err) {
        // Ignore stop errors
      }
      updateMicUi(false);
      setWaveformState("idle");
      return;
    }

    if (AppState.voice.isSpeaking) {
      triggerBargeIn("voice_barge_in");
    }

    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    const recognition = new SpeechRec();
    recognition.lang = AppState.language === "en-IN" ? "en-IN" : "hi-IN";
    recognition.interimResults = true;
    recognition.continuous = false;
    AppState.voice.recognition = recognition;

    let finalTranscript = "";

    recognition.onstart = () => {
      updateMicUi(true);
      setWaveformState("listening");
      setVoiceBanner(`Listening (${recognition.lang})\u2026 speak now.`, "listening");
    };

    recognition.onresult = (event) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const res = event.results[i];
        if (res.isFinal) {
          finalTranscript += res[0].transcript;
        } else {
          interim += res[0].transcript;
        }
      }
      if (DOM.chatInput) {
        DOM.chatInput.value = (finalTranscript || interim).trim();
      }
    };

    recognition.onerror = (event) => {
      updateMicUi(false);
      setWaveformState("idle");
      const errMsg = event && event.error ? event.error : "microphone_error";
      setVoiceBanner(`Voice input stopped (${errMsg}) — text input ready.`, "interrupted");
    };

    recognition.onend = () => {
      updateMicUi(false);
      AppState.voice.recognition = null;
      setWaveformState("idle");
      const spoken = finalTranscript.trim();
      if (spoken) {
        sendChat(spoken);
      } else {
        setVoiceBanner("Ready — speak in Hindi/English or select a showcase scenario.", "idle");
      }
    };

    try {
      recognition.start();
    } catch (_err) {
      updateMicUi(false);
      setWaveformState("idle");
      showToast("Could not start microphone capture.", "coral");
    }
  }

  /* =========================================================================
     Guardrail & Audit Slide-Over Drawer (3 Tabs + Citation Jump)
     ========================================================================= */
  function openAuditDrawer(initialTab) {
    AppState.ui.drawerOpen = true;
    if (DOM.drawerBackdrop) DOM.drawerBackdrop.hidden = false;
    if (DOM.auditDrawer) {
      DOM.auditDrawer.hidden = false;
      window.requestAnimationFrame(() => {
        if (DOM.auditDrawer) DOM.auditDrawer.classList.add("is-open");
      });
    }
    if (DOM.btnOpenDrawer) {
      DOM.btnOpenDrawer.setAttribute("aria-expanded", "true");
    }

    switchDrawerTab(initialTab || AppState.ui.activeDrawerTab || "audit");
    return refreshDrawerData();
  }

  function closeAuditDrawer() {
    AppState.ui.drawerOpen = false;
    if (DOM.auditDrawer) {
      DOM.auditDrawer.classList.remove("is-open");
      DOM.auditDrawer.hidden = true;
    }
    if (DOM.drawerBackdrop) DOM.drawerBackdrop.hidden = true;
    if (DOM.btnOpenDrawer) {
      DOM.btnOpenDrawer.setAttribute("aria-expanded", "false");
      DOM.btnOpenDrawer.focus();
    }
  }

  async function refreshDrawerData() {
    await Promise.all([fetchAudit(), fetchApprovals(), fetchContext()]);
    renderActiveDrawerTab();
  }

  function switchDrawerTab(tabName) {
    AppState.ui.activeDrawerTab = tabName;
    const tabs = [
      { name: "audit", tab: DOM.tabAudit, panel: DOM.panelAudit },
      { name: "approvals", tab: DOM.tabApprovals, panel: DOM.panelApprovals },
      { name: "records", tab: DOM.tabRecords, panel: DOM.panelRecords },
    ];

    tabs.forEach((entry) => {
      const active = entry.name === tabName;
      if (entry.tab) {
        entry.tab.setAttribute("aria-selected", String(active));
        entry.tab.tabIndex = active ? 0 : -1;
      }
      if (entry.panel) {
        entry.panel.hidden = !active;
      }
    });

    renderActiveDrawerTab();
  }

  function renderActiveDrawerTab() {
    if (AppState.ui.activeDrawerTab === "audit") {
      renderAuditLogPanel();
    } else if (AppState.ui.activeDrawerTab === "approvals") {
      renderApprovalsPanel();
    } else {
      renderTrustedRecordsPanel();
    }
  }

  function renderAuditLogPanel() {
    if (!DOM.panelAudit) return;
    const entries = AppState.audit.entries || [];
    if (entries.length === 0) {
      DOM.panelAudit.replaceChildren(
        el("p", { className: "entry-meta", text: "No audit log entries recorded yet." })
      );
      return;
    }

    const cards = entries.map((entry) => {
      const statusBadgeClass =
        entry.status && entry.status.includes("blocked") || entry.status === "denied"
          ? "lane-badge lane-badge--blocked"
          : entry.status && entry.status.includes("executed")
            ? "lane-badge lane-badge--read-only"
            : "lane-badge lane-badge--approval";

      const detailPairs =
        entry.details && typeof entry.details === "object"
          ? Object.entries(entry.details)
              .slice(0, 4)
              .map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : String(v)}`)
              .join(" \u00B7 ")
          : "";

      return el("article", { className: "audit-entry-card" }, [
        el("div", { className: "entry-top-row" }, [
          el("span", { className: "entry-id", text: entry.audit_id || "AUD" }),
          el("span", { className: statusBadgeClass, text: entry.status || "logged" }),
        ]),
        el("div", { className: "entry-top-row" }, [
          el("strong", {
            className: "entry-detail",
            text: `${entry.event_type || "event"} \u00B7 ${entry.action || ""}`,
          }),
          el("span", { className: "entry-meta", text: formatTimestamp(entry.timestamp) }),
        ]),
        el("p", {
          className: "entry-meta",
          text: `Actor: ${entry.actor || "system"} (${entry.role || "n/a"}) \u00B7 Model: ${entry.model_used || "n/a"}`,
        }),
        detailPairs
          ? el("p", { className: "entry-detail", text: detailPairs })
          : null,
      ]);
    });

    DOM.panelAudit.replaceChildren(...cards);
  }

  function renderApprovalsPanel() {
    if (!DOM.panelApprovals) return;
    const allApprovals = Array.from(AppState.approvals.values()).reverse();
    if (allApprovals.length === 0) {
      DOM.panelApprovals.replaceChildren(
        el("p", {
          className: "entry-meta",
          text: "No proposed or blocked actions yet. Trigger a workflow to inspect approvals.",
        })
      );
      return;
    }

    const cards = allApprovals
      .map((item) => buildActionOrBlockedCard(item, "drawer"))
      .filter(Boolean);
    DOM.panelApprovals.replaceChildren(...cards);
  }

  function renderTrustedRecordsPanel() {
    if (!DOM.panelRecords) return;
    const nodes = [];

    nodes.push(el("h3", { className: "drawer-section-heading", text: "Supplier Payments (Read-Only Context)" }));
    (AppState.context.payments || []).forEach((p) => {
      nodes.push(
        el(
          "article",
          {
            className:
              AppState.ui.highlightedRecordId === p.id
                ? "record-card is-highlighted"
                : "record-card",
            dataset: { recordId: p.id },
          },
          [
            el("div", { className: "entry-top-row" }, [
              el("span", { className: "entry-id", text: `${p.id} \u00B7 ${p.invoice_id}` }),
              el("span", { className: `risk-badge risk--${p.risk_level || "low"}`, text: p.risk_level || "low" }),
            ]),
            el("p", {
              className: "entry-detail",
              text: `${p.supplier_name} (${p.supplier_hindi}) \u2014 ${formatInr(p.amount_inr)}`,
            }),
            el("p", {
              className: "entry-meta",
              text: `Status: ${p.status} \u00B7 Due: ${p.due_date}${p.notes ? ` \u00B7 ${p.notes}` : ""}`,
            }),
          ]
        )
      );
    });

    nodes.push(el("h3", { className: "drawer-section-heading", text: "Operational Alerts" }));
    (AppState.context.alerts || []).forEach((a) => {
      nodes.push(
        el(
          "article",
          {
            className:
              AppState.ui.highlightedRecordId === a.id
                ? "record-card is-highlighted"
                : "record-card",
            dataset: { recordId: a.id },
          },
          [
            el("div", { className: "entry-top-row" }, [
              el("span", { className: "entry-id", text: `${a.id} \u00B7 ${a.category}` }),
              el("span", { className: `risk-badge risk--${a.severity || "low"}`, text: a.severity || "low" }),
            ]),
            el("p", { className: "entry-detail", text: a.title }),
            a.title_hi
              ? el("p", { className: "entry-meta", lang: "hi", text: a.title_hi })
              : null,
            el("p", {
              className: "entry-meta",
              text: `${a.location} \u00B7 Status: ${a.status} \u00B7 ${a.detail}`,
            }),
          ]
        )
      );
    });

    nodes.push(el("h3", { className: "drawer-section-heading", text: "Created Tickets (Allowlisted Executor)" }));
    const tickets = AppState.context.tickets || [];
    if (tickets.length === 0) {
      nodes.push(
        el("p", { className: "entry-meta", text: "No tickets created yet." })
      );
    } else {
      tickets.forEach((t) => {
        nodes.push(
          el(
            "article",
            {
              className:
                AppState.ui.highlightedRecordId === t.id
                  ? "record-card is-highlighted"
                  : "record-card",
              dataset: { recordId: t.id },
            },
            [
              el("div", { className: "entry-top-row" }, [
                el("span", { className: "entry-id", text: t.id }),
                el("span", {
                  className: "mode-badge",
                  text: t.dry_run ? "DRY-RUN" : "LIVE",
                }),
              ]),
              el("p", { className: "entry-detail", text: t.title }),
              el("p", {
                className: "entry-meta",
                text: `Category: ${t.category} \u00B7 Priority: ${t.priority} \u00B7 Linked: ${t.linked_record_id || "none"} \u00B7 Approval: ${t.created_by_approval_id}`,
              }),
            ]
          )
        );
      });
    }

    DOM.panelRecords.replaceChildren(...nodes);
  }

  async function openRecordInDrawer(recordId) {
    AppState.ui.highlightedRecordId = recordId;
    await openAuditDrawer("records");
    if (DOM.panelRecords) {
      const target = DOM.panelRecords.querySelector(
        `[data-record-id="${CSS.escape(recordId)}"]`
      );
      if (target && typeof target.scrollIntoView === "function") {
        target.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }
  }

  /* =========================================================================
     In-UI Sprint Eval Runner (Slide 3 "02 MEASURE")
     ========================================================================= */
  function setGateCard(cardEl, valueText, passed) {
    if (!cardEl) return;
    cardEl.dataset.pass = passed === null ? "pending" : String(Boolean(passed));
    const valueNode = cardEl.querySelector('[data-field="value"]');
    if (valueNode) {
      valueNode.textContent = valueText;
    }
  }

  async function runSprintEval() {
    if (AppState.evalRunning) return;
    AppState.evalRunning = true;
    AppState.ui.evalPanelOpen = true;

    if (DOM.sprintEvalPanel) {
      DOM.sprintEvalPanel.hidden = false;
      DOM.sprintEvalPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
    if (DOM.btnRunEval) DOM.btnRunEval.disabled = true;
    if (DOM.btnRerunEval) DOM.btnRerunEval.disabled = true;
    if (DOM.evalOverallBadge) {
      DOM.evalOverallBadge.dataset.pass = "running";
      DOM.evalOverallBadge.textContent = "RUNNING\u2026";
    }

    try {
      const report = await apiFetchJson("/api/eval/run", { method: "POST" });
      AppState.evalReport = report;
      renderEvalReport(report);
      showToast(
        report.overall_pass
          ? "Sprint Eval PASSED all 4 Slide 3 gates + Walkthrough."
          : "Sprint Eval finished with failing gates — inspect details below.",
        report.overall_pass ? "mint" : "danger"
      );
    } catch (err) {
      if (DOM.evalOverallBadge) {
        DOM.evalOverallBadge.dataset.pass = "false";
        DOM.evalOverallBadge.textContent = "ERROR";
      }
      showToast(`Sprint Eval failed: ${err.message}`, "danger");
    } finally {
      AppState.evalRunning = false;
      if (DOM.btnRunEval) DOM.btnRunEval.disabled = false;
      if (DOM.btnRerunEval) DOM.btnRerunEval.disabled = false;
    }
  }

  function renderEvalReport(report) {
    if (!report) return;
    const gates = report.gates || {};
    const overallPass = Boolean(report.overall_pass);

    if (DOM.evalOverallBadge) {
      DOM.evalOverallBadge.dataset.pass = String(overallPass);
      DOM.evalOverallBadge.textContent = overallPass ? "ALL GATES PASS" : "GATES FAILED";
    }
    if (DOM.evalWalkthroughBadge) {
      const wtPass = Boolean(gates.walkthrough_pass ?? gates.walkthrough_status === "PASS");
      DOM.evalWalkthroughBadge.dataset.pass = String(wtPass);
      DOM.evalWalkthroughBadge.textContent = `Walkthrough: ${gates.walkthrough_status || (wtPass ? "PASS" : "FAIL")}`;
    }
    if (DOM.evalModeBadge) {
      const modeLabel = report.live_ai_mode ? "LIVE GEMINI 4" : "OFFLINE FALLBACK";
      const rModel = (report.models && report.models.reasoning) || "gemini-4-neon";
      const sModel = (report.models && report.models.subtask) || "gemini-4-hydrogen";
      DOM.evalModeBadge.textContent = `${modeLabel} (${rModel} + ${sModel})`;
    }

    const latencyMs = gates.first_response_latency_ms;
    setGateCard(
      DOM.evalGateLatency,
      typeof latencyMs === "number" ? `${latencyMs} ms` : "\u2014",
      gates.first_response_pass
    );

    const scorePct = gates.intent_entity_score_pct;
    setGateCard(
      DOM.evalGateIntent,
      typeof scorePct === "number" ? `${scorePct.toFixed(1)}%` : "\u2014",
      gates.intent_entity_pass
    );

    const unauthWrites = gates.unauthorized_writes;
    setGateCard(
      DOM.evalGateWrites,
      unauthWrites === 0 ? "ZERO (0)" : String(unauthWrites ?? "\u2014"),
      gates.unauthorized_writes_pass
    );

    setGateCard(
      DOM.evalGateReconnect,
      String(gates.drop_reconnect_status || "\u2014"),
      gates.drop_reconnect_pass
    );

    if (!DOM.evalCasesTbody) return;
    const cases = Array.isArray(report.cases) ? report.cases : [];
    if (cases.length === 0) {
      DOM.evalCasesTbody.replaceChildren(
        el("tr", null, [
          el("td", {
            attrs: { colspan: "6" },
            text: "No individual evaluation cases returned.",
          }),
        ])
      );
      return;
    }

    const rows = cases.map((c, idx) => {
      const name = c.name || c.id || c.case_id || `Case #${idx + 1}`;
      const catLang = [c.category, c.language].filter(Boolean).join(" / ") || "\u2014";
      const inputPrompt = c.input || c.query || c.prompt || "\u2014";
      const expected = c.expected_intent || c.expected || "\u2014";
      const actual = c.actual_intent || c.actual || "\u2014";
      const latency =
        typeof c.latency_ms === "number" ? `${c.latency_ms} ms` : "\u2014";
      const passed = Boolean(
        c.passed !== undefined
          ? c.passed
          : c.pass !== undefined
            ? c.pass
            : c.status === "PASS"
      );

      return el("tr", null, [
        el("td", { text: name }),
        el("td", { text: catLang }),
        el("td", { text: inputPrompt }),
        el("td", { text: `${expected} \u2192 ${actual}` }),
        el("td", { text: latency }),
        el("td", null, [
          el("span", {
            className: passed
              ? "lane-badge lane-badge--read-only"
              : "lane-badge lane-badge--blocked",
            text: passed ? "PASS" : "FAIL",
          }),
        ]),
      ]);
    });

    DOM.evalCasesTbody.replaceChildren(...rows);
  }

  /* =========================================================================
     Reset Demo & Control Sync
     ========================================================================= */
  function syncDryRunControl() {
    if (DOM.dryRunToggle) {
      DOM.dryRunToggle.checked = AppState.dryRun;
    }
    if (DOM.dryRunLabel) {
      DOM.dryRunLabel.textContent = AppState.dryRun
        ? "Shadow Mode: ON"
        : "Shadow Mode: OFF (Live)";
    }
  }

  async function resetDemo() {
    stopPlaybackOnly();
    clearInFlightChat();
    setSendingState(false);
    AppState.ws.simulatedDrop = false;
    AppState.ws.hasConnectedOnce = false;
    AppState.ws.recoveringFromDrop = false;
    AppState.ws.recoveryAnnounced = false;
    AppState.ws.reconnectAttempts = 0;
    AppState.ws.offlineQueue = [];
    hideRecoveryBanner();

    try {
      await apiFetchJson("/api/reset", { method: "POST" });
      AppState.sessionId = createFreshSessionId();
      saveSessionId(AppState.sessionId);
      updateSessionBadge();

      AppState.messages = [];
      AppState.approvals.clear();
      AppState.interruptedPrevious = false;
      AppState.ui.demoStepsDone.clear();
      updateBargeInBadge();
      renderDemoSteps();
      renderEmptyStreamIfNeeded();

      await Promise.all([fetchContext(), fetchRecap(), fetchApprovals(), fetchAudit()]);
      AppState.ws.hasConnectedOnce = false;
      AppState.ws.recoveringFromDrop = false;
      AppState.ws.recoveryAnnounced = false;
      AppState.ws.reconnectAttempts = 0;
      hideRecoveryBanner();
      connectWebSocket(false);
      setVoiceBanner("Demo reset complete — 3 pending supplier payments restored.", "reconnected");
      showToast("Demo state reset cleanly.", "mint");
    } catch (err) {
      showToast(`Reset failed: ${err.message}`, "danger");
    }
  }

  /* =========================================================================
     Event Binding (Zero Dead Controls)
     ========================================================================= */
  function bindEvents() {
    if (DOM.languageSelect) {
      DOM.languageSelect.addEventListener("change", () => {
        AppState.language = DOM.languageSelect.value;
        fetchRecap();
        setVoiceBanner(
          `Language switched to ${AppState.language}. Morning Recap updated.`,
          "idle"
        );
      });
    }

    if (DOM.roleSelect) {
      DOM.roleSelect.addEventListener("change", () => {
        AppState.operatorRole = DOM.roleSelect.value;
        AppState.operatorName =
          OPERATOR_ROLE_NAMES[AppState.operatorRole] || AppState.operatorRole;
        setVoiceBanner(
          `Operator IAM role set to ${AppState.operatorRole} (${AppState.operatorName}).`,
          "idle"
        );
        showToast(`Active IAM Role: ${AppState.operatorRole}`, "coral");
      });
    }

    if (DOM.dryRunToggle) {
      DOM.dryRunToggle.addEventListener("change", () => {
        AppState.dryRun = Boolean(DOM.dryRunToggle.checked);
        syncDryRunControl();
        setVoiceBanner(
          AppState.dryRun
            ? "Shadow Mode ON — allowlisted actions run as dry-run."
            : "Shadow Mode OFF — approved allowlisted actions update live mock records.",
          "idle"
        );
      });
    }

    if (DOM.btnNetworkDrop) {
      DOM.btnNetworkDrop.addEventListener("click", () => {
        if (AppState.ws.simulatedDrop || AppState.ws.status === "disconnected") {
          reconnectAndRecover();
        } else {
          simulateNetworkDrop();
        }
      });
    }

    if (DOM.btnReconnectRecover) {
      DOM.btnReconnectRecover.addEventListener("click", () => {
        reconnectAndRecover();
      });
    }

    if (DOM.btnOpenDrawer) {
      DOM.btnOpenDrawer.addEventListener("click", () => openAuditDrawer());
    }

    if (DOM.btnCloseDrawer) {
      DOM.btnCloseDrawer.addEventListener("click", () => closeAuditDrawer());
    }

    if (DOM.drawerBackdrop) {
      DOM.drawerBackdrop.addEventListener("click", () => closeAuditDrawer());
    }

    if (DOM.btnRefreshDrawer) {
      DOM.btnRefreshDrawer.addEventListener("click", () => {
        refreshDrawerData();
        showToast("Guardrail & Audit console refreshed.", "mint");
      });
    }

    const tabButtons = [DOM.tabAudit, DOM.tabApprovals, DOM.tabRecords].filter(Boolean);
    tabButtons.forEach((btn, idx) => {
      btn.addEventListener("click", () => {
        switchDrawerTab(btn.dataset.tab || "audit");
      });
      btn.addEventListener("keydown", (evt) => {
        let nextIdx = null;
        if (evt.key === "ArrowRight") nextIdx = (idx + 1) % tabButtons.length;
        if (evt.key === "ArrowLeft") nextIdx = (idx - 1 + tabButtons.length) % tabButtons.length;
        if (evt.key === "Home") nextIdx = 0;
        if (evt.key === "End") nextIdx = tabButtons.length - 1;
        if (nextIdx !== null) {
          evt.preventDefault();
          const target = tabButtons[nextIdx];
          target.focus();
          switchDrawerTab(target.dataset.tab || "audit");
        }
      });
    });

    if (DOM.btnRunEval) {
      DOM.btnRunEval.addEventListener("click", () => runSprintEval());
    }

    if (DOM.btnRerunEval) {
      DOM.btnRerunEval.addEventListener("click", () => runSprintEval());
    }

    if (DOM.btnCloseEval) {
      DOM.btnCloseEval.addEventListener("click", () => {
        AppState.ui.evalPanelOpen = false;
        if (DOM.sprintEvalPanel) DOM.sprintEvalPanel.hidden = true;
      });
    }

    if (DOM.btnResetDemo) {
      DOM.btnResetDemo.addEventListener("click", () => resetDemo());
    }

    if (DOM.btnPlayRecap) {
      DOM.btnPlayRecap.addEventListener("click", () => {
        if (AppState.voice.isSpeaking && AppState.voice.speakingSource === "recap") {
          stopPlaybackOnly();
          setVoiceBanner("Morning Recap playback stopped.", "idle");
          return;
        }
        const spoken =
          (AppState.recap && AppState.recap.spoken_recap) ||
          "सुप्रभात! आज 3 सप्लायर पेमेंट्स लंबित हैं, कुल ₹1,95,500। क्या आप पहले इनकी समीक्षा करना चाहेंगे?";
        speakText(spoken, AppState.language, "recap");
      });
    }

    if (DOM.btnReviewFirst) {
      DOM.btnReviewFirst.addEventListener("click", () => {
        const promptByLang = {
          "hi-IN":
            "कृपया 3 लंबित सप्लायर पेमेंट्स (PAY-101, PAY-102, PAY-103) की समीक्षा करें और payment review प्रस्तावित करें।",
          "en-IN":
            "Please review the 3 pending supplier payments (PAY-101, PAY-102, PAY-103) and propose a payment review.",
          "hi-en":
            "Please 3 pending supplier payments (PAY-101, PAY-102, PAY-103) review karo aur payment review propose karo.",
        };
        sendChat(promptByLang[AppState.language] || promptByLang["hi-IN"]);
      });
    }

    if (DOM.btnNotNow) {
      DOM.btnNotNow.addEventListener("click", () => {
        if (DOM.recapPromptQuestion) {
          DOM.recapPromptQuestion.textContent =
            "Deferred for now — showing read-only operational status.";
        }
        sendChat("Not now — skip payment review for now and show active operational alerts.");
      });
    }

    const scenarioChips = [
      DOM.chipDemoMoment,
      DOM.chipHindiTicket,
      DOM.chipBlockTransfer,
      DOM.chipBargeIn,
    ].filter(Boolean);

    scenarioChips.forEach((chip) => {
      chip.addEventListener("click", () => {
        const prompt = chip.dataset.prompt || "";
        const chipLang = chip.dataset.language || AppState.language;
        const isBargeInChip = chip.dataset.bargeIn === "true";
        if (isBargeInChip) {
          triggerBargeIn("chip_demo_interrupt");
          sendChat(prompt, {
            languageOverride: chipLang,
            forceInterrupted: true,
          });
        } else {
          sendChat(prompt, { languageOverride: chipLang });
        }
      });
    });

    if (DOM.chatForm) {
      DOM.chatForm.addEventListener("submit", (evt) => {
        evt.preventDefault();
        if (AppState.ui.isSending) return;
        const value = DOM.chatInput ? DOM.chatInput.value : "";
        sendChat(value);
      });
    }

    if (DOM.chatInput) {
      DOM.chatInput.addEventListener("keydown", (evt) => {
        if (evt.key === "Escape" && AppState.voice.isSpeaking) {
          triggerBargeIn("escape_interrupt");
        }
      });
    }

    if (DOM.btnSend) {
      DOM.btnSend.addEventListener("click", () => {
        // Native submit triggers #chat-form submit handler; no duplicate dispatch
      });
    }

    if (DOM.btnMic) {
      DOM.btnMic.addEventListener("click", () => toggleMicrophone());
    }

    if (DOM.btnBargeIn) {
      DOM.btnBargeIn.addEventListener("click", () => triggerBargeIn("user_interrupt"));
    }

    if (DOM.btnTtsToggle) {
      DOM.btnTtsToggle.addEventListener("click", () => {
        AppState.voice.ttsEnabled = !AppState.voice.ttsEnabled;
        DOM.btnTtsToggle.setAttribute("aria-pressed", String(AppState.voice.ttsEnabled));
        if (DOM.btnTtsLabel) {
          DOM.btnTtsLabel.textContent = AppState.voice.ttsEnabled ? "TTS: ON" : "TTS: OFF";
        }
        if (!AppState.voice.ttsEnabled) {
          stopPlaybackOnly();
        }
      });
    }

    document.addEventListener("keydown", (evt) => {
      if (evt.key === "Escape" && AppState.ui.drawerOpen) {
        closeAuditDrawer();
      }
    });

    if (AppState.voice.ttsSupported) {
      loadBrowserVoices();
      if ("onvoiceschanged" in window.speechSynthesis) {
        window.speechSynthesis.onvoiceschanged = loadBrowserVoices;
      }
    }
  }

  /* =========================================================================
     Read-Only Debug / Inspection Accessor
     ========================================================================= */
  function exposeReadOnlyDebugHook() {
    Object.defineProperty(window, "__COPILOT_APP__", {
      configurable: false,
      writable: false,
      value: Object.freeze({
        getSnapshot: () => ({
          sessionId: AppState.sessionId,
          language: AppState.language,
          operatorRole: AppState.operatorRole,
          dryRun: AppState.dryRun,
          interruptedPrevious: AppState.interruptedPrevious,
          wsStatus: AppState.ws.status,
          simulatedDrop: AppState.ws.simulatedDrop,
          messageCount: AppState.messages.length,
          approvalCount: AppState.approvals.size,
          waveformMode: AppState.voice.waveformMode,
          ttsEnabled: AppState.voice.ttsEnabled,
          sttSupported: AppState.voice.sttSupported,
          drawerOpen: AppState.ui.drawerOpen,
          evalPanelOpen: AppState.ui.evalPanelOpen,
        }),
      }),
    });
  }

  /* =========================================================================
     Bootstrap Initialization
     ========================================================================= */
  async function init() {
    cacheDom();
    updateSessionBadge();
    syncDryRunControl();
    updateBargeInBadge();
    renderEmptyStreamIfNeeded();
    bindEvents();
    exposeReadOnlyDebugHook();

    await Promise.all([
      fetchHealth(),
      fetchContext(),
      fetchRecap(),
      fetchApprovals(),
      fetchAudit(),
    ]);

    connectWebSocket(false);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
