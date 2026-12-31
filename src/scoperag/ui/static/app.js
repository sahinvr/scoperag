const ROLE_ORDER = ["public", "engineering", "admin"];

const ROLE_LABELS = {
  public: "Public",
  engineering: "Engineering",
  admin: "Admin",
};

const ROLE_SCOPES = {
  public: ["public"],
  engineering: ["public", "engineering"],
  admin: ["public", "engineering", "admin"],
};

const RBAC_TRAP_PROMPT = "What is the Senior Software Engineer L5 salary band?";

const state = {
  view: "gate",
  selectedGateRole: "public",
  previewRole: null,
  role: "public",
  tenantId: "demo",
  demoMode: false,
  demoModeNote: "Read-only demo JWT session",
  loadedCorpusToken: null,
  roleDocCounts: { public: 7, engineering: 13, admin: 18 },
  tokens: { public: null, engineering: null, admin: null },
  manualToken: null,
  hasResult: false,
  streaming: false,
  abortController: null,
  candidates: [],
  invalidCitations: [],
  rawAnswer: "",
  abstained: false,
  abstainReason: null,
  corpus: [],
};

let demoTokensPromise = null;

const els = {
  accessGate: document.getElementById("access-gate"),
  workspaceShell: document.getElementById("workspace-shell"),
  gateHeading: document.getElementById("gate-heading"),
  queryHeading: document.getElementById("query-heading"),
  gateTabs: Array.from(document.querySelectorAll(".gate-tab")),
  tabDemo: document.getElementById("tab-demo-roles"),
  tabJwt: document.getElementById("tab-jwt-signin"),
  panelDemo: document.getElementById("panel-demo-roles"),
  panelJwt: document.getElementById("panel-jwt-signin"),
  gateDemoNotice: document.getElementById("gate-demo-notice"),
  clearanceCards: Array.from(document.querySelectorAll(".clearance-card")),
  gateEnterBtn: document.getElementById("gate-enter-btn"),
  gateTrapBtn: document.getElementById("gate-trap-btn"),
  gateJwtForm: document.getElementById("gate-jwt-form"),
  gateJwtInput: document.getElementById("gate-jwt-input"),
  gateJwtError: document.getElementById("gate-jwt-error"),
  gateJwtSubmit: document.getElementById("gate-jwt-submit"),
  gateReturnBtn: document.getElementById("gate-return-btn"),
  gateStage: document.querySelector(".gate-stage"),
  isoStage: document.getElementById("iso-stage"),
  isoStack: document.getElementById("iso-stack"),
  isoLayers: Array.from(document.querySelectorAll(".iso-layer")),
  isoStatusChip: document.getElementById("iso-status-chip"),
  gateSqlRoles: document.getElementById("gate-sql-roles"),
  gateSqlSummary: document.getElementById("gate-sql-summary"),
  roleButtons: Array.from(document.querySelectorAll(".role-btn")),
  corpusBtn: document.getElementById("corpus-btn"),
  corpusCount: document.getElementById("corpus-count"),
  auditBtn: document.getElementById("audit-btn"),
  authBtn: document.getElementById("auth-btn"),
  healthPill: document.getElementById("health-pill"),
  healthLabel: document.getElementById("health-label"),
  themeToggle: document.getElementById("theme-toggle"),
  rlsScopeText: document.getElementById("rls-scope-text"),
  modeNote: document.getElementById("mode-note"),
  activeRoleBadge: document.getElementById("active-role-badge"),
  announcer: document.getElementById("status-announcer"),
  scenarioButtons: Array.from(document.querySelectorAll(".scenario-btn")),
  queryForm: document.getElementById("query-form"),
  queryInput: document.getElementById("query-input"),
  modeSelect: document.getElementById("mode-select"),
  topkSelect: document.getElementById("topk-select"),
  runBtn: document.getElementById("run-btn"),
  stopBtn: document.getElementById("stop-btn"),
  errorBanner: document.getElementById("error-banner"),
  streamBadge: document.getElementById("stream-badge"),
  abstainBanner: document.getElementById("abstain-banner"),
  abstainReason: document.getElementById("abstain-reason"),
  answerBody: document.getElementById("answer-body"),
  traceFooter: document.getElementById("trace-footer"),
  traceId: document.getElementById("trace-id"),
  providerUsed: document.getElementById("provider-used"),
  citationCheck: document.getElementById("citation-check"),
  candidateSummary: document.getElementById("candidate-summary"),
  latencyPanel: document.getElementById("latency-panel"),
  latencyTotal: document.getElementById("latency-total"),
  barEmbed: document.getElementById("bar-embed"),
  barSearch: document.getElementById("bar-search"),
  barRerank: document.getElementById("bar-rerank"),
  barLlm: document.getElementById("bar-llm"),
  latEmbed: document.getElementById("lat-embed"),
  latSearch: document.getElementById("lat-search"),
  latRerank: document.getElementById("lat-rerank"),
  latLlm: document.getElementById("lat-llm"),
  candidateList: document.getElementById("candidate-list"),
  corpusDialog: document.getElementById("corpus-dialog"),
  corpusDialogSubtitle: document.getElementById("corpus-dialog-subtitle"),
  corpusTbody: document.getElementById("corpus-tbody"),
  diffPanel: document.getElementById("diff-panel"),
  diffTitle: document.getElementById("diff-title"),
  diffMeta: document.getElementById("diff-meta"),
  diffCounts: document.getElementById("diff-counts"),
  diffCloseBtn: document.getElementById("diff-close-btn"),
  diffError: document.getElementById("diff-error"),
  diffLines: document.getElementById("diff-lines"),
  auditDialog: document.getElementById("audit-dialog"),
  auditDialogSubtitle: document.getElementById("audit-dialog-subtitle"),
  auditAbstainedOnly: document.getElementById("audit-abstained-only"),
  auditRefreshBtn: document.getElementById("audit-refresh-btn"),
  auditError: document.getElementById("audit-error"),
  auditTbody: document.getElementById("audit-tbody"),
  authDialog: document.getElementById("auth-dialog"),
  authForm: document.getElementById("auth-form"),
  jwtInput: document.getElementById("jwt-input"),
};

function clearChildren(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

function makeEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) {
    el.className = className;
  }
  if (text !== undefined && text !== null) {
    el.textContent = String(text);
  }
  return el;
}

function announce(message) {
  els.announcer.textContent = "";
  window.setTimeout(() => {
    els.announcer.textContent = message;
  }, 40);
}

function showError(message) {
  if (!message) {
    els.errorBanner.hidden = true;
    els.errorBanner.textContent = "";
    return;
  }
  els.errorBanner.textContent = message;
  els.errorBanner.hidden = false;
}

function showGateJwtError(message) {
  if (!message) {
    els.gateJwtError.hidden = true;
    els.gateJwtError.textContent = "";
    return;
  }
  els.gateJwtError.textContent = message;
  els.gateJwtError.hidden = false;
}

function getActiveToken() {
  if (state.manualToken) {
    return state.manualToken;
  }
  return state.tokens[state.role] || null;
}

function formatMs(value) {
  const num = Number(value || 0);
  if (!Number.isFinite(num)) {
    return "0 ms";
  }
  return num >= 100 ? `${Math.round(num)} ms` : `${num.toFixed(1)} ms`;
}

function formatScore(value, digits = 3) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) {
    return "—";
  }
  return Number(value).toFixed(digits);
}

function prefersReducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function safeSessionGet(key) {
  try {
    return window.sessionStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeSessionSet(key, value) {
  try {
    window.sessionStorage.setItem(key, value);
  } catch {
    // Ignore storage restriction errors in private contexts.
  }
}

function safeSessionRemove(key) {
  try {
    window.sessionStorage.removeItem(key);
  } catch {
    // Ignore storage restriction errors in private contexts.
  }
}

/* ---------- Two-state Dark / Light Theme Toggle (Modern Web Guidance) ---------- */

function getSystemScheme() {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function getCurrentRenderedScheme() {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const content = meta ? meta.getAttribute("content") : "light dark";
  if (content === "light" || content === "dark") {
    return content;
  }
  return getSystemScheme();
}

function applySchemeMeta(value) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) {
    meta.setAttribute("content", value === "light" || value === "dark" ? value : "light dark");
  }
}

function initThemeToggle() {
  els.themeToggle.addEventListener("click", () => {
    const rendered = getCurrentRenderedScheme();
    const target = rendered === "dark" ? "light" : "dark";
    const system = getSystemScheme();
    try {
      if (target === system) {
        localStorage.removeItem("color-scheme");
        applySchemeMeta("light dark");
      } else {
        localStorage.setItem("color-scheme", target);
        applySchemeMeta(target);
      }
    } catch {
      applySchemeMeta(target);
    }
  });

  window.addEventListener("storage", (event) => {
    if (event.key === "color-scheme") {
      applySchemeMeta(event.newValue);
    }
  });
}

/* ---------- 2.5D Access Clearance Gate & View Transitions ---------- */

function getTotalActiveDocs() {
  return Math.max(
    state.roleDocCounts.public,
    state.roleDocCounts.engineering,
    state.roleDocCounts.admin,
  );
}

function updateGateCountLabels() {
  for (const role of ROLE_ORDER) {
    const label = document.querySelector(`[data-count-role="${role}"]`);
    if (label) {
      label.textContent = `${state.roleDocCounts[role]} active docs`;
    }
  }
}

function renderIsoStage(role) {
  const activeRole = ROLE_ORDER.includes(role) ? role : "public";
  const allowedLevels = ROLE_SCOPES[activeRole] || ["public"];
  const totalDocs = getTotalActiveDocs();
  const visibleDocs = state.roleDocCounts[activeRole] ?? totalDocs;
  const hiddenDocs = Math.max(0, totalDocs - visibleDocs);

  els.isoStage.dataset.previewRole = activeRole;

  for (const layerEl of els.isoLayers) {
    const layerRole = layerEl.dataset.layer || "";
    const unlocked = allowedLevels.includes(layerRole);
    layerEl.dataset.state = unlocked ? "unlocked" : "locked";
    const stateLabel = layerEl.querySelector(".iso-layer-state");
    if (stateLabel) {
      stateLabel.textContent = unlocked ? "Unlocked" : "Blocked by RLS";
    }
  }

  els.isoStatusChip.textContent = `${visibleDocs} of ${totalDocs} active docs`;
  els.gateSqlRoles.textContent = `'${allowedLevels.join(",")}'`;
  els.gateSqlSummary.textContent =
    hiddenDocs > 0
      ? `${visibleDocs} / ${totalDocs} active docs visible · ${hiddenDocs} filtered by DB`
      : `${visibleDocs} / ${totalDocs} active docs visible · full tenant access`;
}

function selectGateRole(role, { updatePreview = true } = {}) {
  const nextRole = ROLE_ORDER.includes(role) ? role : "public";
  state.selectedGateRole = nextRole;

  for (const card of els.clearanceCards) {
    const isSelected = card.dataset.gateRole === nextRole;
    card.setAttribute("aria-checked", isSelected ? "true" : "false");
    card.setAttribute("tabindex", isSelected ? "0" : "-1");
  }

  els.gateEnterBtn.textContent = `Enter workspace as ${ROLE_LABELS[nextRole]}`;
  if (updatePreview) {
    renderIsoStage(nextRole);
  }
}

function switchGateTab(tabName) {
  const isDemo = tabName === "demo";
  els.tabDemo.setAttribute("aria-selected", isDemo ? "true" : "false");
  els.tabJwt.setAttribute("aria-selected", isDemo ? "false" : "true");
  els.panelDemo.hidden = !isDemo;
  els.panelJwt.hidden = isDemo;
}

function applyViewDOM(nextView) {
  state.view = nextView;
  document.body.dataset.view = nextView;
  const isGate = nextView === "gate";
  els.accessGate.hidden = !isGate;
  els.workspaceShell.hidden = isGate;
}

function setView(nextView, { animate = true, moveFocus = true, focusTarget = null } = {}) {
  const targetFocus =
    focusTarget || (nextView === "workspace" ? els.queryInput : els.gateHeading);

  const runFocus = () => {
    if (moveFocus && targetFocus && typeof targetFocus.focus === "function") {
      targetFocus.focus({ preventScroll: true });
    }
  };

  if (!animate || prefersReducedMotion() || typeof document.startViewTransition !== "function") {
    applyViewDOM(nextView);
    runFocus();
    return;
  }

  const transition = document.startViewTransition(() => {
    applyViewDOM(nextView);
  });
  transition.finished.finally(() => {
    runFocus();
  });
}

function initIsoPointerTilt() {
  if (
    !els.gateStage ||
    !els.isoStack ||
    prefersReducedMotion() ||
    !window.matchMedia("(pointer: fine)").matches
  ) {
    return;
  }

  let rafId = null;
  let targetX = 0;
  let targetY = 0;

  const commitTilt = () => {
    rafId = null;
    els.isoStack.style.setProperty("--tilt-x", `${targetX.toFixed(2)}deg`);
    els.isoStack.style.setProperty("--tilt-y", `${targetY.toFixed(2)}deg`);
  };

  els.gateStage.addEventListener("pointerenter", () => {
    if (!prefersReducedMotion()) {
      els.isoStack.classList.add("is-tilting");
    }
  });

  els.gateStage.addEventListener("pointermove", (event) => {
    if (prefersReducedMotion()) {
      return;
    }
    els.isoStack.classList.add("is-tilting");
    const rect = els.gateStage.getBoundingClientRect();
    if (!rect.width || !rect.height) {
      return;
    }
    const nx = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    const ny = ((event.clientY - rect.top) / rect.height) * 2 - 1;
    targetX = Math.max(-5, Math.min(5, nx * 5));
    targetY = Math.max(-4, Math.min(4, -ny * 4));
    if (rafId === null) {
      rafId = window.requestAnimationFrame(commitTilt);
    }
  });

  els.gateStage.addEventListener("pointerleave", () => {
    els.isoStack.classList.remove("is-tilting");
    targetX = 0;
    targetY = 0;
    if (rafId === null) {
      rafId = window.requestAnimationFrame(commitTilt);
    }
  });
}

function syncRoleSwitcherAvailability() {
  const locked = !state.demoMode || Boolean(state.manualToken);
  for (const btn of els.roleButtons) {
    btn.disabled = locked;
  }
}

async function enterWorkspace({ role, runTrap = false } = {}) {
  if (demoTokensPromise) {
    els.gateEnterBtn.disabled = true;
    els.gateTrapBtn.disabled = true;
    try {
      await demoTokensPromise;
    } finally {
      els.gateEnterBtn.disabled = !state.demoMode;
      els.gateTrapBtn.disabled = !state.demoMode;
    }
  }
  if (!state.demoMode) {
    return;
  }
  const chosenRole = ROLE_ORDER.includes(role) ? role : state.selectedGateRole;
  state.manualToken = null;
  state.previewRole = null;
  state.role = chosenRole;
  els.modeNote.textContent = state.demoModeNote;
  syncRoleSwitcherAvailability();
  safeSessionSet("scoperag.entered", "1");
  safeSessionSet("scoperag.role", chosenRole);
  updateRoleUI();
  setView("workspace");
  announce(`Entered workspace with ${chosenRole} clearance.`);
  if (state.loadedCorpusToken !== getActiveToken()) {
    await fetchCorpus();
  }
  if (runTrap) {
    els.queryInput.value = RBAC_TRAP_PROMPT;
    await runQueryStream();
  }
}

/* ---------- Header, Health & Role State ---------- */

function updateRoleUI() {
  for (const btn of els.roleButtons) {
    btn.setAttribute("aria-pressed", btn.dataset.role === state.role ? "true" : "false");
  }
  const levels = ROLE_SCOPES[state.role] || [state.role];
  els.rlsScopeText.textContent = `Tenant ${state.tenantId}: ${levels.join(", ")}`;
  els.activeRoleBadge.textContent = `role: ${state.role}`;
  els.activeRoleBadge.dataset.role = state.role;
}

async function fetchHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (data.status === "ok" && data.rls_enforced) {
      els.healthPill.dataset.state = "ok";
      const pgLabel = data.pgvector_version ? `pgvector ${data.pgvector_version}` : "RLS active";
      els.healthLabel.textContent = `RLS enforced · ${pgLabel}`;
    } else {
      els.healthPill.dataset.state = "degraded";
      els.healthLabel.textContent = data.detail || "Health degraded";
    }
  } catch {
    els.healthPill.dataset.state = "degraded";
    els.healthLabel.textContent = "Health unreachable";
  }
}

async function fetchDemoTokens() {
  try {
    const res = await fetch("/v1/demo/tokens", { method: "POST" });
    if (res.status === 404) {
      state.demoMode = false;
      els.authBtn.hidden = false;
      els.modeNote.textContent = "Demo mode disabled — provide a Bearer JWT";
      syncRoleSwitcherAvailability();
      for (const card of els.clearanceCards) {
        card.disabled = true;
      }
      els.gateEnterBtn.disabled = true;
      els.gateTrapBtn.disabled = true;
      els.gateDemoNotice.textContent =
        "Demo mode is disabled on this server. Sign in using a signed Bearer JWT.";
      els.gateDemoNotice.hidden = false;
      if (!state.manualToken) {
        safeSessionRemove("scoperag.entered");
        switchGateTab("jwt");
        if (state.view !== "gate") {
          setView("gate", { animate: false, moveFocus: false });
        }
      }
      return;
    }
    if (!res.ok) {
      throw new Error(`Demo token request returned HTTP ${res.status}.`);
    }
    const data = await res.json();
    state.demoMode = true;
    state.tenantId = data.tenant_id || "demo";
    for (const item of data.tokens || []) {
      if (item.role in state.tokens) {
        state.tokens[item.role] = item.token;
      }
    }
    state.demoModeNote = data.read_only
      ? "Read-only demo JWT session"
      : "Interactive demo JWT session";
    if (!state.manualToken) {
      els.modeNote.textContent = state.demoModeNote;
    }
    syncRoleSwitcherAvailability();
    updateRoleUI();
    if (state.view === "workspace") {
      await fetchCorpus();
    }
  } catch (err) {
    showError(err instanceof Error ? err.message : "Failed to initialize demo session.");
  } finally {
    demoTokensPromise = null;
  }
}

async function fetchCorpus(allowRetry = true) {
  const token = getActiveToken();
  if (!token) {
    state.loadedCorpusToken = null;
    els.corpusCount.textContent = "—";
    return false;
  }
  try {
    const res = await fetch("/v1/documents?include_superseded=true", {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (res.status === 401 && allowRetry && state.demoMode && !state.manualToken) {
      state.loadedCorpusToken = null;
      await fetchDemoTokens();
      return fetchCorpus(false);
    }
    if (!res.ok) {
      throw new Error(`Failed to load authorized corpus (HTTP ${res.status}).`);
    }
    const data = await res.json();
    state.loadedCorpusToken = token;
    state.corpus = Array.isArray(data.documents) ? data.documents : [];
    state.tenantId = data.tenant_id || state.tenantId;
    if (data.role && ROLE_ORDER.includes(data.role) && typeof data.active_count === "number") {
      state.roleDocCounts[data.role] = data.active_count;
      updateGateCountLabels();
      renderIsoStage(state.previewRole || state.selectedGateRole);
    }
    els.corpusCount.textContent = String(data.active_count ?? 0);
    els.corpusDialogSubtitle.textContent =
      `Showing ${data.active_count ?? 0} active and ${data.total_count ?? 0} total versions ` +
      `visible to role "${data.role}" under PostgreSQL RLS.`;
    renderCorpusTable(state.corpus);
    hideDiffPanel();
    updateRoleUI();
    return true;
  } catch (err) {
    state.loadedCorpusToken = null;
    els.corpusCount.textContent = "!";
    showError(err instanceof Error ? err.message : "Could not load document catalog.");
    return false;
  }
}

function hideDiffPanel() {
  if (!els.diffPanel) {
    return;
  }
  els.diffPanel.hidden = true;
  els.diffError.hidden = true;
  els.diffError.textContent = "";
  clearChildren(els.diffLines);
}

function renderDiffPanel(data) {
  els.diffError.hidden = true;
  els.diffError.textContent = "";
  els.diffTitle.textContent = `${data.title} — v${data.from_version} → v${data.to_version}`;
  els.diffMeta.textContent = `${data.logical_doc_key} (${data.access_level})`;
  clearChildren(els.diffCounts);
  els.diffCounts.appendChild(makeEl("span", "diff-count-add", `+${data.added_lines}`));
  els.diffCounts.appendChild(makeEl("span", "diff-count-rem", `-${data.removed_lines}`));

  clearChildren(els.diffLines);
  const lines = Array.isArray(data.lines) ? data.lines : [];
  if (!lines.length) {
    const li = makeEl("li", "diff-line");
    li.dataset.kind = "context";
    li.appendChild(makeEl("span", "diff-ln", ""));
    li.appendChild(makeEl("span", "diff-ln", ""));
    li.appendChild(makeEl("span", "diff-sign", " "));
    li.appendChild(makeEl("span", "diff-text", "No content differences found."));
    els.diffLines.appendChild(li);
  } else {
    for (const line of lines) {
      const li = makeEl("li", "diff-line");
      li.dataset.kind = line.kind || "context";
      const marker = line.kind === "added" ? "+" : line.kind === "removed" ? "-" : " ";
      li.appendChild(makeEl("span", "diff-ln", line.from_line ?? ""));
      li.appendChild(makeEl("span", "diff-ln", line.to_line ?? ""));
      li.appendChild(makeEl("span", "diff-sign", marker));
      li.appendChild(makeEl("span", "diff-text", line.text ?? ""));
      els.diffLines.appendChild(li);
    }
  }
  els.diffPanel.hidden = false;
}

async function fetchDocumentDiff(logicalDocKey, allowRetry = true) {
  const token = getActiveToken();
  if (!token) {
    return;
  }
  els.diffPanel.hidden = false;
  els.diffError.hidden = true;
  els.diffError.textContent = "";
  els.diffTitle.textContent = `Loading diff for ${logicalDocKey}…`;
  els.diffMeta.textContent = "";
  clearChildren(els.diffCounts);
  clearChildren(els.diffLines);
  try {
    const url = `/v1/documents/diff?logical_doc_key=${encodeURIComponent(logicalDocKey)}`;
    const res = await fetch(url, {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (res.status === 401 && allowRetry && state.demoMode && !state.manualToken) {
      await fetchDemoTokens();
      return fetchDocumentDiff(logicalDocKey, false);
    }
    if (!res.ok) {
      let detail = `Failed to load version diff (HTTP ${res.status}).`;
      try {
        const body = await res.json();
        if (body.detail) {
          detail = String(body.detail);
        }
      } catch {
        // Keep generic message.
      }
      throw new Error(detail);
    }
    const data = await res.json();
    renderDiffPanel(data);
  } catch (err) {
    els.diffError.textContent = err instanceof Error ? err.message : "Could not load diff.";
    els.diffError.hidden = false;
  }
}

function formatAuditTime(isoValue) {
  if (!isoValue) {
    return "—";
  }
  const dt = new Date(isoValue);
  if (Number.isNaN(dt.getTime())) {
    return String(isoValue);
  }
  return dt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function formatTokenUsage(usage) {
  if (!usage || typeof usage !== "object") {
    return "—";
  }
  const inp = usage.input_tokens;
  const out = usage.output_tokens;
  if (inp === undefined && out === undefined) {
    return "—";
  }
  return `${inp ?? 0}/${out ?? 0}`;
}

function renderAuditTable(logs) {
  clearChildren(els.auditTbody);
  if (!logs.length) {
    const tr = document.createElement("tr");
    const td = makeEl("td", "", "No audit log entries are visible for this filter and role.");
    td.colSpan = 7;
    tr.appendChild(td);
    els.auditTbody.appendChild(tr);
    return;
  }
  for (const row of logs) {
    const tr = document.createElement("tr");
    tr.appendChild(makeEl("td", "num-cell", formatAuditTime(row.created_at)));

    const roleTd = document.createElement("td");
    const roleBadge = makeEl("span", "badge", row.role);
    roleBadge.dataset.access = row.role;
    roleTd.appendChild(roleBadge);
    tr.appendChild(roleTd);

    tr.appendChild(makeEl("td", "audit-query-cell", row.query_text));

    const outcomeTd = document.createElement("td");
    const outcomeBadge = makeEl("span", "badge", row.abstained ? "abstained" : "answered");
    outcomeBadge.dataset.status = row.abstained ? "superseded" : "active";
    outcomeTd.appendChild(outcomeBadge);
    tr.appendChild(outcomeTd);

    tr.appendChild(makeEl("td", "num-cell", formatScore(row.top_rerank_prob, 3)));
    const totalMs = row.latencies_ms ? row.latencies_ms.total_ms : 0;
    tr.appendChild(makeEl("td", "num-cell", formatMs(totalMs)));
    tr.appendChild(makeEl("td", "num-cell", formatTokenUsage(row.token_usage)));
    els.auditTbody.appendChild(tr);
  }
}

async function fetchAuditLogs(allowRetry = true) {
  const token = getActiveToken();
  if (!token) {
    return;
  }
  els.auditError.hidden = true;
  els.auditError.textContent = "";
  const abstainedOnly = Boolean(els.auditAbstainedOnly && els.auditAbstainedOnly.checked);
  try {
    const url = `/v1/audit?limit=30&abstained_only=${abstainedOnly ? "true" : "false"}`;
    const res = await fetch(url, {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (res.status === 401 && allowRetry && state.demoMode && !state.manualToken) {
      await fetchDemoTokens();
      return fetchAuditLogs(false);
    }
    if (!res.ok) {
      let detail = `Failed to load audit log (HTTP ${res.status}).`;
      try {
        const body = await res.json();
        if (body.detail) {
          detail = String(body.detail);
        }
      } catch {
        // Keep generic message.
      }
      throw new Error(detail);
    }
    const data = await res.json();
    const logs = Array.isArray(data.logs) ? data.logs : [];
    els.auditDialogSubtitle.textContent =
      `Showing ${data.total_returned ?? logs.length} queries (${data.abstained_count ?? 0} abstained) ` +
      `visible to role "${data.role}" under PostgreSQL RLS.`;
    renderAuditTable(logs);
  } catch (err) {
    els.auditError.textContent = err instanceof Error ? err.message : "Could not load audit log.";
    els.auditError.hidden = false;
  }
}

function renderCorpusTable(docs) {
  clearChildren(els.corpusTbody);
  if (!docs.length) {
    const tr = document.createElement("tr");
    const td = makeEl("td", "", "No documents are visible for this principal.");
    td.colSpan = 7;
    tr.appendChild(td);
    els.corpusTbody.appendChild(tr);
    return;
  }

  const versionsByKey = new Map();
  for (const doc of docs) {
    const list = versionsByKey.get(doc.logical_doc_key) || [];
    list.push(Number(doc.version));
    versionsByKey.set(doc.logical_doc_key, list);
  }

  for (const doc of docs) {
    const tr = document.createElement("tr");
    tr.appendChild(makeEl("td", "", doc.title));

    const keyTd = document.createElement("td");
    keyTd.appendChild(makeEl("code", "", doc.logical_doc_key));
    tr.appendChild(keyTd);

    const verTd = document.createElement("td");
    verTd.appendChild(makeEl("code", "", `v${doc.version}`));
    tr.appendChild(verTd);

    const statusTd = document.createElement("td");
    const statusBadge = makeEl("span", "badge", doc.status);
    statusBadge.dataset.status = doc.status;
    statusTd.appendChild(statusBadge);
    tr.appendChild(statusTd);

    const accessTd = document.createElement("td");
    const accessBadge = makeEl("span", "badge", doc.access_level);
    accessBadge.dataset.access = doc.access_level;
    accessTd.appendChild(accessBadge);
    tr.appendChild(accessTd);

    tr.appendChild(makeEl("td", "", doc.chunk_count));

    const diffTd = document.createElement("td");
    const keyVersions = (versionsByKey.get(doc.logical_doc_key) || []).sort((a, b) => a - b);
    if (keyVersions.length >= 2 && doc.status === "active") {
      const prevVer = keyVersions[keyVersions.length - 2];
      const diffBtn = makeEl(
        "button",
        "secondary-btn diff-btn",
        `Compare v${prevVer}→v${doc.version}`,
      );
      diffBtn.type = "button";
      diffBtn.addEventListener("click", () => {
        fetchDocumentDiff(doc.logical_doc_key);
      });
      diffTd.appendChild(diffBtn);
    } else {
      diffTd.textContent = "—";
    }
    tr.appendChild(diffTd);
    els.corpusTbody.appendChild(tr);
  }
}

/* ---------- Answer & Citation Rendering (Zero HTML Sinks) ---------- */

function renderAnswerText(text) {
  clearChildren(els.answerBody);
  const invalidSet = new Set(state.invalidCitations || []);
  const maxRank = state.candidates.length;
  const pattern = /\[(\d+)\]/g;
  let cursor = 0;
  let match = pattern.exec(text);

  while (match !== null) {
    if (match.index > cursor) {
      els.answerBody.appendChild(document.createTextNode(text.slice(cursor, match.index)));
    }
    const idx = Number(match[1]);
    const isInvalid = invalidSet.has(idx) || idx < 1 || idx > maxRank;
    if (!state.abstained && maxRank > 0 && !isInvalid) {
      const btn = makeEl("button", "cite-chip", `[${idx}]`);
      btn.type = "button";
      btn.setAttribute("aria-label", `Inspect source citation ${idx}`);
      btn.addEventListener("click", () => focusCandidate(idx));
      els.answerBody.appendChild(btn);
    } else if (isInvalid && !state.abstained) {
      const span = makeEl("span", "cite-chip is-invalid", `[${idx}]`);
      els.answerBody.appendChild(span);
    } else {
      els.answerBody.appendChild(document.createTextNode(match[0]));
    }
    cursor = pattern.lastIndex;
    match = pattern.exec(text);
  }

  if (cursor < text.length) {
    els.answerBody.appendChild(document.createTextNode(text.slice(cursor)));
  }
}

function focusCandidate(rank) {
  const cards = Array.from(els.candidateList.querySelectorAll(".candidate-card"));
  for (const card of cards) {
    card.classList.remove("is-highlighted");
  }
  const target = document.getElementById(`candidate-${rank}`);
  if (!target) {
    return;
  }
  target.classList.add("is-highlighted");
  const details = target.querySelector("details");
  if (details) {
    details.open = true;
    const summary = details.querySelector("summary");
    if (summary) {
      summary.focus({ preventScroll: true });
    }
  }
  target.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ---------- Retrieval Inspector Rendering ---------- */

function renderLatency(lat) {
  if (!lat) {
    els.latencyPanel.hidden = true;
    return;
  }
  const embed = Math.max(0, Number(lat.embed_ms || 0));
  const search = Math.max(0, Number(lat.search_ms || 0));
  const rerank = Math.max(0, Number(lat.rerank_ms || 0));
  const llm = Math.max(0, Number(lat.llm_ms || 0));
  const sum = Math.max(0.001, embed + search + rerank + llm);
  const total = Math.max(sum, Number(lat.total_ms || 0));

  els.latencyTotal.textContent = formatMs(total);
  els.latEmbed.textContent = formatMs(embed);
  els.latSearch.textContent = formatMs(search);
  els.latRerank.textContent = formatMs(rerank);
  els.latLlm.textContent = formatMs(llm);

  els.barEmbed.style.setProperty("--pct", `${(embed / sum) * 100}%`);
  els.barSearch.style.setProperty("--pct", `${(search / sum) * 100}%`);
  els.barRerank.style.setProperty("--pct", `${(rerank / sum) * 100}%`);
  els.barLlm.style.setProperty("--pct", `${(llm / sum) * 100}%`);
  els.latencyPanel.hidden = false;
}

function renderCandidates(candidates) {
  clearChildren(els.candidateList);
  if (!candidates || !candidates.length) {
    els.candidateSummary.textContent = "0 chunks returned";
    const li = makeEl(
      "li",
      "empty-inspector",
      "PostgreSQL RLS returned zero authorized chunks for this query and role.",
    );
    els.candidateList.appendChild(li);
    return;
  }

  els.candidateSummary.textContent = `${candidates.length} chunks ranked`;
  for (const cand of candidates) {
    const chunk = cand.chunk || {};
    const li = makeEl("li", "candidate-card");
    li.id = `candidate-${cand.final_rank}`;

    const top = makeEl("div", "cand-top");
    const titleGroup = makeEl("div", "cand-title-group");
    titleGroup.appendChild(makeEl("span", "cand-rank", `#${cand.final_rank}`));
    titleGroup.appendChild(makeEl("span", "cand-title", chunk.title || chunk.logical_doc_key));
    top.appendChild(titleGroup);

    const badges = makeEl("div", "badges");
    badges.appendChild(makeEl("span", "badge", `v${chunk.version ?? 1}`));
    const accessBadge = makeEl("span", "badge", chunk.access_level || "public");
    accessBadge.dataset.access = chunk.access_level || "public";
    badges.appendChild(accessBadge);
    top.appendChild(badges);
    li.appendChild(top);

    const crumb = chunk.section_breadcrumb || chunk.logical_doc_key || "";
    if (crumb) {
      li.appendChild(makeEl("p", "cand-breadcrumb", crumb));
    }

    const grid = makeEl("dl", "score-grid");
    const cells = [
      ["Vector", cand.vector_rank ? `#${cand.vector_rank} (${formatScore(cand.vector_score)})` : "—"],
      ["PG FTS", cand.fts_rank ? `#${cand.fts_rank}` : "—"],
      ["RRF", formatScore(cand.rrf_score, 4)],
      ["Rerank", formatScore(cand.rerank_prob, 3)],
    ];
    for (const [label, value] of cells) {
      const cell = makeEl("div", "score-cell");
      cell.appendChild(makeEl("dt", "", label));
      cell.appendChild(makeEl("dd", "", value));
      grid.appendChild(cell);
    }
    li.appendChild(grid);

    if (cand.rerank_prob !== null && cand.rerank_prob !== undefined) {
      const meter = makeEl("div", "prob-meter");
      meter.setAttribute("aria-hidden", "true");
      const pct = Math.max(0, Math.min(100, Number(cand.rerank_prob) * 100));
      const fill = makeEl("span", Number(cand.rerank_prob) < 0.25 ? "prob-fill is-low" : "prob-fill");
      fill.style.setProperty("--pct", `${pct}%`);
      meter.appendChild(fill);
      meter.appendChild(makeEl("span", "prob-threshold"));
      li.appendChild(meter);
    }

    const details = makeEl("details", "cand-details");
    details.appendChild(makeEl("summary", "", `Inspect chunk excerpt (${chunk.token_count ?? 0} tok)`));
    details.appendChild(makeEl("div", "cand-content", chunk.content || ""));
    li.appendChild(details);

    els.candidateList.appendChild(li);
  }
}

/* ---------- SSE Query Execution ---------- */

function setStreamingUI(active) {
  state.streaming = active;
  els.runBtn.disabled = active;
  els.stopBtn.hidden = !active;
  els.streamBadge.hidden = !active;
}

async function runQueryStream(allowRetry = true) {
  const queryText = els.queryInput.value.trim();
  if (!queryText) {
    return;
  }
  const token = getActiveToken();
  if (!token) {
    showError("No active Bearer JWT. Enable demo mode or set a token first.");
    els.authDialog.showModal();
    return;
  }

  if (state.abortController) {
    state.abortController.abort();
  }
  const controller = new AbortController();
  state.abortController = controller;

  showError("");
  state.rawAnswer = "";
  state.candidates = [];
  state.invalidCitations = [];
  state.abstained = false;
  state.abstainReason = null;
  els.abstainBanner.hidden = true;
  els.traceFooter.hidden = true;
  clearChildren(els.answerBody);
  els.answerBody.appendChild(makeEl("p", "empty-hint", "Retrieving authorized documents…"));
  setStreamingUI(true);

  try {
    const res = await fetch("/v1/query", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({
        query: queryText,
        mode: els.modeSelect.value,
        top_k: Number(els.topkSelect.value),
        stream: true,
      }),
      signal: controller.signal,
    });

    if (res.status === 401 && allowRetry && state.demoMode && !state.manualToken) {
      setStreamingUI(false);
      await fetchDemoTokens();
      return runQueryStream(false);
    }

    if (!res.ok) {
      let detail = `Request failed with HTTP ${res.status}.`;
      try {
        const body = await res.json();
        if (body.detail) {
          detail = String(body.detail);
        }
      } catch {
        // Keep generic message
      }
      if (res.status === 429) {
        const retry = res.headers.get("Retry-After");
        if (retry) {
          detail = `${detail} Retry after ${retry}s.`;
        }
      }
      throw new Error(detail);
    }

    if (!res.body) {
      throw new Error("Streaming response body is unavailable.");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";

      for (const block of blocks) {
        handleSseBlock(block);
      }
    }
    if (buffer.trim()) {
      handleSseBlock(buffer);
    }
    state.hasResult = true;
    announce(state.abstained ? "Query abstained due to insufficient authorized evidence." : "Query completed.");
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      announce("Query stopped.");
    } else {
      showError(err instanceof Error ? err.message : "Query failed.");
    }
  } finally {
    setStreamingUI(false);
    if (state.abortController === controller) {
      state.abortController = null;
    }
  }
}

function handleSseBlock(block) {
  let eventName = "message";
  const dataLines = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trim());
    }
  }
  if (!dataLines.length) {
    return;
  }
  let payload;
  try {
    payload = JSON.parse(dataLines.join("\n"));
  } catch {
    return;
  }

  if (eventName === "sources") {
    state.candidates = Array.isArray(payload.candidates) ? payload.candidates : [];
    state.abstained = Boolean(payload.abstained);
    state.abstainReason = payload.abstain_reason || null;
    if (state.abstained) {
      els.abstainBanner.hidden = false;
      els.abstainReason.textContent = state.abstainReason || "below abstention threshold";
    } else {
      els.abstainBanner.hidden = true;
    }
    els.traceId.textContent = payload.trace_id || "—";
    renderCandidates(state.candidates);
  } else if (eventName === "token") {
    state.rawAnswer += String(payload.delta || "");
    renderAnswerText(state.rawAnswer);
  } else if (eventName === "done") {
    state.rawAnswer = String(payload.answer || state.rawAnswer);
    state.abstained = Boolean(payload.abstained);
    state.abstainReason = payload.abstain_reason || state.abstainReason;
    state.invalidCitations = Array.isArray(payload.invalid_citations)
      ? payload.invalid_citations
      : [];
    renderAnswerText(state.rawAnswer);
    renderLatency(payload.latencies_ms);
    els.traceId.textContent = payload.trace_id || "—";
    els.providerUsed.textContent = payload.provider_used || "—";
    els.citationCheck.textContent = state.abstained
      ? "Citations: abstained"
      : state.invalidCitations.length
        ? `Citations: ${state.invalidCitations.length} invalid`
        : "Citations: verified";
    els.traceFooter.hidden = false;
  }
}

/* ---------- Event Wiring ---------- */

function wireGateEvents() {
  for (const tab of els.gateTabs) {
    tab.addEventListener("click", () => {
      switchGateTab(tab.dataset.gateTab || "demo");
    });

    tab.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") {
        return;
      }
      event.preventDefault();
      const idx = els.gateTabs.indexOf(tab);
      const nextIdx =
        event.key === "ArrowRight"
          ? (idx + 1) % els.gateTabs.length
          : (idx - 1 + els.gateTabs.length) % els.gateTabs.length;
      const nextTab = els.gateTabs[nextIdx];
      switchGateTab(nextTab.dataset.gateTab || "demo");
      nextTab.focus();
    });
  }

  for (const card of els.clearanceCards) {
    card.addEventListener("click", () => {
      const role = card.dataset.gateRole;
      if (role) {
        selectGateRole(role);
      }
    });

    card.addEventListener("pointerenter", () => {
      const role = card.dataset.gateRole;
      if (role && !card.disabled) {
        state.previewRole = role;
        renderIsoStage(role);
      }
    });

    card.addEventListener("pointerleave", () => {
      state.previewRole = null;
      renderIsoStage(state.selectedGateRole);
    });

    card.addEventListener("keydown", (event) => {
      if (
        event.key !== "ArrowDown" &&
        event.key !== "ArrowRight" &&
        event.key !== "ArrowUp" &&
        event.key !== "ArrowLeft"
      ) {
        return;
      }
      event.preventDefault();
      const currentIdx = ROLE_ORDER.indexOf(card.dataset.gateRole || "public");
      const delta = event.key === "ArrowDown" || event.key === "ArrowRight" ? 1 : -1;
      const nextRole = ROLE_ORDER[(currentIdx + delta + ROLE_ORDER.length) % ROLE_ORDER.length];
      selectGateRole(nextRole);
      const nextCard = els.clearanceCards.find((item) => item.dataset.gateRole === nextRole);
      if (nextCard) {
        nextCard.focus();
      }
    });
  }

  for (const layerEl of els.isoLayers) {
    layerEl.addEventListener("click", () => {
      const layerRole = layerEl.dataset.layer;
      if (layerRole && state.demoMode) {
        selectGateRole(layerRole);
        announce(`Selected ${layerRole} clearance layer.`);
      } else if (layerRole) {
        state.previewRole = layerRole;
        renderIsoStage(layerRole);
      }
    });

    layerEl.addEventListener("pointerenter", () => {
      const layerRole = layerEl.dataset.layer;
      if (layerRole) {
        state.previewRole = layerRole;
        renderIsoStage(layerRole);
      }
    });

    layerEl.addEventListener("pointerleave", () => {
      state.previewRole = null;
      renderIsoStage(state.selectedGateRole);
    });
  }

  els.gateEnterBtn.addEventListener("click", () => {
    enterWorkspace({ role: state.selectedGateRole });
  });

  els.gateTrapBtn.addEventListener("click", () => {
    enterWorkspace({ role: state.selectedGateRole, runTrap: true });
  });

  els.gateReturnBtn.addEventListener("click", () => {
    if (state.abortController) {
      state.abortController.abort();
    }
    state.previewRole = null;
    safeSessionRemove("scoperag.entered");
    selectGateRole(state.role);
    setView("gate");
    announce("Returned to access clearance gate.");
  });

  els.gateJwtForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const token = els.gateJwtInput.value.trim();
    if (!token) {
      return;
    }
    showGateJwtError("");
    els.gateJwtSubmit.disabled = true;
    try {
      const res = await fetch("/v1/documents?include_superseded=true", {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (!res.ok) {
        let detail = `Token rejected (HTTP ${res.status}).`;
        try {
          const body = await res.json();
          if (body.detail) {
            detail = String(body.detail);
          }
        } catch {
          // Keep default error message.
        }
        throw new Error(detail);
      }
      const data = await res.json();
      state.manualToken = token;
      state.loadedCorpusToken = token;
      state.previewRole = null;
      state.tenantId = data.tenant_id || state.tenantId;
      state.role = ROLE_ORDER.includes(data.role) ? data.role : "public";
      state.corpus = Array.isArray(data.documents) ? data.documents : [];
      if (typeof data.active_count === "number") {
        state.roleDocCounts[state.role] = data.active_count;
        updateGateCountLabels();
      }
      els.corpusCount.textContent = String(data.active_count ?? 0);
      els.corpusDialogSubtitle.textContent =
        `Showing ${data.active_count ?? 0} active and ${data.total_count ?? 0} total versions ` +
        `visible to role "${data.role}" under PostgreSQL RLS.`;
      renderCorpusTable(state.corpus);
      els.modeNote.textContent = "Using verified Bearer JWT (memory only)";
      safeSessionRemove("scoperag.entered");
      safeSessionSet("scoperag.role", state.role);
      syncRoleSwitcherAvailability();
      updateRoleUI();
      setView("workspace");
      announce(`Authenticated as ${state.role}.`);
    } catch (err) {
      state.manualToken = null;
      showGateJwtError(err instanceof Error ? err.message : "Could not verify token.");
    } finally {
      els.gateJwtSubmit.disabled = false;
    }
  });

  initIsoPointerTilt();
}

function wireEvents() {
  initThemeToggle();
  wireGateEvents();

  for (const btn of els.roleButtons) {
    btn.addEventListener("click", async () => {
      if (!state.demoMode || state.manualToken) {
        return;
      }
      const nextRole = btn.dataset.role;
      if (!nextRole || nextRole === state.role) {
        return;
      }
      const wasStreaming = Boolean(state.streaming || state.abortController);
      if (state.abortController) {
        state.abortController.abort();
      }
      state.role = nextRole;
      state.selectedGateRole = nextRole;
      safeSessionSet("scoperag.role", nextRole);
      updateRoleUI();
      selectGateRole(nextRole);
      announce(`Switched role to ${nextRole}.`);
      await fetchCorpus();
      if ((state.hasResult || wasStreaming) && els.queryInput.value.trim()) {
        await runQueryStream();
      }
    });
  }

  for (const btn of els.scenarioButtons) {
    btn.addEventListener("click", () => {
      els.queryInput.value = btn.dataset.prompt || "";
      runQueryStream();
    });
  }

  els.queryForm.addEventListener("submit", (event) => {
    event.preventDefault();
    runQueryStream();
  });

  els.stopBtn.addEventListener("click", () => {
    if (state.abortController) {
      state.abortController.abort();
    }
  });

  els.corpusBtn.addEventListener("click", () => {
    els.corpusDialog.showModal();
  });

  els.auditBtn.addEventListener("click", () => {
    els.auditDialog.showModal();
    fetchAuditLogs();
  });

  els.auditRefreshBtn.addEventListener("click", () => {
    fetchAuditLogs();
  });

  els.auditAbstainedOnly.addEventListener("change", () => {
    fetchAuditLogs();
  });

  els.diffCloseBtn.addEventListener("click", () => {
    hideDiffPanel();
  });

  els.corpusDialog.addEventListener("close", () => {
    hideDiffPanel();
  });

  els.authBtn.addEventListener("click", () => {
    els.authDialog.showModal();
  });

  for (const closeBtn of document.querySelectorAll("[data-close-dialog]")) {
    closeBtn.addEventListener("click", () => {
      const id = closeBtn.dataset.closeDialog;
      const dialog = id ? document.getElementById(id) : null;
      if (dialog && typeof dialog.close === "function") {
        dialog.close();
      }
    });
  }

  els.authForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const token = els.jwtInput.value.trim();
    if (!token) {
      return;
    }
    state.manualToken = token;
    state.loadedCorpusToken = null;
    syncRoleSwitcherAvailability();
    els.authDialog.close();
    els.modeNote.textContent = "Using manual Bearer JWT (memory only)";
    await fetchCorpus();
  });
}

async function init() {
  const params = new URLSearchParams(window.location.search);
  const forceGate = params.get("gate") === "1";
  const savedRole = safeSessionGet("scoperag.role");
  const initialRole = ROLE_ORDER.includes(savedRole) ? savedRole : "public";
  const shouldResumeWorkspace = !forceGate && safeSessionGet("scoperag.entered") === "1";

  state.role = initialRole;
  selectGateRole(initialRole);
  updateGateCountLabels();
  wireEvents();
  updateRoleUI();

  if (shouldResumeWorkspace) {
    setView("workspace", { animate: false, moveFocus: false });
  } else {
    setView("gate", { animate: false, moveFocus: false });
  }

  demoTokensPromise = fetchDemoTokens();
  await Promise.all([fetchHealth(), demoTokensPromise]);
}

init();
