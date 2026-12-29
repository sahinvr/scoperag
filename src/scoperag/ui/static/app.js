const ROLE_SCOPES = {
  public: ["public"],
  engineering: ["public", "engineering"],
  admin: ["public", "engineering", "admin"],
};

const state = {
  role: "public",
  tenantId: "demo",
  demoMode: false,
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

const els = {
  roleButtons: Array.from(document.querySelectorAll(".role-btn")),
  corpusBtn: document.getElementById("corpus-btn"),
  corpusCount: document.getElementById("corpus-count"),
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
      for (const btn of els.roleButtons) {
        btn.disabled = true;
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
    els.modeNote.textContent = data.read_only
      ? "Read-only demo JWT session"
      : "Interactive demo JWT session";
    updateRoleUI();
    await fetchCorpus();
  } catch (err) {
    showError(err instanceof Error ? err.message : "Failed to initialize demo session.");
  }
}

async function fetchCorpus(allowRetry = true) {
  const token = getActiveToken();
  if (!token) {
    els.corpusCount.textContent = "—";
    return;
  }
  try {
    const res = await fetch("/v1/documents?include_superseded=true", {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (res.status === 401 && allowRetry && state.demoMode && !state.manualToken) {
      await fetchDemoTokens();
      return fetchCorpus(false);
    }
    if (!res.ok) {
      throw new Error(`Failed to load authorized corpus (HTTP ${res.status}).`);
    }
    const data = await res.json();
    state.corpus = Array.isArray(data.documents) ? data.documents : [];
    state.tenantId = data.tenant_id || state.tenantId;
    els.corpusCount.textContent = String(data.active_count ?? 0);
    els.corpusDialogSubtitle.textContent =
      `Showing ${data.active_count ?? 0} active and ${data.total_count ?? 0} total versions ` +
      `visible to role "${data.role}" under PostgreSQL RLS.`;
    renderCorpusTable(state.corpus);
    updateRoleUI();
  } catch (err) {
    els.corpusCount.textContent = "!";
    showError(err instanceof Error ? err.message : "Could not load document catalog.");
  }
}

function renderCorpusTable(docs) {
  clearChildren(els.corpusTbody);
  if (!docs.length) {
    const tr = document.createElement("tr");
    const td = makeEl("td", "", "No documents are visible for this principal.");
    td.colSpan = 6;
    tr.appendChild(td);
    els.corpusTbody.appendChild(tr);
    return;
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

function wireEvents() {
  initThemeToggle();

  for (const btn of els.roleButtons) {
    btn.addEventListener("click", async () => {
      const nextRole = btn.dataset.role;
      if (!nextRole || nextRole === state.role) {
        return;
      }
      const wasStreaming = Boolean(state.streaming || state.abortController);
      if (state.abortController) {
        state.abortController.abort();
      }
      state.role = nextRole;
      updateRoleUI();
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
    els.authDialog.close();
    els.modeNote.textContent = "Using manual Bearer JWT (memory only)";
    await fetchCorpus();
  });
}

async function init() {
  wireEvents();
  updateRoleUI();
  await Promise.all([fetchHealth(), fetchDemoTokens()]);
}

init();
