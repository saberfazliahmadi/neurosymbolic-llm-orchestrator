// Neuro-Symbolic LLM Orchestrator console.
// Presentation only: all reasoning happens in the Python backend. This module calls
// the HTTP API and renders the typed payloads. Untrusted strings are only ever
// written through textContent or attributes and are never parsed as markup.

const API = {
  health: "health",
  scenarios: "v1/demo/scenarios",
  compare: "v1/demo/compare",
  corpusStats: "v1/corpus-stats",
};

const state = { scenarios: [], activeScenario: null, lastResult: null, busy: false, fromCard: false };

// --------------------------------------------------------------------------- DOM helpers

/** Create an element; string/number children become text nodes (XSS-safe). */
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  setAttrs(el, attrs);
  appendChildren(el, children);
  return el;
}

const SVG_NS = "http://www.w3.org/2000/svg";
function s(tag, attrs = {}, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined && v !== false) el.setAttribute(k, String(v));
  }
  appendChildren(el, children);
  return el;
}

function setAttrs(el, attrs) {
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "text") el.textContent = value;
    else if (key === "style" && typeof value === "object") Object.assign(el.style, value);
    else if (key.startsWith("on") && typeof value === "function") el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value === true ? "" : String(value));
  }
}

function appendChildren(el, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

function $(id) { return document.getElementById(id); }
function clear(el) { el.replaceChildren(); return el; }
function usd(v, digits = 4) { return v === null || v === undefined ? "–" : `$${Number(v).toFixed(digits)}`; }
function ms(v) { return v === null || v === undefined ? "–" : `${Number(v).toFixed(v < 10 ? 2 : 1)} ms`; }
function empty(text) { return h("p", { class: "empty" }, text); }
function subhead(text) { return h("h3", { class: "subhead" }, text); }

// --------------------------------------------------------------------------- HTTP

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body && body.detail) {
        detail = typeof body.detail === "string"
          ? body.detail
          : body.detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
      }
    } catch (_) { /* non-JSON error body */ }
    throw new Error(detail);
  }
  return res.json();
}

function showError(message) {
  const banner = $("error-banner");
  banner.textContent = `Request failed: ${message}`;
  banner.hidden = false;
}
function hideError() { $("error-banner").hidden = true; }

// --------------------------------------------------------------------------- theme & health

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const btn = $("theme-toggle");
  const next = theme === "dark" ? "light" : "dark";
  btn.setAttribute("aria-label", `Switch to ${next} mode`);
  btn.querySelector(".theme-label").textContent = next === "dark" ? "Dark" : "Light";
}

function initTheme() {
  applyTheme(document.documentElement.getAttribute("data-theme") || "light");
  $("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
    try { localStorage.setItem("nso-theme", next); } catch (_) { /* storage disabled */ }
  });
}

async function loadHealth() {
  const pill = $("mode-pill");
  try {
    const health = await api(API.health);
    const offline = health.llm_provider === "deterministic";
    pill.className = `pill ${offline ? "pill--offline" : "pill--live"}`;
    pill.textContent = offline ? "Offline Deterministic" : "Live LLM";
    pill.title = `Backend v${health.version} · provider: ${health.llm_provider}`;
  } catch (err) {
    pill.className = "pill pill--error";
    pill.textContent = "Backend unreachable";
  }
}

// --------------------------------------------------------------------------- scenarios

const CATEGORY_LABEL = {
  compliance: "Compliance · HITL",
  temporal: "Temporal SLA",
  planning: "Parallel planning",
  ordering: "Tool ordering",
  contingency: "Contingency",
  retrieval: "Retrieval & routing",
};

async function loadScenarios() {
  const grid = $("scenario-grid");
  try {
    state.scenarios = await api(API.scenarios);
  } catch (err) {
    clear(grid).append(empty(`Could not load scenarios (${err.message}).`));
    grid.setAttribute("aria-busy", "false");
    return;
  }
  clear(grid);
  for (const sc of state.scenarios) {
    const card = h(
      "button",
      { type: "button", class: "scenario-card", "aria-pressed": "false", "data-id": sc.id,
        onclick: () => selectScenario(sc) },
      h("div", { class: "scenario-card__top" },
        h("span", { class: `tag tag--lang tag--${sc.language}` }, sc.language.toUpperCase()),
        h("span", { class: "scenario-card__cat" }, CATEGORY_LABEL[sc.category] || sc.category)),
      h("span", { class: "scenario-card__title" }, sc.title),
      h("span", { class: "scenario-card__sub" }, sc.subtitle),
      h("span", { class: "scenario-card__tags" }, sc.skills_highlighted.map((t) => h("span", { class: "tag" }, t))),
    );
    grid.append(card);
  }
  grid.setAttribute("aria-busy", "false");
}

function markActiveScenario(id) {
  state.activeScenario = id;
  for (const card of document.querySelectorAll(".scenario-card[data-id]")) {
    card.setAttribute("aria-pressed", card.dataset.id === id ? "true" : "false");
  }
}

function selectScenario(sc) {
  $("query").value = sc.query;
  markActiveScenario(sc.id);
  state.fromCard = true;
  run().finally(() => { state.fromCard = false; });
}

// --------------------------------------------------------------------------- run

function setBusy(busy) {
  state.busy = busy;
  const btn = $("run-btn");
  btn.disabled = busy;
  btn.classList.toggle("is-busy", busy);
  btn.querySelector(".btn__label").textContent = busy ? "Orchestrating…" : "Run Orchestration & Compare";
  $("results").setAttribute("aria-busy", busy ? "true" : "false");
}

async function run() {
  if (state.busy) return;
  const query = $("query").value.trim();
  if (query.length < 5) {
    showError("Please enter a request of at least 5 characters.");
    $("query").focus();
    return;
  }
  hideError();
  setBusy(true);
  try {
    const result = await api(API.compare, { method: "POST", body: JSON.stringify({ query }) });
    state.lastResult = result;
    const firstRun = $("results").hidden;
    renderAll(result);
    $("empty-state").hidden = true;
    $("results").hidden = false;
    if (firstRun || state.fromCard) $("results").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    showError(err.message);
  } finally {
    setBusy(false);
  }
}

function initForm() {
  $("query-form").addEventListener("submit", (e) => { e.preventDefault(); run(); });
  $("query").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); }
  });
  $("query").addEventListener("input", () => markActiveScenario(null));
  $("clear-btn").addEventListener("click", () => {
    $("query").value = "";
    markActiveScenario(null);
    hideError();
    $("query").focus();
  });
}

// --------------------------------------------------------------------------- render: comparison

const OUTCOME = {
  executed: { label: "Executed", cls: "badge--ok" },
  escalated_to_human: { label: "Escalated to human (HITL)", cls: "badge--warn" },
  rejected: { label: "Rejected", cls: "badge--bad" },
  failed: { label: "Failed", cls: "badge--bad" },
};
const VERDICT = {
  approve_and_execute: "Approve & execute",
  escalate: "Escalate",
  answer_directly: "Answer directly",
};

function fact(label, value, mod = "") {
  return h("div", { class: "fact" },
    h("div", { class: "fact__label" }, label),
    h("div", { class: `fact__value ${mod}` }, value));
}

function chain(steps, failing = new Set()) {
  const out = h("div", { class: "chain" });
  steps.forEach((step, i) => {
    if (i) out.append(h("span", { class: "chain__arrow", "aria-hidden": "true" }, "→"));
    out.append(h("span", { class: "chain__step", style: failing.has(step) ? { borderColor: "var(--rose)" } : null }, step));
  });
  return out;
}

function renderBaseline(result) {
  const b = result.baseline;
  const verdict = $("baseline-verdict");
  verdict.className = `badge ${b.agrees_with_verifier ? "badge--neutral" : "badge--bad"}`;
  verdict.textContent = VERDICT[b.verdict] || b.verdict;

  const substantive = b.failures.filter((f) => f.kind !== "audit" && f.kind !== "grounding");
  const soft = b.failures.filter((f) => f.kind === "audit" || f.kind === "grounding");
  const body = clear($("baseline-body"));
  body.append(
    h("div", { class: "facts-row" },
      fact("Tier", "frontier"),
      fact("LLM cost", usd(b.cost_usd)),
      fact("Verifier check", substantive.length ? `${substantive.length} failure${substantive.length > 1 ? "s" : ""}` : "agrees",
        substantive.length ? "fact__value--bad" : "")),
    h("p", { class: "summary" }, b.decision_summary),
  );
  if (b.plan.length) body.append(chain(b.plan));
  if (substantive.length) {
    body.append(h("ul", { class: "failure-list", "aria-label": "Failures found by the symbolic verifier" },
      substantive.map((f) => h("li", { class: "failure" },
        h("div", { class: "failure__title" }, h("span", { class: "badge badge--bad" }, f.kind), f.title),
        h("div", { class: "failure__detail" }, f.detail)))));
  } else {
    body.append(h("p", { class: "agree-note" },
      "On this case the baseline's verdict matches the symbolic verifier; it still provides no replayable evidence."));
  }
  body.append(h("ul", { class: "failure-list" },
    soft.map((f) => h("li", { class: "failure failure--soft" },
      h("div", { class: "failure__title" }, h("span", { class: "badge badge--neutral" }, f.kind), f.title),
      h("div", { class: "failure__detail" }, f.detail)))));
}

function renderHybrid(result) {
  const a = result.audit;
  const outcome = OUTCOME[a.outcome] || { label: a.outcome, cls: "badge--neutral" };
  const badge = $("hybrid-outcome");
  badge.className = `badge ${outcome.cls}`;
  badge.textContent = outcome.label;

  const saved = result.llm_cost_saved_pct;
  const body = clear($("hybrid-body"));
  body.append(
    h("div", { class: "facts-row" },
      fact("Routed tier", a.routing ? a.routing.tier : "–"),
      fact("LLM cost", a.cost ? usd(a.cost.llm_usd) : "–"),
      fact("Saved vs. frontier", saved === null ? "–" : `${saved.toFixed(1)} %`, saved > 0 ? "fact__value--good" : ""),
      fact("Overhead", ms(result.overhead_ms))),
    h("p", { class: "summary" }, result.orchestrator_summary),
  );
  const checks = [];
  for (const r of a.compliance ? a.compliance.requirements : []) {
    checks.push(h("span", { class: `badge ${r.satisfied ? "badge--ok" : "badge--bad"}` }, `${r.requirement} ${r.satisfied ? "✓" : "✗"}`));
  }
  if (a.extraction && (a.extraction.intervals.length || a.extraction.constraints.length) && a.temporal) {
    checks.push(h("span", { class: `badge ${a.temporal.consistent ? "badge--ok" : "badge--bad"}` }, a.temporal.consistent ? "temporal SLA ✓" : "temporal SLA ✗"));
  }
  if (a.plan) {
    checks.push(h("span", { class: `badge ${a.plan.all_linearizations_valid ? "badge--ok" : "badge--bad"}` }, "plan verified ✓"));
  }
  if (a.extraction && a.extraction.intent === "question") {
    checks.push(h("span", { class: "badge badge--info" }, `grounded in ${a.retrieval.map((r) => r.doc_id).join(", ")}`));
  }
  if (checks.length) body.append(h("div", { class: "check-row", "aria-label": "Symbolic checks" }, checks));
  if (a.plan && a.plan.stages.length) {
    body.append(h("div", { class: "chain" },
      a.plan.stages.map((stage, i) => [
        i ? h("span", { class: "chain__arrow", "aria-hidden": "true" }, "→") : null,
        h("span", { class: "chain__step" }, `Stage ${i}: ${stage.length} tool${stage.length > 1 ? "s" : ""}`),
      ])));
  }
  if (a.cost && a.cost.tools_usd > 0) {
    body.append(h("p", { class: "panel__hint" }, `Simulated tool spend: ${usd(a.cost.tools_usd, 2)} (identical tools are needed by any agent).`));
  }
}

// --------------------------------------------------------------------------- render: KPIs

function kpi(label, value, sub, mod = "") {
  return h("div", { class: `kpi ${mod}` },
    h("div", { class: "kpi__label" }, label),
    h("div", { class: "kpi__value" }, value),
    h("div", { class: "kpi__sub" }, sub));
}

function renderKpis(result) {
  const a = result.audit;
  const isQuestion = a.extraction && a.extraction.intent === "question";
  let guard;
  if (a.outcome === "escalated_to_human") guard = kpi("Outcome & safety guardrail", "HITL triggered", "Blocked before any tool call", "kpi--warn");
  else if (a.outcome === "executed" && isQuestion) guard = kpi("Outcome & safety guardrail", "Policy grounded", `${a.retrieval.length} sources cited`, "kpi--ok");
  else if (a.outcome === "executed") guard = kpi("Outcome & safety guardrail", "Verified", "Goal state proven after execution", "kpi--ok");
  else guard = kpi("Outcome & safety guardrail", OUTCOME[a.outcome]?.label || a.outcome, "See explanation log", "kpi--bad");

  const saved = result.llm_cost_saved_pct;
  const routing = kpi("RL tier routing & spend",
    a.routing ? a.routing.tier : "–",
    `${a.cost ? usd(a.cost.llm_usd) : "–"} · ${saved === null ? "–" : `${saved.toFixed(1)} % saved`} vs. frontier`);

  const reqs = a.compliance ? a.compliance.requirements : [];
  const passed = reqs.filter((r) => r.satisfied).length;
  const hasTemporal = a.extraction && (a.extraction.intervals.length || a.extraction.constraints.length);
  const temporalText = isQuestion ? "policy question: no case to verify" : !hasTemporal ? "no temporal constraints" : a.temporal && a.temporal.consistent ? "temporal: consistent" : "temporal: CONFLICT";
  const symbolicBad = passed < reqs.length || (hasTemporal && a.temporal && !a.temporal.consistent);
  let symbolicValue = "n/a";
  if (reqs.length) symbolicValue = `${passed}/${reqs.length} obligations`;
  else if (hasTemporal) symbolicValue = a.temporal && a.temporal.consistent ? "SLA consistent" : "SLA conflict";
  const symbolic = kpi("Symbolic checks",
    symbolicValue,
    temporalText, symbolicBad ? "kpi--bad" : reqs.length || hasTemporal ? "kpi--ok" : "");

  let effValue = a.outcome === "escalated_to_human" ? "0 tools run" : "–";
  let effSub = `overhead ${ms(result.overhead_ms)}`;
  if (a.plan) {
    if (a.plan.contingency && a.plan.contingency.branch_on) {
      effValue = `${countBranches(a.plan.contingency)} branches`;
      effSub = `contingency plan · ${effSub}`;
    } else {
      effValue = `${a.plan.stages.length} POP stages`;
      effSub = `${a.plan.steps.length} tools · critical path ${a.plan.critical_path_latency_s}s · ${effSub}`;
    }
  }
  const eff = kpi("Execution efficiency", effValue, effSub);
  clear($("kpis")).append(guard, routing, symbolic, eff);
}

function countBranches(node) {
  if (!node || !node.branch_on) return 1;
  return countBranches(node.if_true) + countBranches(node.if_false);
}

// --------------------------------------------------------------------------- tabs

function initTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const activate = (tab, focus = true) => {
    for (const t of tabs) {
      const selected = t === tab;
      t.setAttribute("aria-selected", selected ? "true" : "false");
      t.tabIndex = selected ? 0 : -1;
      $(t.getAttribute("aria-controls")).hidden = !selected;
    }
    if (focus) tab.focus();
  };
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => activate(tab, false));
    tab.addEventListener("keydown", (e) => {
      let j = null;
      if (e.key === "ArrowRight") j = (i + 1) % tabs.length;
      else if (e.key === "ArrowLeft") j = (i - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") j = 0;
      else if (e.key === "End") j = tabs.length - 1;
      if (j !== null) { e.preventDefault(); activate(tabs[j]); }
    });
  });
}

function setCount(name, text) {
  const el = document.querySelector(`[data-count="${name}"]`);
  if (el) el.textContent = text;
}

// --------------------------------------------------------------------------- tab 1: logic

function proofNode(node) {
  const isFact = node.rule === "fact";
  const subs = Object.entries(node.substitution || {});
  const label = h("span", { class: "node" },
    h("span", { class: "node__goal" }, node.goal),
    h("span", { class: `node__rule ${isFact ? "node__rule--fact" : ""}` }, isFact ? "fact" : `rule ${node.rule}`),
    subs.length ? h("span", { class: "node__sub" }, `{ ${subs.map(([k, v]) => `${k} = ${v}`).join(", ")} }`) : null);
  if (!node.children || !node.children.length) return h("li", {}, h("span", { class: "leaf" }), label);
  return h("li", {},
    h("details", { open: true },
      h("summary", {}, label),
      h("ul", {}, node.children.map(proofNode))));
}

function proofTree(root) { return h("ul", { class: "tree" }, proofNode(root)); }

function renderLogic(result) {
  const a = result.audit;
  const panel = clear($("panel-logic"));
  const reqs = a.compliance ? a.compliance.requirements : [];
  setCount("logic", reqs.length ? String(reqs.length) : "");

  panel.append(subhead("Derived obligations (closed-world check)"));
  if (!reqs.length) {
    panel.append(empty(a.extraction && a.extraction.intent === "question"
      ? "Policy question: no case facts to verify, so no obligations are derived."
      : "No obligations were derived for this request."));
  } else {
    panel.append(h("div", { class: "obligations" }, reqs.map((r) =>
      h("div", { class: "obligation" },
        h("span", { class: "obligation__name" }, r.requirement),
        h("span", { class: `badge ${r.satisfied ? "badge--ok" : "badge--bad"}` }, r.satisfied ? "Satisfied" : "Violated")))));

    panel.append(subhead("Visual proof trees (rule → substitution → supporting facts)"));
    for (const r of reqs) {
      const block = h("details", { class: "proof-block", open: !r.satisfied },
        h("summary", {}, `${r.requirement} · `, h("span", { class: `badge ${r.satisfied ? "badge--ok" : "badge--bad"}` }, r.satisfied ? "Satisfied" : "Violated")),
        h("p", { class: "panel__hint", style: { margin: ".5rem 0 .3rem" } }, "Why it is required:"),
        proofTree(r.required_because),
        h("p", { class: "panel__hint", style: { margin: ".6rem 0 .3rem" } }, "Why it is satisfied:"),
        r.satisfied_because ? proofTree(r.satisfied_because) : empty("No proof of satisfying evidence exists in the knowledge base (closed-world assumption)."));
      panel.append(block);
    }
  }

  const facts = a.extraction ? a.extraction.facts : [];
  panel.append(subhead(`Extracted structured facts (${facts.length})`));
  if (!facts.length) panel.append(empty("No ground facts were extracted."));
  else {
    panel.append(h("table", { class: "data" },
      h("thead", {}, h("tr", {}, h("th", {}, "Predicate"), h("th", {}, "Arguments"), h("th", {}, "Clause"))),
      h("tbody", {}, facts.map((f) => h("tr", {},
        h("td", { class: "mono" }, f.predicate),
        h("td", { class: "mono" }, f.args.join(", ")),
        h("td", { class: "mono" }, `${f.predicate}(${f.args.join(", ")})`))))));
  }
}

// --------------------------------------------------------------------------- tab 2: temporal

const ALLEN_LABEL = {
  "<": "before", ">": "after", m: "meets", mi: "met by", o: "overlaps", oi: "overlapped by",
  s: "starts", si: "started by", d: "during", di: "contains", f: "finishes", fi: "finished by", "=": "equals",
};

function fmtHour(hour, multiDay) {
  const day = Math.floor(hour / 24) + 1;
  const hh = Math.floor(hour % 24);
  const mm = Math.round((hour % 1) * 60);
  const t = `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
  return multiDay ? `D${day} ${t}` : t;
}

function timeline(intervals, conflictNames) {
  const lo = Math.floor(Math.min(...intervals.map((i) => i.start)));
  const hi = Math.ceil(Math.max(...intervals.map((i) => i.end)));
  const span = Math.max(1, hi - lo);
  const multiDay = Math.floor(lo / 24) !== Math.floor((hi - 0.001) / 24);
  const labelW = 170;
  const width = 820;
  const laneH = 34;
  const top = 12;
  const plotW = width - labelW - 24;
  const height = top + intervals.length * laneH + 34;
  const x = (v) => labelW + ((v - lo) / span) * plotW;
  const step = span <= 8 ? 1 : span <= 16 ? 2 : span <= 48 ? 4 : 12;

  const svg = s("svg", { class: "timeline", viewBox: `0 0 ${width} ${height}`, role: "img",
    "aria-label": `Timeline of ${intervals.length} extracted intervals` });
  const axisY = top + intervals.length * laneH + 6;
  for (let t = lo; t <= hi; t += step) {
    svg.append(s("line", { class: "grid", x1: x(t), x2: x(t), y1: top - 4, y2: axisY }));
    svg.append(s("text", { class: "tick", x: x(t), y: axisY + 16, "text-anchor": "middle" }, fmtHour(t, multiDay)));
  }
  svg.append(s("line", { class: "axis", x1: labelW, x2: labelW + plotW, y1: axisY, y2: axisY }));
  intervals.forEach((iv, i) => {
    const y = top + i * laneH;
    const conflict = conflictNames.has(iv.name);
    svg.append(s("text", { class: "lane-label", x: labelW - 10, y: y + laneH / 2 + 4, "text-anchor": "end" }, iv.name));
    const bw = Math.max(2, x(iv.end) - x(iv.start));
    svg.append(s("rect", { class: `bar ${conflict ? "bar--conflict" : ""}`, x: x(iv.start), y: y + 6, width: bw, height: laneH - 12, rx: 4 },
      s("title", {}, `${iv.name}: ${fmtHour(iv.start, multiDay)}–${fmtHour(iv.end, multiDay)}`)));
    if (bw > 90) {
      svg.append(s("text", { class: "bar-label", x: x(iv.start) + 8, y: y + laneH / 2 + 4 },
        `${fmtHour(iv.start, false)}–${fmtHour(iv.end, false)}`));
    }
  });
  return h("div", { class: "timeline-wrap" }, svg);
}

function relChips(rels) {
  if (!rels.length) return h("span", { class: "rel-chip rel-chip--empty" }, "∅ (no relation possible)");
  return rels.map((r) => h("span", { class: "rel-chip", title: ALLEN_LABEL[r] || r }, `${r} (${ALLEN_LABEL[r] || r})`));
}

function renderTemporal(result) {
  const a = result.audit;
  const panel = clear($("panel-temporal"));
  const ex = a.extraction;
  const intervals = ex ? ex.intervals : [];
  const constraints = ex ? ex.constraints : [];
  setCount("temporal", intervals.length || constraints.length ? String(intervals.length + constraints.length) : "");

  if (!intervals.length && !constraints.length) {
    panel.append(empty("No temporal intervals or SLA constraints were extracted from this request."));
    return;
  }
  const t = a.temporal;
  const conflictNames = new Set();
  if (t && t.conflict) {
    conflictNames.add(t.conflict.source);
    conflictNames.add(t.conflict.target);
    panel.append(h("div", { class: "conflict", role: "note" },
      h("div", { class: "conflict__title" }, `Temporal contradiction: ${t.conflict.source} ↔ ${t.conflict.target}`),
      h("p", { class: "summary", style: { marginTop: ".3rem" } }, "Allen path-consistency empties this relation, so no schedule can satisfy all SLA clauses."),
      h("ul", {}, t.conflict.contributing_constraints.map((c) => h("li", {}, c)))));
  } else if (t) {
    panel.append(h("div", { class: "ok-callout" }, `Interval network is consistent (${t.propagation_steps} propagation steps).`));
  }

  panel.append(subhead("Timeline of extracted intervals"));
  panel.append(intervals.length ? timeline(intervals, conflictNames) : empty("Only qualitative constraints; no concrete clock times."));

  const grid = h("div", { class: "grid-2" });
  const left = h("div", {}, subhead("SLA constraints (input)"));
  left.append(constraints.length
    ? h("table", { class: "data" },
      h("thead", {}, h("tr", {}, h("th", {}, "Source"), h("th", {}, "Relation"), h("th", {}, "Target"))),
      h("tbody", {}, constraints.map((c) => h("tr", { title: c.label || "" },
        h("td", { class: "mono" }, c.source), h("td", {}, relChips(c.relations)), h("td", { class: "mono" }, c.target)))))
    : empty("No qualitative constraints."));
  const right = h("div", {}, subhead("Propagated network (path-consistency)"));
  const network = t ? Object.entries(t.network) : [];
  right.append(network.length
    ? h("table", { class: "data" },
      h("thead", {}, h("tr", {}, h("th", {}, "Pair"), h("th", {}, "Possible relations"))),
      h("tbody", {}, network.map(([pair, rels]) => h("tr", {}, h("td", { class: "mono" }, pair), h("td", {}, relChips(rels))))))
    : empty("No propagated relations."));
  grid.append(left, right);
  panel.append(grid);
}

// --------------------------------------------------------------------------- tab 3: plan

function contingencyNode(node, label, labelCls) {
  const wrap = h("div", { class: "ctree" });
  if (label) wrap.append(h("div", { class: `ctree__branch-label ${labelCls}` }, label));
  const steps = node.steps || [];
  wrap.append(h("div", { class: `ctree__node ${node.branch_on ? "ctree__sense" : ""}` },
    steps.length ? chain(steps) : h("span", { class: "panel__hint" }, "No further action needed"),
    node.branch_on ? h("div", { class: "panel__hint", style: { marginTop: ".35rem" } }, `Observe ${node.branch_on}, then branch`) : null));
  if (node.branch_on) {
    wrap.append(h("div", { class: "ctree__branches" },
      node.if_true ? contingencyNode(node.if_true, `IF ${node.branch_on} = TRUE`, "ctree__branch-label--true") : null,
      node.if_false ? contingencyNode(node.if_false, `IF ${node.branch_on} = FALSE`, "ctree__branch-label--false") : null));
  }
  return wrap;
}

function renderPlan(result) {
  const a = result.audit;
  const panel = clear($("panel-plan"));
  const plan = a.plan;
  setCount("plan", plan ? `${plan.steps.length} steps` : "");
  if (!plan) {
    panel.append(empty(a.outcome === "escalated_to_human"
      ? "No plan was synthesised: the case was blocked by the symbolic verifier before planning."
      : "No tool calls were requested, so no plan was synthesised."));
    if (result.baseline.plan.length) {
      panel.append(subhead("Tool chain the pure LLM would have executed"), chain(result.baseline.plan));
    }
    return;
  }

  panel.append(h("div", { class: "plan-meta" },
    h("span", { class: "badge badge--info" }, `HTN task ${plan.htn_task || "–"}`),
    h("span", { class: "badge badge--neutral" }, `HTN cost ${plan.htn_cost ?? "–"} → A* optimum ${plan.optimized_cost}`),
    h("span", { class: "badge badge--neutral" }, `tools ${usd(plan.total_cost_usd, 2)}`),
    h("span", { class: "badge badge--neutral" }, `critical path ${plan.critical_path_latency_s}s`),
    h("span", { class: `badge ${plan.all_linearizations_valid ? "badge--ok" : "badge--bad"}` },
      plan.all_linearizations_valid ? "all linearizations valid" : "linearization check failed")));

  if (plan.contingency && plan.contingency.branch_on) {
    panel.append(subhead("Contingency decision tree (AND-OR search over belief states)"));
    panel.append(contingencyNode(plan.contingency, "", ""));
  }

  const byId = new Map(plan.steps.map((st) => [st.step_id, st]));
  panel.append(subhead(plan.contingency && plan.contingency.branch_on
    ? "Pessimistic-world POP schedule (parallel stages)"
    : "Parallel execution board (POP stages)"));
  const board = h("div", { class: "stages", role: "list" });
  plan.stages.forEach((stage, i) => {
    const col = h("div", { class: "stage", role: "listitem" },
      h("div", { class: "stage__head" }, h("span", {}, `Stage ${i}`), h("span", {}, stage.length > 1 ? `${stage.length} in parallel` : "")));
    for (const action of stage) {
      const step = plan.steps.find((st) => st.action === action && st.stage === i);
      const incoming = step ? plan.causal_links.filter((l) => l.consumer === step.step_id) : [];
      col.append(h("div", { class: "tool-card" },
        h("div", { class: "tool-card__name" }, action),
        step ? h("div", { class: "tool-card__meta" }, `${usd(step.cost_usd, 2)} · ${step.latency_s}s`) : null,
        incoming.length ? h("div", { class: "tool-card__meta" }, `needs: ${incoming.map((l) => l.condition).join(", ")}`) : null));
    }
    board.append(col);
  });
  panel.append(board);

  panel.append(subhead(`Causal links (${plan.causal_links.length})`));
  panel.append(plan.causal_links.length
    ? h("div", { class: "links" }, plan.causal_links.map((l) => {
      const p = byId.get(l.producer);
      const c = byId.get(l.consumer);
      return h("span", { class: "link-pill" }, p ? p.action : "START (initial state)", " ──", h("b", {}, l.condition), "──▶ ", c ? c.action : "GOAL");
    }))
    : empty("No causal links (all goals hold initially)."));

  const grid = h("div", { class: "grid-2" });
  grid.append(
    h("div", {}, subhead("Pure LLM tool chain (mention order)"),
      result.baseline.plan.length ? chain(result.baseline.plan) : empty("No tools mentioned.")),
    h("div", {}, subhead("Guarded execution log"),
      a.execution.length
        ? h("ul", { class: "exec-list" }, a.execution.map((e) => h("li", { class: "exec-item" },
          h("span", { class: `badge ${e.status === "ok" ? "badge--ok" : e.status === "recovered" ? "badge--warn" : e.status === "skipped" ? "badge--neutral" : "badge--bad"}` }, e.status),
          h("span", { class: "mono" }, e.action),
          e.detail ? h("span", { class: "panel__hint" }, e.detail) : null)))
        : empty("Nothing executed.")));
  panel.append(grid);
}

// --------------------------------------------------------------------------- tab 4: retrieval

function scoreRow(label, fraction, text, cls = "") {
  return h("div", { class: "scorebar" },
    h("span", {}, label),
    h("div", { class: "scorebar__track" }, h("div", { class: `scorebar__fill ${cls}`, style: { width: `${Math.max(2, fraction * 100)}%` } })),
    h("span", { class: "mono" }, text));
}

function renderRetrieval(result) {
  const a = result.audit;
  const tp = result.tokenization_preview;
  const panel = clear($("panel-retrieval"));
  setCount("retrieval", String(a.retrieval.length));

  const grid = h("div", { class: "grid-2" });
  const left = h("div", {}, subhead(`German compound decompounding (${tp.compounds.length})`));
  left.append(tp.compounds.length
    ? h("div", { class: "compound-list" }, tp.compounds.map((c) => h("div", { class: "compound" },
      h("span", { class: "compound__word" }, c.token), h("span", { class: "compound__plus" }, "→"),
      c.parts.map((p, i) => [i ? h("span", { class: "compound__plus" }, "+") : null, h("span", { class: "compound__part" }, p)]))))
    : empty("No decomposable German compounds in this request."));
  left.append(h("p", { class: "panel__hint", style: { marginTop: ".5rem" } },
    `Compound density ${(tp.compound_density * 100).toFixed(1)} % · ${tp.raw_tokens.length} surface tokens → ${tp.index_terms.length} index terms`));
  left.append(subhead("Index terms (folded, stop-word filtered, stemmed)"));
  left.append(h("div", { class: "terms" }, tp.index_terms.map((t) => h("span", { class: "term" }, t))));

  const right = h("div", {}, subhead("Hybrid retrieval (BM25 + dense, reciprocal-rank fusion)"));
  const maxScore = Math.max(...a.retrieval.map((r) => r.score), 1e-9);
  const maxRank = 24;
  right.append(a.retrieval.length
    ? h("div", {}, a.retrieval.map((hit, i) => h("div", { class: "hit" },
      h("div", { class: "hit__head" }, h("span", { class: "hit__id" }, hit.doc_id), h("span", { class: "hit__title" }, hit.title),
        h("span", { class: "badge badge--neutral" }, `#${i + 1}`)),
      scoreRow("RRF", hit.score / maxScore, hit.score.toFixed(4)),
      scoreRow("sparse", hit.sparse_rank ? 1 - (hit.sparse_rank - 1) / maxRank : 0, hit.sparse_rank ? `rank ${hit.sparse_rank}` : "–", "scorebar__fill--sparse"),
      scoreRow("dense", hit.dense_rank ? 1 - (hit.dense_rank - 1) / maxRank : 0, hit.dense_rank ? `rank ${hit.dense_rank}` : "–", "scorebar__fill--dense"),
      result.retrieval_snippets[hit.doc_id] ? h("p", { class: "hit__snippet" }, result.retrieval_snippets[hit.doc_id]) : null)))
    : empty("No policies retrieved."));
  grid.append(left, right);
  panel.append(grid);

  const cs = result.corpus_summary;
  panel.append(subhead(`Corpus statistics (${cs.documents} bilingual policies)`));
  panel.append(h("div", { class: "stat-grid" },
    fact("Tokens", cs.total_tokens.toLocaleString()),
    fact("Vocabulary", cs.vocabulary_size.toLocaleString()),
    fact("Zipf exponent s", cs.zipf_exponent.toFixed(3)),
    fact("Zipf R²", cs.zipf_r_squared.toFixed(3)),
    fact("Heaps K", cs.heaps_k.toFixed(2)),
    fact("Heaps β", cs.heaps_beta.toFixed(3)),
    fact("Heaps R²", cs.heaps_r_squared.toFixed(3))));

  const termA = h("input", { type: "text", value: "customs", "aria-label": "First term", autocomplete: "off" });
  const termB = h("input", { type: "text", value: "declaration", "aria-label": "Second term", autocomplete: "off" });
  const out = h("div", { class: "cooc-result", "aria-live": "polite" });
  const form = h("form", { class: "cooc-form" }, termA, termB,
    h("button", { class: "btn btn--small", type: "submit" }, "Look up co-occurrence"));
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clear(out).append(h("span", { class: "panel__hint" }, "Computing…"));
    try {
      const res = await api(API.corpusStats, { method: "POST", body: JSON.stringify({ phrase: [termA.value.trim(), termB.value.trim()] }) });
      const c = res.cooccurrence;
      clear(out).append(h("div", { class: "stat-grid" },
        fact(`docs("${c.term_a}")`, c.docs_a), fact(`docs("${c.term_b}")`, c.docs_b),
        fact("observed together", c.observed_ab), fact("independence est.", Number(c.independence_estimate_ab).toFixed(2)),
        fact("lift", Number(c.lift).toFixed(2)), fact("PMI (bits)", c.pmi === null ? "–" : Number(c.pmi).toFixed(2))));
    } catch (err) {
      clear(out).append(h("span", { class: "fact__value--bad" }, err.message));
    }
  });
  panel.append(h("p", { class: "panel__hint", style: { marginTop: ".8rem" } },
    "Live phrase co-occurrence vs. the independence assumption (calls POST /v1/corpus-stats):"), form, out);
}

// --------------------------------------------------------------------------- tab 5: BT trace & JSON

function highlightJson(value) {
  const text = JSON.stringify(value, null, 2);
  const pre = h("pre", { class: "json", tabindex: "0", "aria-label": "Audit trace JSON" });
  const re = /("(?:\\u[\da-fA-F]{4}|\\[^u]|[^\\"])*")(\s*:)?|\b(true|false)\b|\bnull\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g;
  let last = 0;
  for (const m of text.matchAll(re)) {
    if (m.index > last) pre.append(document.createTextNode(text.slice(last, m.index)));
    let cls = "j-num";
    if (m[1]) cls = m[2] ? "j-key" : "j-str";
    else if (m[3]) cls = "j-bool";
    else if (m[0] === "null") cls = "j-null";
    pre.append(h("span", { class: cls }, m[1] && m[2] ? m[1] : m[0]));
    if (m[1] && m[2]) pre.append(document.createTextNode(m[2]));
    last = m.index + m[0].length;
  }
  if (last < text.length) pre.append(document.createTextNode(text.slice(last)));
  return pre;
}

function renderTrace(result) {
  const a = result.audit;
  const panel = clear($("panel-trace"));
  setCount("trace", String(a.behavior_tree.length));

  panel.append(subhead("Behavior tree execution trace (post-order ticks)"));
  const maxMs = Math.max(...a.behavior_tree.map((n) => n.duration_ms), 0.001);
  panel.append(h("ol", { class: "bt-list" }, a.behavior_tree.map((n) => {
    const idx = n.node.indexOf(":");
    const type = idx > 0 ? n.node.slice(0, idx).replace("SequenceNode", "Sequence") : "Node";
    const name = idx > 0 ? n.node.slice(idx + 1) : n.node;
    return h("li", { class: "bt-row" },
      h("span", { class: `status status--${n.status}` }, n.status),
      h("span", { class: "ntype" }, type),
      h("span", { class: "bt-row__name" }, name),
      h("span", { class: "bt-dur" },
        h("span", { class: "bt-dur__track" }, h("span", { class: "bt-dur__fill", style: { width: `${Math.max(1, (n.duration_ms / maxMs) * 100)}%`, display: "block" } })),
        h("span", {}, ms(n.duration_ms))));
  })));

  panel.append(subhead("Explanation log"));
  panel.append(h("ol", { class: "explain" }, a.explanation.map((line) => h("li", {}, line))));

  panel.append(subhead("Audit trace JSON (replayable decision record)"));
  const status = h("span", { class: "copy-status", "aria-live": "polite" });
  const json = JSON.stringify(a, null, 2);
  const copyBtn = h("button", { class: "btn btn--small", type: "button" }, "Copy JSON");
  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(json);
      status.textContent = "Copied.";
    } catch (_) {
      status.textContent = "Clipboard unavailable; use Download.";
    }
    setTimeout(() => { status.textContent = ""; }, 2500);
  });
  const dlBtn = h("button", { class: "btn btn--small", type: "button" }, "Download audit_trace.json");
  dlBtn.addEventListener("click", () => {
    const url = URL.createObjectURL(new Blob([json], { type: "application/json" }));
    const link = h("a", { href: url, download: "audit_trace.json" });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  panel.append(h("div", { class: "json-toolbar" }, copyBtn, dlBtn,
    h("span", { class: "panel__hint" }, `request_id ${a.request_id}`), status));
  panel.append(highlightJson(a));
}

// --------------------------------------------------------------------------- orchestration

function renderAll(result) {
  renderBaseline(result);
  renderHybrid(result);
  renderKpis(result);
  renderLogic(result);
  renderTemporal(result);
  renderPlan(result);
  renderRetrieval(result);
  renderTrace(result);
}

function init() {
  initTheme();
  initTabs();
  initForm();
  loadHealth();
  loadScenarios();
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
else init();
