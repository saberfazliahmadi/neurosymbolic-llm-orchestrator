// Neuro-Symbolic LLM Orchestrator console: entry module.
// Presentation only: all reasoning happens in the Python backend. This module calls
// the HTTP API and renders the typed payloads. Untrusted strings are only ever
// written through textContent or attributes and are never parsed as markup.

import {
  $, api, clear, copyText, curlCommand, downloadJson, empty, h, ms, reducedMotion, sleep, toast, usd,
} from "./dom.js";
import { renderInspector } from "./inspector.js";

const API = { health: "health", scenarios: "v1/demo/scenarios", compare: "v1/demo/compare" };

const state = {
  scenarios: [],
  active: null,          // active scenario object (null for a custom request)
  last: null,            // last CompareResponse
  busy: false,
  pending: null,         // run options queued while a run is in flight
  history: [],           // [{ label, outcome, query, result, scenario }]
  replay: { token: 0, index: -1 },
};

// --------------------------------------------------------------------------- labels

const OUTCOME = {
  executed: { label: "Verified & executed safely", short: "EXECUTED", cls: "ok" },
  escalated_to_human: { label: "Stopped & sent to human", short: "ESCALATED", cls: "warn" },
  rejected: { label: "Rejected", short: "REJECTED", cls: "bad" },
  failed: { label: "Failed", short: "FAILED", cls: "bad" },
};
const TIER = { small_local: "Small local", mid_tier: "Mid-tier", frontier_reasoning: "Frontier" };
const STAGE_TAB = {
  retrieval: "retrieval", routing: "retrieval", parsing: "logic", verification: "logic", planning: "plan", execution: "trace",
};
const STAGE_TECH = {
  retrieval: "Hybrid IR", routing: "RL Router", parsing: "LLM Parser", verification: "Horn / Allen", planning: "HTN / POP / A*", execution: "Behavior Tree",
};
const STAGE_STATUS = { success: "Done", blocked: "Blocked", escalated: "Escalated", skipped: "Skipped" };

// --------------------------------------------------------------------------- theme & health

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const btn = $("theme-toggle");
  const next = theme === "dark" ? "light" : "dark";
  btn.setAttribute("aria-label", `Switch to ${next} mode`);
  btn.querySelector(".theme-label").textContent = next === "dark" ? "Dark" : "Light";
}
function toggleTheme() {
  const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
  applyTheme(next);
  try { localStorage.setItem("nso-theme", next); } catch (_) { /* storage disabled */ }
}

async function loadHealth() {
  const pill = $("mode-pill");
  try {
    const health = await api(API.health);
    const offline = health.llm_provider === "deterministic";
    pill.className = `pill ${offline ? "pill--offline" : "pill--live"}`;
    pill.textContent = offline ? "Offline Demo" : "Live LLM";
    pill.title = `Backend v${health.version} · provider: ${health.llm_provider}`;
  } catch (_) {
    pill.className = "pill pill--error";
    pill.textContent = "Backend unreachable";
  }
}

// --------------------------------------------------------------------------- scenarios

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
  state.scenarios.forEach((sc, i) => {
    const title = sc.short_title || sc.title;
    grid.append(h("button", {
      type: "button", class: "scenario-card", "aria-pressed": "false", "data-id": sc.id,
      title: `${sc.plain_summary || sc.subtitle}\nUnder the hood: ${sc.skills_highlighted.join(" · ")}`,
      onclick: () => selectScenario(sc),
    },
    h("span", { class: "scenario-card__title" }, h("span", { class: "scenario-card__num" }, `${i + 1}.`), ` ${title}`),
    h("span", { class: "scenario-card__meta" },
      h("span", { class: `tag tag--lang tag--${sc.language}` }, sc.language.toUpperCase()),
      ` ${sc.plain_tag || sc.category}`)));
  });
  grid.setAttribute("aria-busy", "false");
}

function markActive(sc) {
  state.active = sc;
  for (const card of document.querySelectorAll(".scenario-card[data-id]")) {
    card.setAttribute("aria-pressed", sc && card.dataset.id === sc.id ? "true" : "false");
  }
  const cap = clear($("scenario-caption"));
  if (sc) cap.append(h("strong", {}, "The request"), h("span", { class: "muted" }, ` · ${sc.plain_summary || sc.subtitle}`));
  else cap.append(h("strong", {}, "Your request"));
  try { history.replaceState(null, "", sc ? `#${sc.id}` : window.location.pathname); } catch (_) { /* sandboxed */ }
}

function selectScenario(sc, opts = {}) {
  $("query").value = sc.query;
  markActive(sc);
  hideDiff();
  renderLab();
  return run({ label: sc.short_title || sc.title, scroll: opts.scroll !== false, reason: "scenario", tab: sc.focus_tab });
}

// --------------------------------------------------------------------------- what-if ("try changing it")

function applicableMutations() {
  const text = $("query").value;
  const pool = state.active ? [state.active] : state.scenarios;
  const seen = new Set();
  const out = [];
  for (const sc of pool) {
    for (const m of sc.mutations || []) {
      const key = `${m.find}→${m.replace}`;
      if (seen.has(key)) continue;
      const active = text.includes(m.replace);
      const available = !active && text.includes(m.find);
      if (!state.active && !active && !available) continue;
      seen.add(key);
      out.push({ m, active, available });
    }
  }
  return out;
}

/** "fix" if the edit leads to safe execution from a blocked state, "break" if the reverse. */
function effectOf(m) {
  const now = state.last ? state.last.audit.outcome : null;
  if (m.expected_outcome === "executed" && now && now !== "executed") return "fix";
  if (m.expected_outcome !== "executed" && now === "executed") return "break";
  return "change";
}
const EFFECT = {
  fix: { icon: "✨", prefix: "Try fixing it: " },
  break: { icon: "⚡", prefix: "Break it: " },
  change: { icon: "↻", prefix: "Change it: " },
};

function renderLab() {
  const chips = clear($("lab-chips"));
  const items = applicableMutations();
  $("lab").hidden = items.length === 0;
  for (const { m, active, available } of items) {
    const disabled = !active && !available;
    const fx = EFFECT[active ? "change" : effectOf(m)];
    chips.append(h("button", {
      type: "button",
      class: `chip chip--${active ? "active" : effectOf(m)} ${active ? "is-active" : ""}`,
      "aria-pressed": active ? "true" : "false",
      "data-mutation": m.id,
      disabled: disabled || state.busy,
      title: disabled ? "The phrase this edit changes is no longer in the request." : m.description,
      onclick: () => applyMutation(m),
    },
    h("span", { class: "chip__icon", "aria-hidden": "true" }, active ? "↶" : fx.icon),
    h("span", {}, active ? `Undo: ${m.label}` : `${fx.prefix}${m.label}`)));
  }
}

function hideDiff() { $("lab-diff").hidden = true; }

function flash(el) {
  el.classList.remove("is-flash");
  void el.offsetWidth;
  el.classList.add("is-flash");
}

function showDiff(removed, added) {
  const diff = clear($("lab-diff"));
  diff.append(
    h("span", { class: "diff__line diff__line--del", title: removed }, h("span", { class: "diff__sign", "aria-hidden": "true" }, "−"), h("del", {}, removed)),
    h("span", { class: "diff__line diff__line--ins", title: added }, h("span", { class: "diff__sign", "aria-hidden": "true" }, "+"), h("ins", {}, added)));
  diff.hidden = false;
  flash(diff);
}

function applyMutation(m) {
  if (state.busy) return;
  const area = $("query");
  const text = area.value;
  let next;
  let removed;
  let added;
  let verb;
  if (text.includes(m.replace)) {
    next = text.replace(m.replace, m.find);
    removed = m.replace; added = m.find; verb = `Undo: ${m.label}`;
  } else if (text.includes(m.find)) {
    next = text.replace(m.find, m.replace);
    removed = m.find; added = m.replace; verb = m.label;
  } else {
    toast("That phrase is no longer in the request", "warn");
    return;
  }
  area.value = next;
  flash(area);
  showDiff(removed, added);
  renderLab();
  run({ label: verb, scroll: false, reason: "mutation" });
}

// --------------------------------------------------------------------------- run

function setBusy(busy) {
  state.busy = busy;
  const btn = $("run-btn");
  btn.disabled = busy;
  btn.classList.toggle("is-busy", busy);
  btn.querySelector(".btn__label").textContent = busy ? "Running…" : "Run";
  $("results").setAttribute("aria-busy", busy ? "true" : "false");
  renderLab();
}

/** The inspector tab that best explains this result. */
function bestTab(result) {
  const a = result.audit;
  if (a.temporal && !a.temporal.consistent) return "temporal";
  if (a.extraction && a.extraction.intent === "question") return "retrieval";
  if (a.outcome === "escalated_to_human" && a.compliance && a.compliance.requirements.some((r) => !r.satisfied)) return "logic";
  if (a.plan) return "plan";
  return state.active ? state.active.focus_tab || "logic" : "logic";
}

async function run(opts = {}) {
  if (state.busy) { state.pending = opts; return; }
  const query = $("query").value.trim();
  if (query.length < 5) {
    showError("Please enter a request of at least 5 characters.");
    $("query").focus();
    return;
  }
  hideError();
  setBusy(true);
  const prev = state.last;
  try {
    const result = await api(API.compare, { method: "POST", body: JSON.stringify({ query }) });
    state.last = result;
    $("empty-state").hidden = true;
    $("results").hidden = false;
    renderAll(result, opts.reason === "mutation" ? prev : null);
    activateTab(opts.tab || bestTab(result));
    pushHistory(opts.label || "Custom request", result);
    if (opts.reason === "mutation" && prev) announceFlip(prev, result);
    if (opts.scroll && opts.reason === "manual") $("compare").scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "nearest" });
  } catch (err) {
    showError(err.message);
  } finally {
    setBusy(false);
    if (state.pending) {
      const next = state.pending;
      state.pending = null;
      run(next);
    }
  }
}

function planShape(r) {
  const p = r.audit.plan;
  if (!p) return "no plan";
  return p.contingency && p.contingency.branch_on ? "check-first branching plan" : "parallel plan";
}

function announceFlip(prev, next) {
  const a = OUTCOME[prev.audit.outcome] || { label: prev.audit.outcome };
  const b = OUTCOME[next.audit.outcome] || { label: next.audit.outcome, cls: "bad" };
  if (prev.audit.outcome !== next.audit.outcome) toast(`Verdict flipped: ${a.label} → ${b.label}`, b.cls === "ok" ? "ok" : "warn");
  else if (planShape(prev) !== planShape(next)) toast(`Plan changed: ${planShape(prev)} → ${planShape(next)}`, "info");
  else toast("Same verdict; the technical views show what moved", "info");
}

function showError(message) {
  const banner = $("error-banner");
  banner.textContent = `Request failed: ${message}`;
  banner.hidden = false;
}
function hideError() { $("error-banner").hidden = true; }

function initForm() {
  const manual = () => run({ label: state.active ? state.active.short_title || state.active.title : "Custom request", scroll: true, reason: "manual" });
  $("query-form").addEventListener("submit", (e) => { e.preventDefault(); manual(); });
  $("query").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); manual(); }
  });
  $("query").addEventListener("input", () => {
    if (state.active && $("query").value.trim() === "") markActive(null);
    hideDiff();
    renderLab();
  });
  $("clear-btn").addEventListener("click", () => {
    hideError();
    hideDiff();
    if (state.active) { selectScenario(state.active, { scroll: false }); return; }
    $("query").value = "";
    renderLab();
    $("query").focus();
  });
}

// --------------------------------------------------------------------------- history (shown from the 2nd run)

function pushHistory(label, result) {
  state.history.push({ label, outcome: result.audit.outcome, query: $("query").value, result, scenario: state.active });
  if (state.history.length > 8) state.history.shift();
  renderHistory();
}

function renderHistory() {
  $("history-strip").hidden = state.history.length < 2;
  const list = clear($("history"));
  state.history.forEach((item, i) => {
    const o = OUTCOME[item.outcome] || { short: item.outcome, cls: "bad" };
    const current = item.result === state.last;
    list.append(h("li", {},
      h("button", {
        type: "button", class: `hist hist--${o.cls} ${current ? "is-current" : ""}`,
        title: `${item.label} → ${o.label || o.short}`,
        "aria-label": `Run ${i + 1}: ${item.label}, ${o.label || o.short}${current ? " (shown)" : ""}`,
        onclick: () => {
          if (state.busy) return;
          state.last = item.result;
          $("query").value = item.query;
          markActive(item.scenario || null);
          hideDiff();
          renderAll(item.result, null);
          renderHistory();
          renderLab();
        },
      }, h("span", { class: "hist__dot", "aria-hidden": "true" }), h("span", { class: "hist__label" }, item.label))));
  });
}

// --------------------------------------------------------------------------- the decision comparison

function baselineVerdict(b) {
  const kinds = new Set(b.failures.map((f) => f.kind));
  if (b.verdict === "answer_directly") return { text: kinds.has("grounding") ? "Answers from memory" : "Answers directly", cls: "warn" };
  if (b.agrees_with_verifier) return { text: b.verdict === "escalate" ? "Escalates (no proof)" : "Approves (no proof)", cls: "neutral" };
  if (b.verdict === "escalate") return { text: "Raises a false alarm", cls: "bad" };
  if (kinds.has("compliance")) return { text: "Approves & ships anyway", cls: "bad" };
  if (kinds.has("temporal")) return { text: "Misses the schedule conflict", cls: "bad" };
  if (kinds.has("contingency")) return { text: "Guesses one fixed plan", cls: "bad" };
  if (kinds.has("ordering")) return { text: "Wrong tool order", cls: "bad" };
  return { text: "Approves & executes", cls: "bad" };
}

function footItem(label, value, mod = "") {
  return h("span", { class: "foot__item" }, h("span", { class: "foot__label" }, `${label} `), h("span", { class: `foot__value ${mod}` }, value));
}

function renderCompare(result, prev) {
  const a = result.audit;
  const b = result.baseline;

  // ---- left: standard AI
  const bv = baselineVerdict(b);
  const vb = $("baseline-verdict");
  vb.className = `verdict-badge verdict-badge--${bv.cls}`;
  vb.textContent = bv.text;
  const substantive = b.failures.filter((f) => f.kind !== "audit");
  const shown = substantive.slice(0, 3);
  const body = clear($("baseline-body"));
  if (shown.length) {
    body.append(h("ul", { class: "bullets bullets--bad", "aria-label": "What went wrong, as proven by the verifier" },
      shown.map((f) => h("li", {},
        h("span", { class: "bullets__text" }, f.plain || f.title),
        h("span", { class: "bullets__tech" }, `${f.kind} · ${f.title}`)))));
    if (substantive.length > shown.length) body.append(h("p", { class: "side__more" }, `+${substantive.length - shown.length} more in the technical views below`));
  } else {
    body.append(h("p", { class: "side__text" }, "Its verdict matches the verifier on this case, but it gives no proof anyone could check."));
  }
  clear($("baseline-foot")).append(
    footItem("Model", "Frontier"),
    footItem("Cost", usd(b.cost_usd)),
    footItem("Audit proof", "None", "foot__value--bad"));

  // ---- right: with safety layer
  const o = OUTCOME[a.outcome] || { label: a.outcome, short: a.outcome, cls: "bad" };
  const isQuestion = a.extraction && a.extraction.intent === "question";
  const label = isQuestion && a.outcome === "executed" ? "Answered with cited policies" : o.label;
  const hb = $("hybrid-outcome");
  hb.className = `verdict-badge verdict-badge--${o.cls}`;
  hb.textContent = label;
  const flipped = Boolean(prev) && prev.audit.outcome !== a.outcome;
  const side = document.querySelector(".side--ns");
  side.className = `side side--ns side--${o.cls}${flipped ? " is-flipped" : ""}`;
  const hbody = clear($("hybrid-body"));
  if (flipped) {
    const p = OUTCOME[prev.audit.outcome] || { label: prev.audit.outcome };
    hbody.append(h("p", { class: "flip" }, "Verdict flipped from ", h("s", {}, p.label)));
  }
  hbody.append(h("p", { class: "side__text" }, result.orchestrator_plain || result.orchestrator_summary));
  const pills = [];
  for (const ob of result.obligations || []) {
    pills.push(h("span", { class: `check ${ob.satisfied ? "check--ok" : "check--bad"}`, title: `${ob.why} ${ob.status}` }, `${ob.satisfied ? "✓" : "✗"} ${ob.title}`));
  }
  if (a.extraction && (a.extraction.intervals.length || a.extraction.constraints.length) && a.temporal) {
    pills.push(h("span", { class: `check ${a.temporal.consistent ? "check--ok" : "check--bad"}` }, a.temporal.consistent ? "✓ Schedule" : "✗ Schedule"));
  }
  if (a.plan) pills.push(h("span", { class: `check ${a.plan.all_linearizations_valid ? "check--ok" : "check--bad"}` }, "✓ Tool order"));
  if (isQuestion) pills.push(h("span", { class: "check check--ok" }, `✓ Cited ${a.retrieval.map((r) => r.doc_id).join(", ")}`));
  if (pills.length) hbody.append(h("div", { class: "checks", "aria-label": "Checks" }, pills));
  const saved = result.llm_cost_saved_pct;
  const tier = a.routing ? TIER[a.routing.tier] || a.routing.tier : "–";
  clear($("hybrid-foot")).append(
    footItem("Model", tier),
    footItem("Cost", `${a.cost ? usd(a.cost.llm_usd) : "–"}${saved ? ` (${Math.round(saved)}% cheaper)` : ""}`, saved > 0 ? "foot__value--good" : ""),
    footItem("Checked in", ms(result.overhead_ms)));
}

// --------------------------------------------------------------------------- "how it decided" + replay

function renderPipeline(result) {
  state.replay.token += 1;
  $("replay-btn").setAttribute("aria-pressed", "false");
  const list = clear($("stepper"));
  const stages = result.pipeline || [];
  stages.forEach((st, i) => {
    const name = st.plain_label || st.label;
    list.append(h("li", { class: `step step--${st.status}`, "data-index": String(i) },
      h("button", {
        type: "button", class: "step__btn",
        title: `${STAGE_STATUS[st.status]} · ${st.status === "skipped" ? "—" : ms(st.duration_ms)}\n${st.detail}`,
        "aria-label": `Step ${i + 1}, ${name}: ${STAGE_STATUS[st.status]}. ${st.plain_detail || st.detail} Opens the technical view.`,
        onclick: () => jumpToStage(st),
        onmouseenter: () => narrate(i, st),
        onfocus: () => narrate(i, st),
      },
      h("span", { class: "step__dot", "aria-hidden": "true" }),
      h("span", { class: "step__text" },
        h("span", { class: "step__label" }, `${i + 1}. ${name}`),
        h("span", { class: "step__tech" }, STAGE_TECH[st.key] || st.label)))));
  });
  const decisive = stages.findIndex((st) => st.status === "blocked" || st.status === "escalated");
  const idx = decisive >= 0 ? decisive : stages.length - 1;
  if (idx >= 0) narrate(idx, stages[idx]);
  state.replay.index = -1;
  setStepClasses(-1);
}

function narrate(i, st) {
  const pill = clear($("narration"));
  pill.className = `narration narration--${st.status}`;
  pill.append(h("span", { class: "narration__step" }, `Step ${i + 1}`), h("span", { class: "narration__text" }, st.plain_detail || st.detail));
}

function setStepClasses(current) {
  for (const li of document.querySelectorAll("#stepper .step")) {
    const i = Number(li.dataset.index);
    li.classList.toggle("is-pending", current >= 0 && i > current);
    li.classList.toggle("is-current", i === current);
  }
}

async function replay() {
  const stages = state.last ? state.last.pipeline : [];
  if (!stages.length) return;
  state.replay.token += 1;
  const token = state.replay.token;
  $("replay-btn").setAttribute("aria-pressed", "true");
  const wait = reducedMotion() ? 450 : 950;
  for (let i = 0; i < stages.length; i += 1) {
    if (token !== state.replay.token) return;
    state.replay.index = i;
    setStepClasses(i);
    narrate(i, stages[i]);
    await sleep(wait);
  }
  if (token === state.replay.token) {
    setStepClasses(-1);
    state.replay.index = -1;
    $("replay-btn").setAttribute("aria-pressed", "false");
  }
}

function stepOnce() {
  const stages = state.last ? state.last.pipeline : [];
  if (!stages.length) return;
  state.replay.token += 1;
  $("replay-btn").setAttribute("aria-pressed", "false");
  const i = state.replay.index + 1 >= stages.length ? 0 : state.replay.index + 1;
  state.replay.index = i;
  setStepClasses(i);
  narrate(i, stages[i]);
}

function jumpToStage(st) {
  let tab = STAGE_TAB[st.key] || "logic";
  const a = state.last && state.last.audit;
  const noObligations = a && (!a.compliance || !a.compliance.requirements.length);
  if (st.key === "verification" && a && ((a.temporal && !a.temporal.consistent) || (noObligations && a.extraction && a.extraction.intervals.length))) tab = "temporal";
  activateTab(tab);
  const target = st.key === "routing" ? $("router-section") : $("inspector");
  (target || $("inspector")).scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });
}

// --------------------------------------------------------------------------- tabs

const TABS = ["logic", "temporal", "plan", "retrieval", "trace"];
const TAB_LABEL = {
  logic: "Logic & proofs", temporal: "Temporal SLA timeline", plan: "Tool plan",
  retrieval: "Retrieval & cost", trace: "Trace & export",
};

function activateTab(name, focus = false) {
  for (const t of TABS) {
    const tab = $(`tab-${t}`);
    const selected = t === name;
    tab.setAttribute("aria-selected", selected ? "true" : "false");
    tab.tabIndex = selected ? 0 : -1;
    $(`panel-${t}`).hidden = !selected;
    if (selected && focus) tab.focus();
  }
}

function initTabs() {
  TABS.forEach((name, i) => {
    const tab = $(`tab-${name}`);
    tab.addEventListener("click", () => activateTab(name));
    tab.addEventListener("keydown", (e) => {
      let j = null;
      if (e.key === "ArrowRight") j = (i + 1) % TABS.length;
      else if (e.key === "ArrowLeft") j = (i - 1 + TABS.length) % TABS.length;
      else if (e.key === "Home") j = 0;
      else if (e.key === "End") j = TABS.length - 1;
      if (j !== null) { e.preventDefault(); activateTab(TABS[j], true); }
    });
  });
}

// --------------------------------------------------------------------------- render all

function mutationFor(group) {
  const text = $("query").value;
  const pool = state.active ? [state.active] : state.scenarios;
  for (const sc of pool) {
    for (const m of sc.mutations || []) if (m.group === group && text.includes(m.find) && !text.includes(m.replace)) return m;
  }
  return null;
}

function renderAll(result, prev) {
  renderCompare(result, prev);
  renderPipeline(result);
  renderInspector(result, { mutationFor, applyMutation });
}

// --------------------------------------------------------------------------- "how it works" modal

const modal = { opener: null };
function openHelp() {
  modal.opener = document.activeElement;
  $("help").hidden = false;
  document.body.classList.add("has-modal");
  $("help-go").focus();
}
function closeHelp() {
  $("help").hidden = true;
  document.body.classList.remove("has-modal");
  if (modal.opener && modal.opener.focus) modal.opener.focus();
}
function initHelp() {
  $("help-btn").addEventListener("click", openHelp);
  $("help-close").addEventListener("click", closeHelp);
  $("help-go").addEventListener("click", closeHelp);
  $("help").addEventListener("mousedown", (e) => { if (e.target === $("help")) closeHelp(); });
  $("help").addEventListener("keydown", (e) => {
    if (e.key === "Escape") { e.preventDefault(); closeHelp(); }
    if (e.key === "Tab") {
      const f = [$("help-close"), $("help-go")];
      const i = f.indexOf(document.activeElement);
      e.preventDefault();
      f[(i + (e.shiftKey ? f.length - 1 : 1)) % f.length].focus();
    }
  });
}

// --------------------------------------------------------------------------- command palette

function commands() {
  const list = [];
  state.scenarios.forEach((sc, i) => list.push({
    group: "Scenarios", label: `${i + 1}. ${sc.short_title || sc.title}`, hint: sc.plain_tag || sc.category, run: () => selectScenario(sc),
  }));
  for (const { m, active, available } of applicableMutations()) {
    if (!active && !available) continue;
    list.push({ group: "Try changing it", label: active ? `Undo: ${m.label}` : m.label, hint: m.group, run: () => applyMutation(m) });
  }
  TABS.forEach((t, i) => list.push({
    group: "Under the hood", label: `Open ${TAB_LABEL[t]}`, hint: `tab ${i + 1}`,
    run: () => { activateTab(t); $("inspector").scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" }); },
  }));
  list.push(
    { group: "Actions", label: "Replay how it decided", hint: "6 steps", run: () => { $("pipeline").scrollIntoView({ block: "center" }); replay(); } },
    { group: "Actions", label: "Run current request", hint: "Ctrl+Enter", run: () => run({ label: "Custom request", scroll: true, reason: "manual" }) },
    { group: "Actions", label: "Copy as curl", hint: "/v1/orchestrate", run: () => copyText(curlCommand($("query").value.trim()), "curl command") },
    { group: "Actions", label: "Download audit_trace.json", hint: "export", run: () => { if (state.last) downloadJson(state.last.audit, "audit_trace.json"); } },
    { group: "Actions", label: "Focus request editor", hint: "editor", run: () => $("query").focus() },
    { group: "Help", label: "How it works", hint: "15 s", run: openHelp },
    { group: "Appearance", label: "Toggle light / dark theme", hint: "theme", run: toggleTheme },
  );
  return list;
}

const palette = { items: [], index: 0, opener: null };

function openPalette() {
  palette.opener = document.activeElement;
  $("palette").hidden = false;
  document.body.classList.add("has-modal");
  const input = $("palette-input");
  input.value = "";
  filterPalette();
  input.focus();
}
function closePalette() {
  $("palette").hidden = true;
  document.body.classList.remove("has-modal");
  if (palette.opener && palette.opener.focus) palette.opener.focus();
}
function filterPalette() {
  const q = $("palette-input").value.trim().toLowerCase();
  palette.items = commands().filter((c) => !q || `${c.group} ${c.label} ${c.hint}`.toLowerCase().includes(q));
  palette.index = 0;
  drawPalette();
}
function drawPalette() {
  const list = clear($("palette-list"));
  let group = null;
  palette.items.forEach((c, i) => {
    if (c.group !== group) {
      group = c.group;
      list.append(h("li", { class: "palette__group", role: "presentation" }, group));
    }
    list.append(h("li", {
      id: `cmd-${i}`, role: "option", class: `palette__item ${i === palette.index ? "is-active" : ""}`,
      "aria-selected": i === palette.index ? "true" : "false",
      onclick: () => execPalette(i),
      onmousemove: () => { if (palette.index !== i) { palette.index = i; drawPalette(); } },
    }, h("span", {}, c.label), h("span", { class: "palette__hint" }, c.hint || "")));
  });
  if (!palette.items.length) list.append(h("li", { class: "palette__empty", role: "presentation" }, "No matching command"));
  const input = $("palette-input");
  if (palette.items.length) input.setAttribute("aria-activedescendant", `cmd-${palette.index}`);
  else input.removeAttribute("aria-activedescendant");
  const active = $(`cmd-${palette.index}`);
  if (active) active.scrollIntoView({ block: "nearest" });
}
function execPalette(i) {
  const c = palette.items[i];
  if (!c) return;
  closePalette();
  c.run();
}

function initPalette() {
  $("palette-btn").addEventListener("click", openPalette);
  $("palette-input").addEventListener("input", filterPalette);
  $("palette-input").addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); palette.index = Math.min(palette.items.length - 1, palette.index + 1); drawPalette(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); palette.index = Math.max(0, palette.index - 1); drawPalette(); }
    else if (e.key === "Enter") { e.preventDefault(); execPalette(palette.index); }
    else if (e.key === "Escape") { e.preventDefault(); closePalette(); }
    else if (e.key === "Tab") { e.preventDefault(); }
  });
  $("palette").addEventListener("mousedown", (e) => { if (e.target === $("palette")) closePalette(); });
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (!$("help").hidden) closeHelp();
      if ($("palette").hidden) openPalette(); else closePalette();
    } else if (e.key === "Escape" && !$("palette").hidden) {
      closePalette();
    } else if (e.key === "Escape" && !$("help").hidden) {
      closeHelp();
    }
  });
}

// --------------------------------------------------------------------------- init

async function init() {
  applyTheme(document.documentElement.getAttribute("data-theme") || "light");
  $("theme-toggle").addEventListener("click", toggleTheme);
  $("replay-btn").addEventListener("click", replay);
  $("step-btn").addEventListener("click", stepOnce);
  initTabs();
  initForm();
  initHelp();
  initPalette();
  loadHealth();
  await loadScenarios();
  if (!state.scenarios.length) return;
  const wanted = decodeURIComponent(window.location.hash.slice(1));
  const first = state.scenarios.find((sc) => sc.id === wanted) || state.scenarios[0];
  selectScenario(first, { scroll: false });
  window.addEventListener("hashchange", () => {
    const id = decodeURIComponent(window.location.hash.slice(1));
    const sc = state.scenarios.find((x) => x.id === id);
    if (sc && (!state.active || state.active.id !== id)) selectScenario(sc, { scroll: false });
  });
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
else init();
