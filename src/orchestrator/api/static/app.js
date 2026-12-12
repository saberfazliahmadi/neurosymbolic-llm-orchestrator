// Neuro-Symbolic LLM Orchestrator console: entry module.
// Presentation only: all reasoning happens in the Python backend. This module calls
// the HTTP API and renders the typed payloads. Untrusted strings are only ever
// written through textContent or attributes and are never parsed as markup.

import {
  $, api, clear, copyText, curlCommand, downloadJson, empty, h, ms, reducedMotion, sleep, toast, usd,
} from "./dom.js";
import { renderFlow } from "./flow.js";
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
  editorOpen: false,     // "Edit raw prompt" expanded in Simple View
  nudge: true,           // first-visit "Try flipping!" hint, dismissed on the first click
};
try { state.nudge = sessionStorage.getItem("nso-nudged") !== "1"; } catch (_) { /* storage disabled */ }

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
      "aria-label": `Scenario ${i + 1}: ${title} (${sc.language.toUpperCase()})`,
      title: `${sc.plain_summary || sc.subtitle}\n${sc.language.toUpperCase()} · ${sc.plain_tag || sc.category}`,
      onclick: () => selectScenario(sc),
    },
    h("span", { class: "scenario-card__icon", "aria-hidden": "true" }, sc.icon || "•"),
    h("span", { class: "scenario-card__title" }, title)));
  });
  grid.setAttribute("aria-busy", "false");
}

function markActive(sc) {
  state.active = sc;
  for (const card of document.querySelectorAll(".scenario-card[data-id]")) {
    card.setAttribute("aria-pressed", sc && card.dataset.id === sc.id ? "true" : "false");
  }
  $("case-summary").textContent = sc ? sc.plain_summary || sc.subtitle : "Your own request, read by the LLM parser.";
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

/** A switch is ON when the scenario's default state holds; applying the mutation flips it. */
function switchOn(m, active) { return m.default_on ? !active : active; }

function renderLab() {
  const box = clear($("lab-chips"));
  const items = applicableMutations();
  $("lab").hidden = items.length === 0;
  const flipped = items.filter((x) => x.active);
  const summary = $("case-summary");
  if (state.active && flipped.length) {
    summary.textContent = `You changed this case: ${flipped.map(({ m, active }) => `${m.switch_label || m.label} ${switchOn(m, active) ? "ON" : "OFF"}`).join(", ")}.`;
    summary.title = `Original: ${state.active.plain_summary || state.active.subtitle}`;
  } else if (state.active) {
    summary.textContent = state.active.plain_summary || state.active.subtitle;
    summary.title = "";
  }
  const nudgeFor = nudgeTarget(items);
  for (const { m, active, available } of items) {
    const disabled = !active && !available;
    const on = switchOn(m, active);
    const label = m.switch_label || m.label;
    const nudge = nudgeFor === m ? h("span", { class: "nudge", "aria-hidden": "true" }, "Try flipping! →") : null;
    box.append(h("button", {
      type: "button", role: "switch", class: `switch ${on ? "is-on" : ""}`,
      "aria-checked": on ? "true" : "false",
      "data-mutation": m.id,
      disabled: disabled || state.busy,
      title: disabled ? "The phrase this switch edits is no longer in the request." : `${m.label}: ${m.description}`,
      onclick: () => applyMutation(m),
    },
    h("span", { class: "switch__label" }, label),
    nudge,
    h("span", { class: "switch__track", "aria-hidden": "true" }, h("span", { class: "switch__thumb" })),
    h("span", { class: "switch__state", "aria-hidden": "true" }, on ? "ON" : "OFF")));
  }
}

/** The first OFF switch of scenario 1, while the first-visit hint is still due. */
function nudgeTarget(items) {
  if (!state.nudge || currentMode() !== "simple" || !state.active || state.active !== state.scenarios[0]) return null;
  const hit = items.find(({ m, active, available }) => available && !switchOn(m, active));
  return hit ? hit.m : null;
}

function dismissNudge() {
  if (!state.nudge) return;
  state.nudge = false;
  try { sessionStorage.setItem("nso-nudged", "1"); } catch (_) { /* storage disabled */ }
  for (const el of document.querySelectorAll("#lab-chips .nudge")) el.remove();
}

/** History chip for a switch flip: "Customs form: ON". */
function switchRunLabel(m, nowActive) {
  return `${m.switch_short || m.switch_label || m.label}: ${switchOn(m, nowActive) ? "ON" : "OFF"}`;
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
    removed = m.replace; added = m.find; verb = switchRunLabel(m, false);
  } else if (text.includes(m.find)) {
    next = text.replace(m.find, m.replace);
    removed = m.find; added = m.replace; verb = switchRunLabel(m, true);
  } else {
    toast("That phrase is no longer in the request", "warn");
    return;
  }
  area.value = next;
  flash(area);
  showDiff(removed, added);
  renderLab();
  return run({ label: verb, scroll: false, reason: "mutation" });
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
    if (opts.reason === "mutation" && prev && !demo.running) announceFlip(prev, result);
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
  const manual = () => run({ label: state.active && $("query").value === state.active.query ? state.active.short_title || state.active.title : "Edited request", scroll: true, reason: "manual" });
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
  return h("span", { class: "foot__item" }, label ? h("span", { class: "foot__label" }, `${label} `) : null, h("span", { class: `foot__value ${mod}` }, value));
}

const CHIP_ICON = { route: "📍", goods: "📦", carrier: "🚚", doc: "📄", status: "", time: "🕘", data: "🗄️", question: "💬" };

function renderCase(result) {
  const list = clear($("case-chips"));
  for (const c of result.case_highlights || []) {
    const mood = c.ok === true ? "ok" : c.ok === false ? "bad" : "neutral";
    const icon = c.kind === "status" ? (c.ok === true ? "✓" : c.ok === false ? "✗" : "?") : CHIP_ICON[c.kind] || "•";
    list.append(h("li", { class: `fact-chip fact-chip--${c.kind} fact-chip--${mood}`, title: c.technical ? `Read from the request as: ${c.technical}` : null },
      h("span", { class: "fact-chip__icon", "aria-hidden": "true" }, icon), h("span", {}, c.text)));
  }
  if (!list.childElementCount) list.append(h("li", { class: "fact-chip fact-chip--neutral" }, "No structured facts extracted"));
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
    footItem("", "Frontier model"),
    footItem("", usd(b.cost_usd)),
    footItem("", "No audit proof", "foot__value--bad"));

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
  $("hybrid-icon").textContent = o.cls === "ok" ? "✓" : o.cls === "warn" ? "🛡️" : "✕";
  const badge = $("flip-badge");
  badge.hidden = !flipped;
  if (flipped) flash(badge);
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
    footItem("", `${tier} model`),
    footItem("", `${a.cost ? usd(a.cost.llm_usd) : "–"}${saved ? ` (${Math.round(saved)}% cheaper)` : ""}`, saved > 0 ? "foot__value--good" : ""),
    footItem("", `checked in ${ms(result.overhead_ms)}`));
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
  renderCase(result);
  renderFlow($("flow-visual"), result);
  renderCompare(result, prev);
  renderPipeline(result);
  renderInspector(result, { mutationFor, applyMutation });
}

// --------------------------------------------------------------------------- view modes & raw-prompt editor

function currentMode() { return document.documentElement.getAttribute("data-mode") === "engineer" ? "engineer" : "simple"; }

function syncEditor() {
  const open = currentMode() === "engineer" || state.editorOpen;
  $("editor").hidden = !open;
  const btn = $("edit-toggle");
  btn.setAttribute("aria-expanded", open ? "true" : "false");
  btn.hidden = currentMode() === "engineer";
}

function setMode(mode, opts = {}) {
  document.documentElement.setAttribute("data-mode", mode);
  for (const b of document.querySelectorAll("#mode-switch .segmented__btn")) b.setAttribute("aria-pressed", b.dataset.mode === mode ? "true" : "false");
  try { localStorage.setItem("nso-mode", mode); } catch (_) { /* storage disabled */ }
  syncEditor();
  if (mode === "engineer" && opts.scroll) {
    if (state.last) activateTab(opts.tab || bestTab(state.last));
    $(opts.target || "pipeline").scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });
  }
}

/** Run something that lives in Engineer View: switch first, then act. */
function inEngineer(fn) {
  if (currentMode() !== "engineer") setMode("engineer");
  fn();
}

function initModes() {
  for (const b of document.querySelectorAll("#mode-switch .segmented__btn")) b.addEventListener("click", () => setMode(b.dataset.mode));
  $("bridge-btn").addEventListener("click", () => setMode("engineer", { scroll: true }));
  $("edit-toggle").addEventListener("click", () => {
    state.editorOpen = !state.editorOpen;
    syncEditor();
    if (state.editorOpen) $("query").focus();
  });
  setMode(currentMode());
}

// --------------------------------------------------------------------------- quick tour (3-step spotlight)

const TOUR = [
  { target: "scenario-grid", text: "1. Pick any real-world shipping scenario — German or English." },
  { target: "lab", text: "2. Flip a switch to fix or break the request, and watch the AI safety verdict flip live." },
  { target: "mode-switch", text: "3. Switch to Engineer View anytime to inspect the math: Horn proofs, Allen timelines, parallel tool graphs & audit JSON." },
];
const tour = { step: -1, opener: null };

function placeTour() {
  const s = TOUR[tour.step];
  if (!s) return;
  const el = $(s.target);
  const r = el.getBoundingClientRect();
  const pad = 6;
  const spot = $("tour-spot");
  Object.assign(spot.style, { top: `${r.top - pad}px`, left: `${r.left - pad}px`, width: `${r.width + pad * 2}px`, height: `${r.height + pad * 2}px` });
  const card = $("tour-card");
  const cw = Math.min(340, window.innerWidth - 24);
  card.style.width = `${cw}px`;
  const below = r.bottom + 14;
  const ch = card.offsetHeight || 140;
  const top = below + ch < window.innerHeight ? below : Math.max(12, r.top - ch - 14);
  const left = Math.min(Math.max(12, r.left + r.width / 2 - cw / 2), window.innerWidth - cw - 12);
  Object.assign(card.style, { top: `${top}px`, left: `${left}px` });
}

function showTourStep(i) {
  tour.step = i;
  const s = TOUR[i];
  const el = $(s.target);
  if (el.hidden) el.hidden = false;
  el.scrollIntoView({ block: "center", behavior: "auto" });
  $("tour-count").textContent = `Step ${i + 1} of ${TOUR.length}`;
  $("tour-text").textContent = s.text;
  $("tour-next").textContent = i === TOUR.length - 1 ? "Done" : "Next →";
  placeTour();
  $("tour-next").focus();
}

function startTour() {
  if (!$("palette").hidden) closePalette();
  stopDemo();
  if (currentMode() !== "simple") setMode("simple");
  window.scrollTo({ top: 0, behavior: "auto" });
  tour.opener = document.activeElement;
  $("tour").hidden = false;
  document.body.classList.add("has-tour");
  showTourStep(0);
}

function endTour() {
  if ($("tour").hidden) return;
  $("tour").hidden = true;
  document.body.classList.remove("has-tour");
  tour.step = -1;
  try { localStorage.setItem("nso-toured", "1"); } catch (_) { /* storage disabled */ }
  if (tour.opener && tour.opener.focus) tour.opener.focus();
}

function initTour() {
  $("tour-btn").addEventListener("click", startTour);
  $("tour-skip").addEventListener("click", endTour);
  $("tour-next").addEventListener("click", () => (tour.step >= TOUR.length - 1 ? endTour() : showTourStep(tour.step + 1)));
  $("tour").addEventListener("mousedown", (e) => { if (!$("tour-card").contains(e.target)) endTour(); });
  $("tour").addEventListener("keydown", (e) => {
    if (e.key === "Tab") {
      const f = [$("tour-skip"), $("tour-next")];
      const i = f.indexOf(document.activeElement);
      e.preventDefault();
      f[(i + (e.shiftKey ? f.length - 1 : 1)) % f.length].focus();
    }
  });
  window.addEventListener("resize", placeTour);
  window.addEventListener("scroll", placeTour, { passive: true });
}

// --------------------------------------------------------------------------- "Watch 10s demo" (real backend calls)

const demo = { token: 0, running: false, captionTimer: 0 };

function demoCaption(text, hold = 0) {
  const el = $("demo-caption");
  clearTimeout(demo.captionTimer);
  el.textContent = text;
  el.hidden = !text;
  if (hold) demo.captionTimer = setTimeout(() => { el.hidden = true; }, hold);
}

function demoFocus(el) {
  for (const x of document.querySelectorAll(".is-demo-focus")) x.classList.remove("is-demo-focus");
  if (el) el.classList.add("is-demo-focus");
}

function setDemoUI(running) {
  const btn = $("demo-btn");
  btn.setAttribute("aria-pressed", running ? "true" : "false");
  btn.classList.toggle("is-running", running);
  btn.querySelector(".demo-btn__icon").textContent = running ? "■" : "▶";
  btn.querySelector(".demo-btn__label").textContent = running ? "Stop demo" : "Watch 10s Demo";
}

async function demoPause(t, token) {
  const end = Date.now() + t;
  while (Date.now() < end) {
    if (token !== demo.token) return false;
    await sleep(80);
  }
  return token === demo.token;
}

async function demoIdle(token) {
  await sleep(30);
  while (state.busy || state.pending) {
    if (token !== demo.token) return false;
    await sleep(60);
  }
  return token === demo.token;
}

function stopDemo(message = "") {
  if (!demo.running) return;
  demo.token += 1;
  demo.running = false;
  setDemoUI(false);
  demoFocus(null);
  demoCaption(message, message ? 2500 : 0);
}

async function runDemo() {
  dismissNudge();
  demo.token += 1;
  const token = demo.token;
  demo.running = true;
  setDemoUI(true);
  const byId = (id, i) => state.scenarios.find((x) => x.id === id) || state.scenarios[i];
  const switchEl = (m) => document.querySelector(`#lab-chips [data-mutation="${m.id}"]`);
  try {
    if (currentMode() !== "simple") setMode("simple");
    window.scrollTo({ top: 0, behavior: reducedMotion() ? "auto" : "smooth" });

    const s1 = byId("de-cold-chain-hitl", 0);
    demoCaption("1/3 · Customs papers missing: Standard AI ships anyway, the safety check holds it for a human.");
    selectScenario(s1, { scroll: false });
    if (!(await demoIdle(token))) return;
    demoFocus($("flow-card"));
    if (!(await demoPause(3000, token))) return;

    const m1 = s1.mutations.find((m) => m.id === "attach-evidence") || s1.mutations[0];
    demoCaption("2/3 · Add the customs form & temperature log: the gate turns green and it runs safely.");
    demoFocus(switchEl(m1));
    applyMutation(m1);
    if (!(await demoIdle(token))) return;
    demoFocus($("flow-card"));
    if (!(await demoPause(3500, token))) return;

    const s2 = byId("de-temporal-sla-conflict", 1);
    demoCaption("3/3 · Impossible schedule: the safety check proves the times cannot all fit…");
    selectScenario(s2, { scroll: false });
    if (!(await demoIdle(token))) return;
    demoFocus($("flow-card"));
    if (!(await demoPause(1700, token))) return;
    const m2 = s2.mutations[0];
    demoCaption("…move the inspection to 07:00 and the conflict is gone.");
    demoFocus(switchEl(m2));
    applyMutation(m2);
    if (!(await demoIdle(token))) return;
    demoFocus($("flow-card"));
    if (!(await demoPause(1800, token))) return;
  } finally {
    if (token === demo.token) {
      demo.running = false;
      setDemoUI(false);
      demoFocus(null);
      demoCaption("Now try flipping any switch yourself, or open Engineer View.", 7000);
    }
  }
}

function toggleDemo() {
  if (demo.running) stopDemo("Demo stopped.");
  else runDemo();
}

function initDemo() {
  $("demo-btn").addEventListener("click", toggleDemo);
  // any real click on the controls the demo drives hands control back to the visitor
  document.addEventListener("click", (e) => {
    const el = e.target instanceof Element ? e.target : null;
    if (!el) return;
    if (el.closest("#scenario-grid, #lab-chips, #mode-switch, #edit-toggle, #bridge-btn")) {
      dismissNudge();
      stopDemo();
    }
  }, true);
}

// --------------------------------------------------------------------------- command palette

function commands() {
  const list = [];
  state.scenarios.forEach((sc, i) => list.push({
    group: "Scenarios", label: `${i + 1}. ${sc.short_title || sc.title}`, hint: sc.plain_tag || sc.category, run: () => selectScenario(sc),
  }));
  for (const { m, active, available } of applicableMutations()) {
    if (!active && !available) continue;
    const on = switchOn(m, active);
    const hint = active ? `restore original · ${m.group}` : `turn ${on ? "OFF" : "ON"} · ${m.group}`;
    list.push({ group: "Switches", label: `Turn ${on ? "off" : "on"}: ${m.switch_label || m.label}`, hint, run: () => applyMutation(m) });
  }
  list.push(
    { group: "View", label: "Simple View", hint: "overview", run: () => { setMode("simple"); window.scrollTo({ top: 0 }); } },
    { group: "View", label: "Engineer View", hint: "trace & proofs", run: () => setMode("engineer", { scroll: true }) },
  );
  TABS.forEach((t, i) => list.push({
    group: "Under the hood", label: `Open ${TAB_LABEL[t]}`, hint: `tab ${i + 1}`,
    run: () => setMode("engineer", { scroll: true, tab: t, target: "inspector" }),
  }));
  list.push(
    { group: "Actions", label: "Replay how it decided", hint: "6 steps", run: () => inEngineer(() => { $("pipeline").scrollIntoView({ block: "center" }); replay(); }) },
    { group: "Actions", label: "Run current request", hint: "Ctrl+Enter", run: () => run({ label: "Custom request", scroll: true, reason: "manual" }) },
    { group: "Actions", label: "Copy as curl", hint: "/v1/orchestrate", run: () => copyText(curlCommand($("query").value.trim()), "curl command") },
    { group: "Actions", label: "Download audit_trace.json", hint: "export", run: () => { if (state.last) downloadJson(state.last.audit, "audit_trace.json"); } },
    { group: "Actions", label: "Edit raw prompt", hint: "DE/EN editor", run: () => { state.editorOpen = true; syncEditor(); $("query").focus(); } },
    { group: "Help", label: "Quick tour", hint: "3 steps", run: startTour },
    { group: "Help", label: demo.running ? "Stop demo" : "Watch 10s demo", hint: "3 beats", run: toggleDemo },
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
  $("footer-palette").addEventListener("click", openPalette);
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
      endTour();
      if ($("palette").hidden) openPalette(); else closePalette();
    } else if (e.key === "Escape" && !$("palette").hidden) {
      closePalette();
    } else if (e.key === "Escape" && !$("tour").hidden) {
      endTour();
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
  initModes();
  initTour();
  initDemo();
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
