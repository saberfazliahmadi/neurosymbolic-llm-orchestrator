// Inspector tabs: proof trees, Allen timeline, POP DAG + simulator, retrieval & router
// economics, behavior-tree waterfall and developer export. Presentation only: every
// number shown here comes from the backend payload or from a live backend call.

import {
  $, api, clear, compact, copyText, curlCommand, downloadJson, empty, h, hideTooltip, money,
  ms, reducedMotion, s, showTooltip, subhead, toast, usd,
} from "./dom.js";

const ALLEN_LABEL = {
  "<": "before", ">": "after", m: "meets", mi: "met by", o: "overlaps", oi: "overlapped by",
  s: "starts", si: "started by", d: "during", di: "contains", f: "finishes", fi: "finished by", "=": "equals",
};

function setCount(name, text) {
  const el = document.querySelector(`[data-count="${name}"]`);
  if (el) el.textContent = text;
}

function chain(steps) {
  const out = h("div", { class: "chain" });
  steps.forEach((step, i) => {
    if (i) out.append(h("span", { class: "chain__arrow", "aria-hidden": "true" }, "→"));
    out.append(h("span", { class: "chain__step" }, step));
  });
  return out;
}

function fact(label, value, mod = "") {
  return h("div", { class: "fact" },
    h("div", { class: "fact__label" }, label),
    h("div", { class: `fact__value ${mod}` }, value));
}

const norm = (text) => String(text).replace(/\s+/g, "").toLowerCase();

// =========================================================================== tab 1: logic

function renderLogic(result) {
  const a = result.audit;
  const panel = clear($("panel-logic"));
  const reqs = a.compliance ? a.compliance.requirements : [];
  const facts = a.extraction ? a.extraction.facts : [];
  setCount("logic", reqs.length ? String(reqs.length) : "");

  const binding = h("div", { class: "binding", "aria-live": "polite" },
    h("span", { class: "binding__label" }, "Substitution inspector"),
    h("span", { class: "binding__text" }, "Hover or focus any proof node to see its rule, variable bindings and the facts it rests on."));
  const factRows = [];
  let pinned = null;

  const highlight = (node, el) => {
    const subs = Object.entries(node.substitution || {});
    const values = new Set(subs.map(([, v]) => norm(v)));
    const goal = norm(node.goal);
    for (const { row, clause, args } of factRows) {
      const hit = clause === goal || args.some((x) => values.has(x));
      row.classList.toggle("is-related", hit);
      row.classList.toggle("is-exact", clause === goal);
    }
    for (const other of panel.querySelectorAll(".node.is-focus")) other.classList.remove("is-focus");
    if (el) el.classList.add("is-focus");
    const text = binding.querySelector(".binding__text");
    clear(text).append(
      h("code", {}, node.goal), " ← ",
      h("span", { class: `node__rule ${node.rule === "fact" ? "node__rule--fact" : ""}` }, node.rule === "fact" ? "fact" : `rule ${node.rule}`),
      ...(subs.length
        ? [" with ", h("code", { class: "binding__subs" }, `{${subs.map(([k, v]) => `${k}: ${v}`).join(", ")}}`)]
        : [" (ground fact)"]),
    );
  };
  const unhighlight = () => {
    if (pinned) return;
    for (const { row } of factRows) row.classList.remove("is-related", "is-exact");
    for (const other of panel.querySelectorAll(".node.is-focus")) other.classList.remove("is-focus");
  };

  const proofNode = (node) => {
    const isFact = node.rule === "fact";
    const subs = Object.entries(node.substitution || {});
    const label = h("span", { class: "node", tabindex: "0" },
      h("span", { class: "node__goal" }, node.goal),
      h("span", { class: `node__rule ${isFact ? "node__rule--fact" : ""}` }, isFact ? "fact" : `rule ${node.rule}`),
      subs.length ? h("span", { class: "node__sub" }, `{${subs.map(([k, v]) => `${k}: ${v}`).join(", ")}}`) : null);
    label.addEventListener("pointerenter", () => { if (!pinned) highlight(node, label); });
    label.addEventListener("pointerleave", unhighlight);
    label.addEventListener("focus", () => { if (!pinned) highlight(node, label); });
    label.addEventListener("blur", unhighlight);
    label.addEventListener("click", (e) => {
      e.preventDefault();
      if (pinned === label) { pinned = null; unhighlight(); return; }
      pinned = null;
      highlight(node, label);
      pinned = label;
    });
    if (!node.children || !node.children.length) return h("li", {}, h("span", { class: "leaf", "aria-hidden": "true" }), label);
    return h("li", {},
      h("details", { open: true },
        h("summary", { "aria-label": `Toggle ${node.goal}` }, label),
        h("ul", {}, node.children.map(proofNode))));
  };
  const proofTree = (root) => h("ul", { class: "tree" }, proofNode(root));

  if (!reqs.length) {
    panel.append(subhead("What the rules require"));
    panel.append(empty(a.extraction && a.extraction.intent === "question"
      ? "This is a policy question, not a shipment, so no requirements apply."
      : "No requirements were derived for this request."));
  } else {
    const notes = new Map((result.obligations || []).map((o) => [o.requirement, o]));
    const passed = reqs.filter((r) => r.satisfied).length;
    panel.append(subhead(`What the rules require · ${passed} of ${reqs.length} met`));
    panel.append(h("div", { class: "explain-cards" }, reqs.map((r) => {
      const n = notes.get(r.requirement);
      return h("div", { class: `explain-card ${r.satisfied ? "explain-card--ok" : "explain-card--bad"}` },
        h("div", { class: "explain-card__head" },
          h("span", { class: "explain-card__mark", "aria-hidden": "true" }, r.satisfied ? "✓" : "✗"),
          h("strong", {}, n ? n.title : r.requirement),
          h("code", { class: "explain-card__id" }, r.requirement)),
        h("p", { class: "explain-card__why" }, h("span", { class: "muted" }, "Why it's required: "), n ? n.why : r.required_because.goal),
        h("p", { class: "explain-card__status" }, n ? n.status : (r.satisfied ? "Provided." : "Missing.")));
    })));

    const toggleAll = (open) => {
      proofFold.open = true;
      for (const d of proofFold.querySelectorAll(".tree details, details.proof-block")) d.open = open;
    };
    const proofBody = h("div", { class: "fold__body" },
      h("div", { class: "toolbar fold__tools" },
        h("button", { class: "btn btn--small", type: "button", onclick: () => toggleAll(true) }, "Expand all"),
        h("button", { class: "btn btn--small", type: "button", onclick: () => toggleAll(false) }, "Collapse all")),
      binding);
    const proofFold = h("details", { class: "fold fold--primary" },
      h("summary", {}, "View formal Horn proof tree ", h("span", { class: "muted" }, "· goal ← rule · substitution · facts")),
      proofBody);
    panel.append(proofFold);
    for (const r of reqs) {
      proofBody.append(h("details", { class: "proof-block", open: !r.satisfied },
        h("summary", {}, h("span", { class: "mono" }, r.requirement),
          h("span", { class: `badge ${r.satisfied ? "badge--ok" : "badge--bad"}` }, r.satisfied ? "Satisfied" : "Violated")),
        h("div", { class: "proof-grid" },
          h("div", {}, h("p", { class: "proof-caption" }, "Why it is required"), proofTree(r.required_because)),
          h("div", {}, h("p", { class: "proof-caption" }, "Why it is satisfied"),
            r.satisfied_because ? proofTree(r.satisfied_because)
              : h("p", { class: "closed-world" }, "No proof exists in the knowledge base. Under the closed-world assumption the obligation is unmet.")))));
    }
  }

  if (!facts.length) { panel.append(h("p", { class: "muted small fold-note" }, "No ground facts were extracted.")); return; }
  const tbody = h("tbody");
  for (const f of facts) {
    const clause = `${f.predicate}(${f.args.join(", ")})`;
    const row = h("tr", {},
      h("td", { class: "mono" }, f.predicate),
      h("td", { class: "mono" }, f.args.join(", ")),
      h("td", { class: "mono" }, clause));
    factRows.push({ row, clause: norm(clause), args: f.args.map(norm) });
    tbody.append(row);
  }
  panel.append(h("details", { class: "fold" },
    h("summary", {}, `Extracted facts (${facts.length}) `, h("span", { class: "muted" }, "· what the LLM read from the text")),
    h("div", { class: "table-wrap" }, h("table", { class: "data" },
      h("thead", {}, h("tr", {}, h("th", {}, "Predicate"), h("th", {}, "Arguments"), h("th", {}, "Horn clause"))), tbody))));
}

// =========================================================================== tab 2: temporal

function fmtHour(hour, multiDay) {
  const day = Math.floor(hour / 24) + 1;
  const total = Math.round(hour * 60);
  const hh = Math.floor((total % 1440) / 60);
  const mm = total % 60;
  const t = `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
  return multiDay ? `D${day} ${t}` : t;
}

function relationsFor(name, network) {
  const out = [];
  for (const [pair, rels] of Object.entries(network || {})) {
    const [src, dst] = pair.split(" -> ");
    if (src !== name && dst !== name) continue;
    const text = rels.length ? rels.map((r) => `${r} (${ALLEN_LABEL[r] || r})`).join(" ∨ ") : "∅ no relation possible";
    out.push(`${src} → ${dst}: ${text}`);
  }
  return out;
}

function conflictWindow(intervals, temporal) {
  if (!temporal || temporal.consistent || !temporal.conflict) return { names: new Set(), band: null };
  const c = temporal.conflict;
  const names = new Set([c.source, c.target]);
  for (const iv of intervals) {
    if (c.contributing_constraints.some((t) => t.includes(iv.name))) names.add(iv.name);
  }
  const involved = intervals.filter((iv) => names.has(iv.name));
  if (involved.length < 2) return { names, band: involved.length ? [involved[0].start, involved[0].end] : null };
  const lo = Math.max(...involved.map((iv) => iv.start));
  const hi = Math.min(...involved.map((iv) => iv.end));
  return { names, band: hi > lo ? [lo, hi] : [Math.min(...involved.map((i) => i.start)), Math.max(...involved.map((i) => i.end))] };
}

function timeline(intervals, temporal) {
  const { names: conflictNames, band } = conflictWindow(intervals, temporal);
  const lo = Math.floor(Math.min(...intervals.map((i) => i.start)) - 1);
  const hi = Math.ceil(Math.max(...intervals.map((i) => i.end)) + 1);
  const span = Math.max(1, hi - lo);
  const multiDay = Math.floor(lo / 24) !== Math.floor((hi - 0.001) / 24);
  const labelW = 170;
  const width = 860;
  const laneH = 40;
  const top = 18;
  const plotW = width - labelW - 24;
  const height = top + intervals.length * laneH + 36;
  const x = (v) => labelW + ((v - lo) / span) * plotW;
  const labelEvery = span <= 10 ? 1 : span <= 20 ? 2 : span <= 48 ? 4 : 12;

  const svg = s("svg", { class: "timeline", viewBox: `0 0 ${width} ${height}`, role: "img",
    "aria-label": `Timeline of ${intervals.length} intervals${band ? ", with the conflicting window highlighted" : ""}` });
  const axisY = top + intervals.length * laneH + 4;
  for (let t = lo; t <= hi; t += 1) {
    const major = (t - lo) % labelEvery === 0;
    svg.append(s("line", { class: major ? "grid grid--major" : "grid", x1: x(t), x2: x(t), y1: top - 8, y2: axisY }));
    if (major) svg.append(s("text", { class: "tick", x: x(t), y: axisY + 18, "text-anchor": "middle" }, fmtHour(t, multiDay)));
  }
  if (band) {
    svg.append(s("rect", { class: "conflict-band", x: x(band[0]), y: top - 10, width: Math.max(3, x(band[1]) - x(band[0])), height: axisY - top + 10, rx: 3 },
      s("title", {}, `Conflict window ${fmtHour(band[0], multiDay)}–${fmtHour(band[1], multiDay)}`)));
    svg.append(s("text", { class: "conflict-label", x: (x(band[0]) + x(band[1])) / 2, y: top - 12, "text-anchor": "middle" }, "SLA conflict"));
  }
  svg.append(s("line", { class: "axis", x1: labelW, x2: labelW + plotW, y1: axisY, y2: axisY }));
  intervals.forEach((iv, i) => {
    const y = top + i * laneH;
    const conflict = conflictNames.has(iv.name);
    svg.append(s("text", { class: "lane-label", x: labelW - 12, y: y + laneH / 2 + 4, "text-anchor": "end" }, iv.name));
    const bw = Math.max(3, x(iv.end) - x(iv.start));
    const lines = [
      iv.name,
      `[${iv.start}, ${iv.end}] h  ·  ${fmtHour(iv.start, true)} – ${fmtHour(iv.end, true)}  ·  ${((iv.end - iv.start) * 60).toFixed(0)} min`,
      ...relationsFor(iv.name, temporal && temporal.network),
    ];
    const bar = s("rect", { class: `bar ${conflict ? "bar--conflict" : ""}`, x: x(iv.start), y: y + 8, width: bw, height: laneH - 16, rx: 5,
      tabindex: "0", role: "button", "aria-label": lines.join(". ") });
    const show = () => showTooltip(bar, lines);
    bar.addEventListener("pointerenter", show);
    bar.addEventListener("focus", show);
    bar.addEventListener("pointerleave", hideTooltip);
    bar.addEventListener("blur", hideTooltip);
    svg.append(bar);
    if (bw > 92) {
      svg.append(s("text", { class: "bar-label", x: x(iv.start) + 9, y: y + laneH / 2 + 4 },
        `${fmtHour(iv.start, false)}–${fmtHour(iv.end, false)}`));
    }
  });
  return h("div", { class: "timeline-wrap" }, svg);
}

function relChips(rels) {
  if (!rels.length) return h("span", { class: "rel-chip rel-chip--empty" }, "∅ no relation possible");
  return rels.map((r) => h("span", { class: "rel-chip", title: ALLEN_LABEL[r] || r }, `${r} · ${ALLEN_LABEL[r] || r}`));
}

function temporalStatus(t) {
  if (!t) return null;
  if (t.consistent) return h("div", { class: "callout callout--ok" }, h("strong", {}, "Consistent. "), `The Allen network is path-consistent after ${t.propagation_steps} propagation steps.`);
  const c = t.conflict;
  return h("div", { class: "callout callout--bad", role: "note" },
    h("strong", {}, c ? `Contradiction: ${c.source} ↔ ${c.target}. ` : "Contradiction. "),
    "Path-consistency empties this relation, so no schedule satisfies every SLA clause.",
    c ? h("ul", {}, c.contributing_constraints.map((x) => h("li", {}, x))) : null);
}

function renderTemporal(result, ctx) {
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

  const statusSlot = h("div", {}, temporalStatus(a.temporal));
  const timelineSlot = h("div", {});
  panel.append(statusSlot);
  panel.append(subhead("Timeline · hover a bar for exact times and relations"));
  panel.append(timelineSlot);
  timelineSlot.append(intervals.length ? timeline(intervals, a.temporal) : empty("Only qualitative constraints; no concrete clock times."));

  // ---- what-if window lab: shift intervals and re-verify through POST /v1/verify-temporal
  if (intervals.length) {
    const working = intervals.map((iv) => ({ ...iv }));
    const result_ = h("span", { class: "window-lab__result", "aria-live": "polite" });
    const rows = h("div", { class: "window-lab__rows" });
    const draw = () => {
      clear(rows);
      working.forEach((iv, i) => {
        const shift = (delta) => { iv.start = +(iv.start + delta).toFixed(2); iv.end = +(iv.end + delta).toFixed(2); draw(); };
        rows.append(h("div", { class: "window-lab__row" },
          h("span", { class: "mono window-lab__name" }, iv.name),
          h("button", { class: "btn btn--small btn--icon-only", type: "button", "aria-label": `Shift ${iv.name} 30 minutes earlier`, onclick: () => shift(-0.5) }, "−30m"),
          h("span", { class: "mono window-lab__time" }, `${fmtHour(iv.start, false)}–${fmtHour(iv.end, false)}`),
          h("button", { class: "btn btn--small btn--icon-only", type: "button", "aria-label": `Shift ${iv.name} 30 minutes later`, onclick: () => shift(0.5) }, "+30m"),
          working[i].start !== intervals[i].start ? h("span", { class: "badge badge--info" }, "moved") : null));
      });
    };
    draw();
    const verify = async () => {
      clear(result_).append("Verifying…");
      try {
        const report = await api("v1/verify-temporal", { method: "POST", body: JSON.stringify({ intervals: working, constraints }) });
        clear(statusSlot).append(temporalStatus(report));
        clear(timelineSlot).append(timeline(working, report));
        clear(result_).append(h("span", { class: `badge ${report.consistent ? "badge--ok" : "badge--bad"}` }, report.consistent ? "consistent" : "conflict"),
          ` live result from POST /v1/verify-temporal (${report.propagation_steps} steps)`);
        toast(report.consistent ? "Alternate window is SLA-consistent" : "Alternate window still violates the SLA", report.consistent ? "ok" : "warn");
      } catch (err) {
        clear(result_).append(h("span", { class: "text-bad" }, err.message));
      }
    };
    const reset = () => {
      working.forEach((iv, i) => { iv.start = intervals[i].start; iv.end = intervals[i].end; });
      draw();
      clear(statusSlot).append(temporalStatus(a.temporal));
      clear(timelineSlot).append(timeline(intervals, a.temporal));
      clear(result_);
    };
    const fix = ctx.mutationFor("temporal");
    panel.append(h("div", { class: "window-lab" },
      h("div", { class: "window-lab__head" },
        h("strong", {}, "Test an alternate window"),
        h("span", { class: "muted" }, "Shift intervals, then re-run Allen path-consistency on the backend.")),
      rows,
      h("div", { class: "toolbar" },
        h("button", { class: "btn btn--small btn--primary", type: "button", onclick: verify }, "Re-verify window"),
        h("button", { class: "btn btn--small", type: "button", onclick: reset }, "Reset"),
        fix ? h("button", { class: "btn btn--small btn--accent", type: "button", onclick: () => ctx.applyMutation(fix) }, `Apply fix to request: ${fix.label}`) : null,
        result_)));
  }

  const grid = h("div", { class: "grid-2" });
  grid.append(
    h("div", {}, subhead("SLA constraints (input)"),
      constraints.length
        ? h("div", { class: "table-wrap" }, h("table", { class: "data" },
          h("thead", {}, h("tr", {}, h("th", {}, "Source"), h("th", {}, "Relation"), h("th", {}, "Target"))),
          h("tbody", {}, constraints.map((c) => h("tr", { title: c.label || "" },
            h("td", { class: "mono" }, c.source), h("td", {}, relChips(c.relations)), h("td", { class: "mono" }, c.target))))))
        : empty("No qualitative constraints.")),
    h("div", {}, subhead("Propagated network (path-consistency)"),
      a.temporal && Object.keys(a.temporal.network).length
        ? h("div", { class: "table-wrap" }, h("table", { class: "data" },
          h("thead", {}, h("tr", {}, h("th", {}, "Pair"), h("th", {}, "Possible relations"))),
          h("tbody", {}, Object.entries(a.temporal.network).map(([pair, rels]) => h("tr", {}, h("td", { class: "mono" }, pair), h("td", {}, relChips(rels)))))))
        : empty("No propagated relations.")));
  panel.append(h("details", { class: "fold" },
    h("summary", {}, "View full Allen constraint network ", h("span", { class: "muted" }, `· ${constraints.length} constraints, ${a.temporal ? Object.keys(a.temporal.network).length : 0} propagated pairs`)),
    grid));
}

// =========================================================================== tab 3: plan

function shortAction(action) {
  const i = action.indexOf("(");
  return i > 0 ? action.slice(0, i) : action;
}

function dag(plan) {
  const byId = new Map(plan.steps.map((st) => [st.step_id, st]));
  const needStart = plan.causal_links.some((l) => !byId.has(l.producer));
  const needGoal = plan.causal_links.some((l) => !byId.has(l.consumer));
  const cols = [];
  if (needStart) cols.push([{ id: "start", label: "START", meta: "initial state", kind: "terminal" }]);
  plan.stages.forEach((_, k) => cols.push(plan.steps.filter((st) => st.stage === k).map((st) => ({
    id: st.step_id, label: shortAction(st.action), full: st.action, meta: `${usd(st.cost_usd, 2)} · ${st.latency_s}s`, kind: "tool", step: st,
  }))));
  if (needGoal) cols.push([{ id: "goal", label: "GOAL", meta: "verified state", kind: "terminal" }]);

  const nodeW = 172;
  const nodeH = 54;
  const colGap = 42;
  const rowGap = 16;
  const padX = 12;
  const padTop = 30;
  const maxRows = Math.max(...cols.map((c) => c.length));
  const width = padX * 2 + cols.length * nodeW + (cols.length - 1) * colGap;
  const height = padTop + maxRows * (nodeH + rowGap) + 8;
  const pos = new Map();
  cols.forEach((col, ci) => {
    const colH = col.length * nodeH + (col.length - 1) * rowGap;
    const offset = padTop + (maxRows * (nodeH + rowGap) - rowGap - colH) / 2;
    col.forEach((n, ri) => pos.set(n.id, { x: padX + ci * (nodeW + colGap), y: offset + ri * (nodeH + rowGap), n, ci }));
  });

  const svg = s("svg", { class: "dag", viewBox: `0 0 ${width} ${height}`, style: `min-width:${Math.min(width, 760)}px;max-width:${width}px`, role: "img",
    "aria-label": `Partial-order plan: ${plan.steps.length} tools in ${plan.stages.length} stages, ${plan.causal_links.length} causal links` });
  svg.append(s("defs", {},
    s("marker", { id: "dag-arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" },
      s("path", { d: "M0,0 L10,5 L0,10 z", class: "dag-arrowhead" }))));
  cols.forEach((col, ci) => {
    const isStage = !(needStart && ci === 0) && !(needGoal && ci === cols.length - 1);
    if (!isStage) return;
    const k = ci - (needStart ? 1 : 0);
    const x = padX + ci * (nodeW + colGap);
    svg.append(s("text", { class: "dag-stage", x: x + nodeW / 2, y: 16, "text-anchor": "middle" },
      `STAGE ${k}${col.length > 1 ? ` · ${col.length} PARALLEL` : ""}`));
  });

  const idOf = (id, producer) => (byId.has(id) ? id : producer ? "start" : "goal");
  const edges = [];
  const edgeLayer = s("g", { class: "dag-edges" });
  for (const link of plan.causal_links) {
    const a = pos.get(idOf(link.producer, true));
    const b = pos.get(idOf(link.consumer, false));
    if (!a || !b) continue;
    const x1 = a.x + nodeW;
    const y1 = a.y + nodeH / 2;
    const x2 = b.x - 2;
    const y2 = b.y + nodeH / 2;
    const dx = Math.max(30, (x2 - x1) / 2);
    const path = s("path", { class: "dag-edge", d: `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`, "marker-end": "url(#dag-arrow)" },
      s("title", {}, `${a.n.full || a.n.label} ──${link.condition}──▶ ${b.n.full || b.n.label}`));
    edges.push({ path, from: a.n.id, to: b.n.id });
    edgeLayer.append(path);
  }
  svg.append(edgeLayer);

  const nodeEls = new Map();
  for (const { x, y, n } of pos.values()) {
    const g = s("g", { class: `dag-node dag-node--${n.kind}`, transform: `translate(${x},${y})`, tabindex: "0", role: "button",
      "aria-label": `${n.full || n.label}${n.meta ? `, ${n.meta}` : ""}` });
    g.append(
      s("rect", { class: "dag-node__box", width: nodeW, height: nodeH, rx: 8 }),
      s("rect", { class: "dag-node__progress", width: 0, height: 3, y: nodeH - 3, rx: 1.5 }),
      s("text", { class: "dag-node__label", x: 12, y: 22 }, n.label.length > 21 ? `${n.label.slice(0, 20)}…` : n.label),
      s("text", { class: "dag-node__meta", x: 12, y: 40 }, n.meta || ""),
      s("title", {}, n.full || n.label));
    nodeEls.set(n.id, g);
    const focus = () => {
      svg.classList.add("is-focusing");
      g.classList.add("is-focus");
      for (const e of edges) {
        if (e.to === n.id) { e.path.classList.add("is-in"); nodeEls.get(e.from).classList.add("is-pre"); }
        if (e.from === n.id) { e.path.classList.add("is-out"); nodeEls.get(e.to).classList.add("is-post"); }
      }
    };
    const blur = () => {
      svg.classList.remove("is-focusing");
      for (const el of nodeEls.values()) el.classList.remove("is-focus", "is-pre", "is-post");
      for (const e of edges) e.path.classList.remove("is-in", "is-out");
    };
    g.addEventListener("pointerenter", focus);
    g.addEventListener("pointerleave", blur);
    g.addEventListener("focus", focus);
    g.addEventListener("blur", blur);
    svg.append(g);
  }
  return { svg, nodeEls, nodeW };
}

function simulator(plan, graph) {
  const stageStart = [];
  let t = 0;
  plan.stages.forEach((_, k) => {
    stageStart[k] = t;
    t += Math.max(0, ...plan.steps.filter((st) => st.stage === k).map((st) => st.latency_s));
  });
  const popTotal = t;
  const seqTotal = plan.steps.reduce((acc, st) => acc + st.latency_s, 0);
  const costTotal = plan.steps.reduce((acc, st) => acc + st.cost_usd, 0);

  const clock = h("span", { class: "sim__value mono" }, "0.0 s");
  const spend = h("span", { class: "sim__value mono" }, usd(0, 2));
  const seq = h("span", { class: "sim__value mono" }, `${seqTotal.toFixed(1)} s`);
  const verdict = h("span", { class: "sim__verdict", "aria-live": "polite" });
  const btn = h("button", { class: "btn btn--small btn--primary", type: "button" }, "▶ Simulate parallel execution");
  let raf = null;

  const paint = (now) => {
    let spent = 0;
    for (const st of plan.steps) {
      const g = graph.nodeEls.get(st.step_id);
      if (!g) continue;
      const start = stageStart[st.stage];
      const end = start + st.latency_s;
      const p = now <= start ? 0 : now >= end ? 1 : (now - start) / Math.max(1e-6, st.latency_s);
      g.classList.toggle("is-running", p > 0 && p < 1);
      g.classList.toggle("is-done", p >= 1);
      g.querySelector(".dag-node__progress").setAttribute("width", String(graph.nodeW * p));
      if (p >= 1) spent += st.cost_usd;
    }
    clock.textContent = `${now.toFixed(1)} s`;
    spend.textContent = usd(spent, 2);
  };
  const finish = () => {
    paint(popTotal);
    const saved = seqTotal > 0 ? (100 * (1 - popTotal / seqTotal)) : 0;
    verdict.textContent = `POP finishes in ${popTotal.toFixed(1)} s vs. ${seqTotal.toFixed(1)} s sequential (${saved.toFixed(0)} % faster), same ${usd(costTotal, 2)} tool spend, every linearization verified.`;
    btn.disabled = false;
    btn.textContent = "↺ Replay simulation";
  };
  btn.addEventListener("click", () => {
    if (raf) cancelAnimationFrame(raf);
    btn.disabled = true;
    verdict.textContent = "";
    if (reducedMotion()) { finish(); return; }
    const realMs = Math.min(5200, Math.max(2600, popTotal * 160));
    const t0 = performance.now();
    const step = (tick) => {
      const now = Math.min(popTotal, ((tick - t0) / realMs) * popTotal);
      paint(now);
      if (now < popTotal) raf = requestAnimationFrame(step);
      else { raf = null; finish(); }
    };
    raf = requestAnimationFrame(step);
  });
  return h("div", { class: "sim" },
    btn,
    h("div", { class: "sim__stat" }, h("span", { class: "sim__label" }, "Simulated clock (POP)"), clock),
    h("div", { class: "sim__stat" }, h("span", { class: "sim__label" }, "Sequential tool calling"), seq),
    h("div", { class: "sim__stat" }, h("span", { class: "sim__label" }, "Tool spend"), spend),
    verdict);
}

function contingencyTree(root) {
  const choice = new Map();
  const host = h("div", { class: "ctree-host" });
  const worldOut = h("div", { class: "ctree-world", "aria-live": "polite" });

  const pathSteps = () => {
    const out = [];
    let node = root;
    const flags = [];
    while (node) {
      out.push(...(node.steps || []));
      if (!node.branch_on || !choice.has(node)) break;
      const v = choice.get(node);
      flags.push(`${node.branch_on} = ${v ? "TRUE" : "FALSE"}`);
      node = v ? node.if_true : node.if_false;
    }
    return { out, flags };
  };

  const render = () => {
    clear(host).append(nodeView(root, true));
    const { out, flags } = pathSteps();
    clear(worldOut);
    if (!flags.length) {
      worldOut.append(h("span", { class: "muted" }, "Click a branch to simulate that possible world."));
    } else {
      worldOut.append(h("div", { class: "ctree-world__title" }, `World: ${flags.join(", ")}`), chain(out));
    }
  };
  const nodeView = (node, onPath) => {
    const wrap = h("div", { class: `ctree ${onPath ? "" : "is-off-path"}` });
    const sense = Boolean(node.branch_on);
    wrap.append(h("div", { class: `ctree__node ${sense ? "ctree__node--sense" : ""}` },
      sense ? h("div", { class: "ctree__kind" }, "Sense action") : h("div", { class: "ctree__kind" }, "Execute"),
      (node.steps || []).length ? chain(node.steps) : h("span", { class: "muted" }, "No further action needed"),
      sense ? h("div", { class: "ctree__observe" }, `Observe ${node.branch_on}, then branch`) : null));
    if (sense) {
      const chosen = choice.has(node) ? choice.get(node) : null;
      const branch = (value, child) => {
        const active = chosen === value;
        const off = chosen !== null && !active;
        return h("div", { class: `ctree__branch ${active ? "is-active" : ""}` },
          h("button", { class: `ctree__pick ctree__pick--${value ? "true" : "false"}`, type: "button", "aria-pressed": active ? "true" : "false",
            onclick: () => { if (active) choice.delete(node); else choice.set(node, value); render(); } },
          `IF ${node.branch_on} = ${value ? "TRUE" : "FALSE"}`),
          child ? nodeView(child, onPath && !off) : h("span", { class: "muted" }, "—"));
      };
      wrap.append(h("div", { class: "ctree__branches" }, branch(true, node.if_true), branch(false, node.if_false)));
    }
    return wrap;
  };
  render();
  return h("div", {}, host, worldOut);
}

function renderPlan(result) {
  const a = result.audit;
  const panel = clear($("panel-plan"));
  const plan = a.plan;
  setCount("plan", plan ? `${plan.steps.length}` : "");
  if (!plan) {
    panel.append(empty(a.outcome === "escalated_to_human"
      ? "No plan was synthesised: the symbolic verifier blocked the case before planning. Zero tools ran."
      : "No tool calls were requested, so no plan was synthesised."));
    if (result.baseline.plan.length) {
      panel.append(subhead("Tool chain the pure LLM would have executed"), chain(result.baseline.plan));
    }
    return;
  }

  panel.append(h("div", { class: "plan-meta" },
    h("span", { class: "badge badge--info" }, `HTN ${plan.htn_task || "–"}`),
    h("span", { class: "badge badge--neutral" }, `HTN cost ${plan.htn_cost ?? "–"} → A* ${plan.optimized_cost}`),
    h("span", { class: "badge badge--neutral" }, `tools ${usd(plan.total_cost_usd, 2)}`),
    h("span", { class: "badge badge--neutral" }, `critical path ${plan.critical_path_latency_s}s`),
    h("span", { class: `badge ${plan.all_linearizations_valid ? "badge--ok" : "badge--bad"}` },
      plan.all_linearizations_valid ? "all linearizations valid" : "linearization check failed")));

  const contingent = plan.contingency && plan.contingency.branch_on;
  if (contingent) {
    panel.append(subhead("AND-OR contingency tree (click a branch to simulate each possible world)"));
    panel.append(contingencyTree(plan.contingency));
  }

  const graph = dag(plan);
  panel.append(subhead(contingent ? "Pessimistic-world POP schedule (hover a tool to trace its causal links)" : "Partial-order plan DAG (hover a tool to trace its causal links)"));
  panel.append(h("div", { class: "dag-legend" },
    h("span", { class: "legend legend--in" }, "requires (incoming causal link)"),
    h("span", { class: "legend legend--out" }, "unlocks (outgoing causal link)")));
  panel.append(h("div", { class: "dag-wrap" }, graph.svg));
  panel.append(simulator(plan, graph));

  const byId = new Map(plan.steps.map((st) => [st.step_id, st]));
  panel.append(h("details", { class: "fold" },
    h("summary", {}, `Causal links (${plan.causal_links.length})`),
    plan.causal_links.length
      ? h("div", { class: "links" }, plan.causal_links.map((l) => {
        const p = byId.get(l.producer);
        const c = byId.get(l.consumer);
        return h("span", { class: "link-pill" }, p ? p.action : "START", " ──", h("b", {}, l.condition), "──▶ ", c ? c.action : "GOAL");
      }))
      : empty("No causal links (all goals hold initially).")));

  panel.append(h("details", { class: "fold" },
    h("summary", {}, `Execution log & pure-LLM tool chain (${a.execution.length} calls)`),
    h("div", { class: "grid-2" },
    h("div", {}, subhead("Pure LLM tool chain (mention order, unchecked)"),
      result.baseline.plan.length ? chain(result.baseline.plan) : empty("No tools mentioned.")),
    h("div", {}, subhead("Guarded execution log"),
      a.execution.length
        ? h("ul", { class: "exec-list" }, a.execution.map((e) => h("li", { class: "exec-item" },
          h("span", { class: `badge ${e.status === "ok" ? "badge--ok" : e.status === "recovered" ? "badge--warn" : e.status === "skipped" ? "badge--neutral" : "badge--bad"}` }, e.status),
          h("span", { class: "mono" }, e.action),
          e.detail ? h("span", { class: "muted" }, e.detail) : null)))
        : empty("Nothing executed.")))));
}

// =========================================================================== tab 4: retrieval & router

const FEATURES = [
  { key: "token_length", label: "token_length", max: 160, fmt: (v) => `${v} tokens`, hint: "Surface tokens in the request." },
  { key: "logical_depth", label: "logical_depth", max: 8, fmt: (v) => `${v} clauses`, hint: "Facts and obligations the parser must emit." },
  { key: "temporal_constraints", label: "temporal_constraints", max: 6, fmt: (v) => `${v}`, hint: "Qualitative SLA clauses (Allen relations)." },
  { key: "compound_density", label: "compound_density", max: 0.3, fmt: (v) => `${(v * 100).toFixed(1)} %`, hint: "Share of tokens that are decomposable German compounds." },
];

function meter(label, fraction, value, hint, cls = "") {
  return h("div", { class: "meter", title: hint },
    h("span", { class: "meter__label mono" }, label),
    h("span", { class: "meter__track", role: "meter", "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(Math.round(fraction * 100)), "aria-label": label },
      h("span", { class: `meter__fill ${cls}`, style: { width: `${Math.max(2, Math.min(1, fraction) * 100)}%` } })),
    h("span", { class: "meter__value mono" }, value));
}

const VOLUME_STEPS = 300;
function volumeAt(v) {
  const raw = 10 ** (3 + (3 * v) / VOLUME_STEPS);
  const mag = 10 ** Math.floor(Math.log10(raw));
  return Math.round(raw / (mag / 10)) * (mag / 10);
}

function routerPanel(result) {
  const a = result.audit;
  const features = a.extraction ? a.extraction.complexity : null;
  const box = h("section", { class: "router", id: "router-section", "aria-labelledby": "router-title" });
  box.append(h("h3", { class: "subhead", id: "router-title" }, "RL router: features → Q-values → tier"));
  if (!features || !a.routing) { box.append(empty("No routing decision on this run.")); return box; }
  box.append(h("div", { class: "meters" }, FEATURES.map((f) =>
    meter(f.label, features[f.key] / f.max, f.fmt(features[f.key]), f.hint))));

  const q = Object.entries(a.routing.action_values || {});
  if (q.length) {
    const vals = q.map(([, v]) => v);
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    box.append(h("p", { class: "router__caption" }, `Learned action values (${a.routing.policy}); the argmax tier wins:`));
    box.append(h("div", { class: "meters" }, q.map(([tier, v]) =>
      meter(tier, hi === lo ? 1 : 0.12 + 0.88 * ((v - lo) / (hi - lo)), v.toFixed(3), `Q(s, ${tier})`, tier === a.routing.tier ? "meter__fill--win" : "meter__fill--muted"))));
  }

  const cost = a.cost;
  if (cost && cost.frontier_only_llm_usd > 0) {
    const slider = h("input", { type: "range", min: "0", max: String(VOLUME_STEPS), value: String(VOLUME_STEPS / 3), step: "1",
      id: "volume", "aria-describedby": "volume-out" });
    const vol = h("output", { class: "calc__volume mono", for: "volume", id: "volume-out" });
    const frontier = h("span", { class: "calc__num mono" });
    const routed = h("span", { class: "calc__num mono" });
    const saved = h("span", { class: "calc__num calc__num--good mono" });
    const barF = h("span", { class: "calc__bar calc__bar--frontier" });
    const barR = h("span", { class: "calc__bar calc__bar--routed" });
    const update = () => {
      const v = volumeAt(Number(slider.value));
      const f = cost.frontier_only_llm_usd * v;
      const r = cost.llm_usd * v;
      vol.textContent = `${compact(v)} requests / month`;
      slider.setAttribute("aria-valuetext", `${v.toLocaleString("en-US")} requests per month`);
      frontier.textContent = money(f);
      routed.textContent = money(r);
      saved.textContent = `${money(f - r)} (${(100 * (1 - r / f)).toFixed(1)} %)`;
      barR.style.width = `${Math.max(1.5, (100 * r) / f)}%`;
    };
    slider.addEventListener("input", update);
    box.append(h("div", { class: "calc" },
      h("div", { class: "calc__head" },
        h("label", { for: "volume", class: "calc__title" }, "Monthly scale calculator"),
        vol),
      slider,
      h("div", { class: "calc__scale mono", "aria-hidden": "true" }, h("span", {}, "1k"), h("span", {}, "10k"), h("span", {}, "100k"), h("span", {}, "1M")),
      h("div", { class: "calc__rows" },
        h("div", { class: "calc__row" }, h("span", {}, "Frontier-only LLM"), h("span", { class: "calc__track" }, barF), frontier),
        h("div", { class: "calc__row" }, h("span", {}, `RL-routed (${a.routing.tier})`), h("span", { class: "calc__track" }, barR), routed),
        h("div", { class: "calc__row calc__row--total" }, h("span", {}, "Estimated monthly savings"), h("span", {}), saved)),
      h("p", { class: "calc__note" }, `Simulated from the router's per-token cost model at this request's size (${cost.tokens_in} in / ${cost.tokens_out} out tokens). Not a price quote.`)));
    update();
  }
  return box;
}

function compoundCard(c, indexTerms) {
  const indexed = (part) => indexTerms.some((t) => t.startsWith(part.slice(0, 5)) || part.startsWith(t));
  return h("div", { class: "compound", tabindex: "0",
    title: `Naive BM25 sees "${c.token}" as one opaque token: a policy saying "${c.parts.join(" ")}" would never match it. Decompounding adds each part as its own index term.` },
    h("span", { class: "compound__word mono" }, c.token),
    h("span", { class: "compound__eq", "aria-hidden": "true" }, "="),
    h("span", { class: "compound__parts" }, c.parts.map((p, i) => [
      i ? h("span", { class: "compound__plus", "aria-hidden": "true" }, "+") : null,
      h("span", { class: `compound__part ${indexed(p) ? "is-indexed" : ""}` }, p)])));
}

function renderRetrieval(result) {
  const a = result.audit;
  const tp = result.tokenization_preview;
  const panel = clear($("panel-retrieval"));
  setCount("retrieval", String(a.retrieval.length));

  const left = h("div", {});
  left.append(subhead(`German decompounding (${tp.compounds.length})`));
  if (tp.compounds.length) {
    left.append(h("div", { class: "compound-list" }, tp.compounds.map((c) => compoundCard(c, tp.index_terms))));
    left.append(h("p", { class: "why" },
      h("strong", {}, "Why it matters: "),
      "BM25 matches whole tokens. ", h("code", {}, tp.compounds[0].token), " never equals ",
      h("code", {}, tp.compounds[0].parts.join(" ")), ", so a naive index misses the policy. The splits become extra index terms."));
  } else {
    left.append(empty("No decomposable German compounds in this request."));
  }
  left.append(h("p", { class: "muted small" },
    `Compound density ${(tp.compound_density * 100).toFixed(1)} % · ${tp.raw_tokens.length} surface tokens → ${tp.index_terms.length} index terms`));
  left.append(h("details", { class: "fold" }, h("summary", {}, "Index terms (folded, stop-word filtered, stemmed)"),
    h("div", { class: "terms" }, tp.index_terms.map((t) => h("span", { class: "term" }, t)))));
  left.append(routerPanel(result));

  const right = h("div", {}, subhead("Hybrid retrieval (BM25 + dense, reciprocal-rank fusion)"));
  const maxScore = Math.max(...a.retrieval.map((r) => r.score), 1e-9);
  const maxRank = 24;
  const bar = (label, fraction, text, cls) => h("div", { class: "scorebar" },
    h("span", {}, label),
    h("span", { class: "scorebar__track" }, h("span", { class: `scorebar__fill ${cls}`, style: { width: `${Math.max(2, fraction * 100)}%` } })),
    h("span", { class: "mono" }, text));
  right.append(a.retrieval.length
    ? h("div", {}, a.retrieval.map((hit, i) => h("article", { class: "hit" },
      h("div", { class: "hit__head" }, h("span", { class: "hit__rank" }, `#${i + 1}`), h("span", { class: "hit__id" }, hit.doc_id), h("span", { class: "hit__title" }, hit.title)),
      bar("RRF", hit.score / maxScore, hit.score.toFixed(4), ""),
      bar("sparse", hit.sparse_rank ? 1 - (hit.sparse_rank - 1) / maxRank : 0, hit.sparse_rank ? `rank ${hit.sparse_rank}` : "–", "scorebar__fill--sparse"),
      bar("dense", hit.dense_rank ? 1 - (hit.dense_rank - 1) / maxRank : 0, hit.dense_rank ? `rank ${hit.dense_rank}` : "–", "scorebar__fill--dense"),
      result.retrieval_snippets[hit.doc_id] ? h("p", { class: "hit__snippet" }, result.retrieval_snippets[hit.doc_id]) : null)))
    : empty("No policies retrieved."));

  panel.append(h("div", { class: "grid-2" }, left, right));

  const cs = result.corpus_summary;
  const corpus = h("details", { class: "fold" },
    h("summary", {}, "Corpus statistics (Zipf / Heaps / PMI) ", h("span", { class: "muted" }, `· ${cs.documents} bilingual policies`)));
  panel.append(corpus);
  corpus.append(h("div", { class: "stat-grid" },
    fact("Tokens", cs.total_tokens.toLocaleString("en-US")),
    fact("Vocabulary", cs.vocabulary_size.toLocaleString("en-US")),
    fact("Zipf s", cs.zipf_exponent.toFixed(3)),
    fact("Zipf R²", cs.zipf_r_squared.toFixed(3)),
    fact("Heaps K", cs.heaps_k.toFixed(2)),
    fact("Heaps β", cs.heaps_beta.toFixed(3)),
    fact("Heaps R²", cs.heaps_r_squared.toFixed(3))));

  const termA = h("input", { type: "text", value: "customs", "aria-label": "First term", autocomplete: "off" });
  const termB = h("input", { type: "text", value: "declaration", "aria-label": "Second term", autocomplete: "off" });
  const out = h("div", { class: "cooc-result", "aria-live": "polite" });
  const form = h("form", { class: "cooc-form" }, termA, termB, h("button", { class: "btn btn--small", type: "submit" }, "Look up co-occurrence"));
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clear(out).append(h("span", { class: "muted" }, "Computing…"));
    try {
      const res = await api("v1/corpus-stats", { method: "POST", body: JSON.stringify({ phrase: [termA.value.trim(), termB.value.trim()] }) });
      const c = res.cooccurrence;
      clear(out).append(h("div", { class: "stat-grid" },
        fact(`docs("${c.term_a}")`, c.docs_a), fact(`docs("${c.term_b}")`, c.docs_b),
        fact("observed together", c.observed_ab), fact("independence est.", Number(c.independence_estimate_ab).toFixed(2)),
        fact("lift", Number(c.lift).toFixed(2)), fact("PMI (bits)", c.pmi === null ? "–" : Number(c.pmi).toFixed(2))));
    } catch (err) {
      clear(out).append(h("span", { class: "text-bad" }, err.message));
    }
  });
  corpus.append(h("p", { class: "muted small", style: { marginTop: ".9rem" } },
    "Live phrase co-occurrence vs. the independence assumption (POST /v1/corpus-stats):"), form, out);
}

// =========================================================================== tab 5: trace & export

/** Rebuild nesting and start offsets from the post-order tick list. */
export function waterfall(nodes) {
  const stack = [];
  let cursor = 0;
  for (const n of nodes) {
    const idx = n.node.indexOf(":");
    const type = idx > 0 ? n.node.slice(0, idx) : "Node";
    const item = { ...n, type, name: idx > 0 ? n.node.slice(idx + 1) : n.node, children: [], start: cursor };
    const leaf = type === "Action" || type === "Condition";
    if (leaf) {
      cursor += n.duration_ms;
    } else {
      const kids = [];
      let sum = 0;
      while (stack.length && sum + stack[stack.length - 1].duration_ms <= n.duration_ms * 1.002 + 0.002) {
        const kid = stack.pop();
        sum += kid.duration_ms;
        kids.unshift(kid);
      }
      item.children = kids;
      item.start = kids.length ? kids[0].start : cursor;
      cursor = Math.max(cursor, item.start + n.duration_ms);
    }
    stack.push(item);
  }
  const rows = [];
  const walk = (item, depth) => { rows.push({ ...item, depth }); item.children.forEach((c) => walk(c, depth + 1)); };
  stack.forEach((item) => walk(item, 0));
  return { rows, total: Math.max(cursor, ...rows.map((r) => r.start + r.duration_ms), 0.001) };
}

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

  panel.append(h("div", { class: "export-bar" },
    h("div", {}, h("strong", {}, "Replayable decision record"), h("span", { class: "muted mono" }, ` request_id ${a.request_id}`)),
    h("div", { class: "toolbar" },
      h("button", { class: "btn btn--small", type: "button", onclick: () => copyText(JSON.stringify(a, null, 2), "audit JSON") }, "Copy JSON"),
      h("button", { class: "btn btn--small", type: "button", onclick: () => downloadJson(a, "audit_trace.json") }, "Download audit_trace.json"),
      h("button", { class: "btn btn--small btn--primary", type: "button", onclick: () => copyText(curlCommand(a.query), "curl command") }, "Copy as curl"))));

  const { rows, total } = waterfall(a.behavior_tree);
  panel.append(subhead("Behavior-tree spans (waterfall, reconstructed from post-order ticks)"));
  const scale = h("div", { class: "wf-scale mono", "aria-hidden": "true" },
    [0, 0.25, 0.5, 0.75, 1].map((f) => h("span", { style: { left: `${f * 100}%` } }, ms(total * f))));
  panel.append(h("div", { class: "wf", role: "table", "aria-label": "Behavior-tree spans" },
    h("div", { class: "wf-row wf-row--head", role: "row" },
      h("span", { role: "columnheader" }, "Node"), h("span", { role: "columnheader" }, "Status"), h("span", { role: "columnheader", class: "wf-scale-cell" }, scale)),
    rows.map((r) => h("div", { class: "wf-row", role: "row" },
      h("span", { class: "wf-name", role: "cell", style: { paddingLeft: `${r.depth * 14}px` } },
        h("span", { class: "ntype" }, r.type.replace("Escalation", "")), h("span", { class: "mono" }, r.name)),
      h("span", { role: "cell" }, h("span", { class: `status status--${r.status}` }, r.status)),
      h("span", { class: "wf-track", role: "cell", title: `${r.node}: ${ms(r.duration_ms)}` },
        h("span", { class: `wf-bar wf-bar--${r.status}`, style: { left: `${(r.start / total) * 100}%`, width: `${Math.max(0.4, (r.duration_ms / total) * 100)}%` } }),
        h("span", { class: "wf-dur mono" }, ms(r.duration_ms)))))));

  panel.append(h("details", { class: "fold" },
    h("summary", {}, `Explanation log (${a.explanation.length} lines)`),
    h("ol", { class: "explain" }, a.explanation.map((line) => h("li", {}, line)))));
  panel.append(h("details", { class: "fold" }, h("summary", {}, "View raw AuditTrace JSON"), highlightJson(a)));
}

// =========================================================================== entry

export function renderInspector(result, ctx) {
  renderLogic(result);
  renderTemporal(result, ctx);
  renderPlan(result);
  renderRetrieval(result);
  renderTrace(result);
}
