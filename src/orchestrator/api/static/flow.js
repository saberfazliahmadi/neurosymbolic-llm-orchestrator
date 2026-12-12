// Live dual-track flow: the same request on two tracks, Standard AI vs. the safety check.
// Pure presentation of the /v1/demo/compare payload. Drawn in real pixels (the viewBox
// equals the box size) so labels stay readable on phones; redrawn on resize.

import { clear, s } from "./dom.js";

const last = { result: null, key: null };

/** Plain outcome of the pure-LLM baseline: { text, short, cls }. */
export function baselineOutcome(b) {
  const kinds = new Set(b.failures.map((f) => f.kind));
  if (b.verdict === "answer_directly") {
    return kinds.has("grounding")
      ? { text: "✕ Answers from memory", short: "✕ No sources", cls: "bad" }
      : { text: "✓ Answers", short: "✓ Answers", cls: "neutral" };
  }
  if (b.agrees_with_verifier) return { text: "≈ Right, but no proof", short: "≈ No proof", cls: "neutral" };
  if (b.verdict === "escalate") return { text: "✕ False alarm", short: "✕ False alarm", cls: "bad" };
  if (kinds.has("compliance")) return { text: "✕ Ships anyway", short: "✕ Ships", cls: "bad" };
  if (kinds.has("temporal")) return { text: "✕ Misses conflict", short: "✕ Conflict", cls: "bad" };
  if (kinds.has("contingency")) return { text: "✕ Guesses blindly", short: "✕ Guesses", cls: "bad" };
  if (kinds.has("ordering")) return { text: "✕ Wrong order", short: "✕ Order", cls: "bad" };
  return { text: "✕ Runs unchecked", short: "✕ Unchecked", cls: "bad" };
}

/** Plain outcome of the orchestrator: { text, short, cls, parallel }. */
export function safetyOutcome(audit) {
  const isQuestion = audit.extraction && audit.extraction.intent === "question";
  const parallel = Boolean(audit.plan && audit.plan.stages && audit.plan.stages.some((st) => st.length > 1));
  if (audit.outcome === "escalated_to_human") return { text: "✋ Held for human", short: "✋ Held", cls: "warn", parallel: false };
  if (audit.outcome === "executed") {
    return isQuestion
      ? { text: "✓ Cited answer", short: "✓ Cited", cls: "ok", parallel: false }
      : { text: parallel ? "✓ Runs safely, in parallel" : "✓ Runs safely", short: "✓ Safe", cls: "ok", parallel };
  }
  return { text: "✕ Rejected", short: "✕ Rejected", cls: "bad", parallel: false };
}

function node(x, cy, w, hgt, label, cls, extra = []) {
  return s("g", { class: `flow-node ${cls}` },
    s("rect", { x, y: cy - hgt / 2, width: w, height: hgt, rx: 9 }),
    s("text", { x: x + w / 2, y: cy + 1, "text-anchor": "middle", "dominant-baseline": "middle" }, label),
    extra);
}

function arrow(x1, x2, cy) {
  return s("g", { class: "flow-arrow" },
    s("line", { x1, y1: cy, x2: x2 - 7, y2: cy }),
    s("polygon", { points: `${x2},${cy} ${x2 - 8},${cy - 4.5} ${x2 - 8},${cy + 4.5}` }));
}

/** Three short lanes inside the outcome node: steps that ran side by side. */
function lanes(xRight, cy) {
  return s("g", { class: "flow-lanes", "aria-hidden": "true" },
    [-6, 0, 6].map((dy) => s("line", { x1: xRight - 24, y1: cy + dy, x2: xRight - 10, y2: cy + dy })));
}

function draw(box, result) {
  const W = Math.max(300, Math.round(box.clientWidth));
  const wide = W >= 640;
  const base = baselineOutcome(result.baseline);
  const safe = safetyOutcome(result.audit);
  const key = `${base.text}|${safe.text}`;
  const changed = last.key !== null && last.key !== key;
  last.key = key;

  const LW = wide ? 196 : 0;
  const G = wide ? 46 : 22;
  const nh = wide ? 32 : 30;
  const rows = wide ? [22, 68] : [40, 108];
  const H = wide ? 90 : 132;
  const avail = W - LW - 4;
  const nw = (avail - 2 * G) / 3;
  const xs = [LW, LW + nw + G, LW + 2 * (nw + G)];

  const tracks = [
    {
      label: "Standard AI", sub: "no check", cls: "flow-track--llm",
      nodes: [["📦 Request", "flow-node--start"], [wide ? "🤖 AI guesses" : "🤖 Guesses", "flow-node--mid"], [wide ? base.text : base.short, `flow-node--end flow-node--${base.cls}`]],
      stopAt: 2,
    },
    {
      label: "With safety check", sub: "this app", cls: "flow-track--ns",
      nodes: [["📦 Request", "flow-node--start"], [wide ? "🛡️ Rule & time check" : "🛡️ Checks", `flow-node--gate flow-node--gate-${safe.cls}`], [wide ? safe.text : safe.short, `flow-node--end flow-node--${safe.cls}`]],
      stopAt: safe.cls === "ok" ? 2 : 1,
    },
  ];

  const svg = s("svg", {
    class: `flow-svg${changed ? " is-changed" : ""}`, width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `Standard AI without a check: ${base.text.slice(2)}. With the safety check: ${safe.text.slice(2)}.`,
  });
  tracks.forEach((tr, ti) => {
    const cy = rows[ti];
    const g = s("g", { class: `flow-track ${tr.cls}` });
    if (wide) {
      g.append(s("text", { class: "flow-label", x: 0, y: cy - 4 }, tr.label),
        s("text", { class: "flow-sublabel", x: 0, y: cy + 12 }, tr.sub));
    } else {
      g.append(s("text", { class: "flow-label", x: 0, y: cy - nh / 2 - 8 }, `${tr.label} · ${tr.sub}`));
    }
    tr.nodes.forEach(([label, cls], i) => {
      const extra = i === 2 && ti === 1 && safe.parallel && wide ? lanes(xs[2] + nw, cy) : [];
      g.append(node(xs[i], cy, nw, nh, label, cls, extra));
      if (i < 2) g.append(arrow(xs[i] + nw + 3, xs[i + 1] - 3, cy));
    });
    // the request dot travels to the node where this track stops
    const startX = xs[0] + nw - 2;
    const dist = Math.max(0, xs[tr.stopAt] - 6 - startX);
    g.append(s("circle", { class: "flow-dot", cx: startX, cy, r: 5, style: `--dist: ${dist}px` }));
    svg.append(g);
  });
  clear(box).append(svg);
}

/** Render (or re-render) the flow for a CompareResponse. */
export function renderFlow(box, result) {
  last.result = result;
  draw(box, result);
  if (!box.dataset.observed && "ResizeObserver" in window) {
    box.dataset.observed = "1";
    let width = box.clientWidth;
    let frame = 0;
    new ResizeObserver(() => {
      // redraw on the next frame, outside the observer callback, so the new SVG
      // height never re-enters the same resize loop
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        if (Math.abs(box.clientWidth - width) < 2 || !last.result) return;
        width = box.clientWidth;
        last.key = null;
        draw(box, last.result);
      });
    }).observe(box);
  }
}
