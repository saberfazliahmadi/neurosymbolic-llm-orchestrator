// DOM, formatting and HTTP helpers shared by the console modules.
// Untrusted strings are only ever written through textContent or attributes; nothing
// in this console parses strings as markup.

const SVG_NS = "http://www.w3.org/2000/svg";

/** Create an HTML element; string/number children become text nodes (XSS-safe). */
export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  setAttrs(el, attrs);
  appendChildren(el, children);
  return el;
}

/** Create an SVG element with plain attributes. */
export function s(tag, attrs = {}, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, String(v));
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
    else if (key === "dataset" && typeof value === "object") Object.assign(el.dataset, value);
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

export const $ = (id) => document.getElementById(id);
export function clear(el) { el.replaceChildren(); return el; }

// --------------------------------------------------------------------------- formatting

export function usd(v, digits = 4) {
  return v === null || v === undefined ? "–" : `$${Number(v).toFixed(digits)}`;
}
export function money(v) {
  if (v === null || v === undefined) return "–";
  const n = Number(v);
  if (n >= 1000) return `$${Math.round(n).toLocaleString("en-US")}`;
  if (n >= 10) return `$${n.toFixed(0)}`;
  return `$${n.toFixed(2)}`;
}
export function ms(v) {
  return v === null || v === undefined ? "–" : `${Number(v).toFixed(v < 10 ? 2 : 1)} ms`;
}
export function compact(n) {
  if (n >= 1e6) return `${(n / 1e6).toFixed(n % 1e6 ? 1 : 0)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(n % 1e3 ? 1 : 0)}k`;
  return String(n);
}
export function empty(text) { return h("p", { class: "empty" }, text); }
export function subhead(text, extra = null) {
  return h("div", { class: "subhead-row" }, h("h3", { class: "subhead" }, text), extra);
}

export function reducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}
export const sleep = (t) => new Promise((resolve) => setTimeout(resolve, t));

// --------------------------------------------------------------------------- HTTP

export async function api(path, options = {}) {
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

// --------------------------------------------------------------------------- toasts, clipboard, files

export function toast(message, kind = "info") {
  const region = $("toasts");
  if (!region) return;
  const item = h("div", { class: `toast toast--${kind}`, role: "status" },
    h("span", { class: "toast__dot", "aria-hidden": "true" }), h("span", {}, message));
  region.append(item);
  while (region.children.length > 2) region.firstElementChild.remove();
  setTimeout(() => item.classList.add("is-leaving"), 3200);
  setTimeout(() => item.remove(), 3600);
}

export async function copyText(text, what) {
  try {
    await navigator.clipboard.writeText(text);
    toast(`Copied ${what}`, "ok");
    return true;
  } catch (_) {
    // Fallback for non-secure contexts: a hidden textarea and execCommand.
    const area = h("textarea", { class: "visually-hidden", "aria-hidden": "true" });
    area.value = text;
    document.body.append(area);
    area.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
    area.remove();
    toast(ok ? `Copied ${what}` : "Clipboard unavailable: use Download instead", ok ? "ok" : "warn");
    return ok;
  }
}

export function downloadJson(value, filename) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: "application/json" }));
  const link = h("a", { href: url, download: filename });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  toast(`Downloaded ${filename}`, "ok");
}

/** POSIX-shell command that reproduces POST /v1/orchestrate for ``query``. */
export function curlCommand(query) {
  const base = `${window.location.origin}${window.location.pathname.replace(/[^/]*$/, "")}`;
  const body = JSON.stringify({ query });
  const quoted = `'${body.replace(/'/g, "'\\''")}'`;
  return `curl -s -X POST '${base}v1/orchestrate' \\\n  -H 'Content-Type: application/json' \\\n  -d ${quoted}`;
}

// --------------------------------------------------------------------------- tooltip

let tooltipEl = null;

/** Show a floating tooltip near ``anchor`` (an element) with text lines. */
export function showTooltip(anchor, lines) {
  if (!tooltipEl) {
    tooltipEl = h("div", { class: "tooltip", role: "tooltip", id: "viz-tooltip" });
    document.body.append(tooltipEl);
  }
  clear(tooltipEl);
  lines.forEach((line, i) => tooltipEl.append(h("div", { class: i ? "tooltip__line" : "tooltip__title" }, line)));
  tooltipEl.hidden = false;
  const r = anchor.getBoundingClientRect();
  const tw = tooltipEl.offsetWidth;
  const th = tooltipEl.offsetHeight;
  let left = r.left + r.width / 2 - tw / 2;
  left = Math.max(8, Math.min(left, window.innerWidth - tw - 8));
  let top = r.top - th - 8;
  if (top < 64) top = r.bottom + 8;
  tooltipEl.style.left = `${left + window.scrollX}px`;
  tooltipEl.style.top = `${top + window.scrollY}px`;
}
export function hideTooltip() { if (tooltipEl) tooltipEl.hidden = true; }
