"""Render the README visuals: a console walkthrough GIF and the architecture diagram.

Usage::

    python scripts/render_readme_assets.py                 # both assets
    python scripts/render_readme_assets.py --only gif      # console walkthrough only
    python scripts/render_readme_assets.py --only diagram  # architecture diagram only

The walkthrough starts the real FastAPI app in offline deterministic mode on a free
local port, drives a headless Chrome or Edge over the DevTools protocol (a minimal
standard-library WebSocket client, no extra packages), and stitches the screenshots
into ``docs/assets/xai-console-demo.gif``. The diagram is an SVG drawn here and
rasterised by the same headless browser into ``docs/assets/architecture.png``.

Nothing is fetched from the network: the browser only talks to 127.0.0.1. Pillow is
needed for GIF stitching; install it into a local virtualenv, it is not a project
dependency.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import io
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
VIEWPORT = (1280, 760)

BROWSER_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
)
BROWSER_NAMES = ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge")


# --------------------------------------------------------------------------- helpers


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


def wait_for(predicate: Any, timeout: float, what: str, interval: float = 0.1) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with contextlib.suppress(Exception):
            value = predicate()
            if value:
                return value
        time.sleep(interval)
    raise TimeoutError(f"timed out after {timeout:.0f} s waiting for {what}")


def find_browser() -> str:
    env = os.environ.get("BROWSER_PATH")
    if env and Path(env).is_file():
        return env
    for cand in BROWSER_CANDIDATES:
        if Path(cand).is_file():
            return cand
    for name in BROWSER_NAMES:
        found = shutil.which(name)
        if found:
            return found
    raise SystemExit("No Chrome/Edge found; set BROWSER_PATH to a Chromium-based browser.")


def rmtree_retry(path: Path) -> None:
    """Remove a temp profile dir; Windows keeps files locked briefly after exit."""
    for _ in range(20):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(0.25)
    shutil.rmtree(path, ignore_errors=True)


# --------------------------------------------------------------------------- websocket


class WebSocket:
    """Minimal RFC 6455 client: text frames, client masking, fragmentation, ping/pong."""

    def __init__(self, url: str, timeout: float = 60.0) -> None:
        if not url.startswith("ws://"):
            raise ValueError(f"only ws:// URLs are supported: {url}")
        hostport, _, path = url[len("ws://") :].partition("/")
        host, _, port = hostport.partition(":")
        self.sock = socket.create_connection((host, int(port or 80)), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        request = (
            f"GET /{path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(request.encode())
        header = b""
        while b"\r\n\r\n" not in header:
            chunk = self.sock.recv(1024)
            if not chunk:
                raise ConnectionError("websocket handshake closed")
            header += chunk
        head, _, self._buf = header.partition(b"\r\n\r\n")
        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
        ).decode()
        if b" 101 " not in head.split(b"\r\n", 1)[0] or expected.encode() not in head:
            raise ConnectionError(f"websocket handshake failed: {head[:200]!r}")

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(65536, n - len(self._buf)))
            if not chunk:
                raise ConnectionError("websocket closed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        head = bytes([0x80 | opcode])
        n = len(payload)
        if n < 126:
            head += bytes([0x80 | n])
        elif n < 1 << 16:
            head += bytes([0x80 | 126]) + struct.pack("!H", n)
        else:
            head += bytes([0x80 | 127]) + struct.pack("!Q", n)
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(head + mask + masked)

    def send(self, text: str) -> None:
        self._send_frame(0x1, text.encode())

    def recv(self) -> str:
        parts: list[bytes] = []
        while True:
            b0, b1 = self._recv_exact(2)
            opcode, n = b0 & 0x0F, b1 & 0x7F
            if n == 126:
                (n,) = struct.unpack("!H", self._recv_exact(2))
            elif n == 127:
                (n,) = struct.unpack("!Q", self._recv_exact(8))
            payload = self._recv_exact(n)
            if opcode == 0x9:  # ping
                self._send_frame(0xA, payload)
                continue
            if opcode == 0x8:
                raise ConnectionError("websocket closed by peer")
            if opcode in (0x0, 0x1, 0x2):
                parts.append(payload)
                if b0 & 0x80:
                    return b"".join(parts).decode()

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._send_frame(0x8, b"")
        self.sock.close()


class CDP:
    """Synchronous DevTools-protocol session on one page target."""

    def __init__(self, ws_url: str) -> None:
        self.ws = WebSocket(ws_url)
        self._id = 0

    def call(self, method: str, **params: Any) -> dict[str, Any]:
        self._id += 1
        msg_id = self._id
        self.ws.send(json.dumps({"id": msg_id, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == msg_id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                result: dict[str, Any] = msg.get("result", {})
                return result

    def js(self, expression: str) -> Any:
        res = self.call(
            "Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS error: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def screenshot(self, clip: dict[str, float] | None = None) -> bytes:
        params: dict[str, Any] = {"format": "png"}
        if clip is not None:
            params["clip"] = {**clip, "scale": 1}
            params["captureBeyondViewport"] = True
        return base64.b64decode(self.call("Page.captureScreenshot", **params)["data"])

    def close(self) -> None:
        self.ws.close()


# --------------------------------------------------------------------------- processes


@contextlib.contextmanager
def api_server() -> Iterator[str]:
    port = free_port()
    env = {**os.environ, "LLM_PROVIDER": "deterministic", "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "orchestrator.api.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    base = f"http://127.0.0.1:{port}"
    try:

        def healthy() -> bool:
            if proc.poll() is not None:
                err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
                raise SystemExit(f"uvicorn exited early:\n{err}")
            with urllib.request.urlopen(f"{base}/health", timeout=2) as resp:
                return bool(resp.status == 200)

        wait_for(healthy, 60, "GET /health == 200", interval=0.25)
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        if proc.stderr:
            proc.stderr.close()


@contextlib.contextmanager
def headless_browser() -> Iterator[CDP]:
    exe = find_browser()
    profile = Path(tempfile.mkdtemp(prefix="readme-assets-profile-"))
    w, h = VIEWPORT
    proc = subprocess.Popen(
        [
            exe,
            "--headless=new",
            "--remote-debugging-port=0",
            f"--user-data-dir={profile}",
            f"--window-size={w},{h}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-sync",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-default-apps",
            "--hide-scrollbars",
            "--mute-audio",
            "--force-color-profile=srgb",
            "--font-render-hinting=none",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    cdp: CDP | None = None
    try:
        port_file = profile / "DevToolsActivePort"
        port = wait_for(
            lambda: port_file.read_text().splitlines()[0].strip(), 30, "DevToolsActivePort"
        )

        def page_ws() -> str | None:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                targets = json.loads(r.read())
            for t in targets:
                if t.get("type") == "page":
                    url: str = t["webSocketDebuggerUrl"]
                    return url
            return None

        cdp = CDP(wait_for(page_ws, 30, "page target"))
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call(
            "Emulation.setDeviceMetricsOverride",
            width=w,
            height=h,
            deviceScaleFactor=1,
            mobile=False,
        )
        yield cdp
    finally:
        if cdp is not None:
            with contextlib.suppress(Exception):
                cdp.call("Browser.close")
            cdp.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        rmtree_retry(profile)


def navigate(cdp: CDP, url: str) -> None:
    cdp.call("Page.navigate", url=url)
    wait_for(lambda: cdp.js("document.readyState") == "complete", 30, f"load {url}")


# --------------------------------------------------------------------------- walkthrough GIF

FREEZE_CSS = (
    "html{scroll-behavior:auto!important}"
    "*,*::before,*::after{transition:none!important;animation:none!important;"
    "caret-color:transparent!important}"
)
RESULTS_READY = (
    "!document.getElementById('results').hidden && "
    "document.getElementById('results').getAttribute('aria-busy') === 'false' && "
    "document.getElementById('run-btn').disabled === false"
)


class Console:
    """Drives the live console the way a visitor would: pick a scenario, open a tab."""

    def __init__(self, cdp: CDP, base: str) -> None:
        self.cdp = cdp
        self.scenario: str | None = None
        cdp.call(
            "Emulation.setEmulatedMedia",
            features=[
                {"name": "prefers-color-scheme", "value": "light"},
                {"name": "prefers-reduced-motion", "value": "reduce"},
            ],
        )
        navigate(cdp, base + "/")
        cdp.js(
            "localStorage.setItem('nso-theme', 'light'); localStorage.setItem('nso-mode', 'simple')"
        )
        navigate(cdp, base + "/")
        cdp.js(
            "(() => { const st = document.createElement('style');"
            f" st.textContent = {json.dumps(FREEZE_CSS)}; document.head.append(st); }})()"
        )
        wait_for(
            lambda: cdp.js("document.querySelectorAll('.scenario-card[data-id]').length") == 6,
            30,
            "scenario cards",
        )
        wait_for(
            lambda: cdp.js("document.getElementById('mode-pill').textContent") == "Offline Demo",
            30,
            "offline mode pill",
        )
        if cdp.js("document.documentElement.getAttribute('data-theme')") != "light":
            raise RuntimeError("console did not start in the light theme")
        # the console auto-runs scenario 1 on first visit
        wait_for(lambda: cdp.js(RESULTS_READY), 60, "auto-loaded first scenario")
        self.scenario = cdp.js(
            "document.querySelector('.scenario-card[aria-pressed=\"true\"]').dataset.id"
        )

    def run(self, scenario_id: str) -> None:
        if self.scenario == scenario_id:
            return
        stamp = self.cdp.js("String(Math.random())")
        self.cdp.js(f"document.getElementById('results').dataset.stamp = {json.dumps(stamp)}")
        self.cdp.js(f"document.querySelector('.scenario-card[data-id=\"{scenario_id}\"]').click()")
        wait_for(
            lambda: self.cdp.js("document.getElementById('run-btn').disabled"),
            10,
            "run to start",
            interval=0.02,
        )
        wait_for(lambda: self.cdp.js(RESULTS_READY), 60, f"results for {scenario_id}")
        time.sleep(1.2)  # let the app's own scroll-into-view finish before we reposition
        self.scenario = scenario_id

    def tab(self, name: str) -> None:
        self.cdp.js(f"document.getElementById('tab-{name}').click()")
        wait_for(
            lambda: self.cdp.js(f"!document.getElementById('panel-{name}').hidden"),
            10,
            f"tab {name}",
        )

    def mutate(self, mutation_id: str) -> None:
        """Flip the case-card toggle switch of ``mutation_id`` (apply or undo) and wait."""
        stamp = self.cdp.js("String(Math.random())")
        self.cdp.js(f"document.getElementById('results').dataset.stamp = {json.dumps(stamp)}")
        found = self.cdp.js(
            "(() => { const c = document.querySelector("
            f"'#lab-chips .switch[data-mutation=' + {json.dumps(json.dumps(mutation_id))} + ']');"
            " if (c) c.click(); return Boolean(c); })()"
        )
        if not found:
            raise RuntimeError(f"toggle switch {mutation_id!r} not found")
        wait_for(
            lambda: self.cdp.js("document.getElementById('run-btn').disabled"),
            10,
            "mutation run to start",
            interval=0.02,
        )
        wait_for(lambda: self.cdp.js(RESULTS_READY), 60, f"results for {mutation_id}")
        time.sleep(0.4)

    def mode(self, name: str) -> None:
        self.cdp.js(f"document.getElementById('mode-{name}').click()")
        wait_for(
            lambda: self.cdp.js("document.documentElement.dataset.mode") == name, 10, f"{name} view"
        )
        time.sleep(0.2)

    def click(self, selector: str) -> None:
        self.cdp.js(f"document.querySelector({json.dumps(selector)}).click()")
        time.sleep(0.2)

    def anchor_top(self, element_id: str, gap: int = 14) -> int:
        """Document y that puts ``element_id`` just under the sticky top bar."""
        value = self.cdp.js(
            "(() => { const bar = document.querySelector('.topbar').getBoundingClientRect();"
            f" const r = document.getElementById('{element_id}').getBoundingClientRect();"
            f" return Math.round(r.top + scrollY - bar.height - {gap}); }})()"
        )
        return int(value)

    def scroll(self, y: int) -> None:
        self.cdp.js(f"window.scrollTo({{top: {y}, behavior: 'instant'}})")
        self.cdp.js("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")

    def shot(self) -> Any:
        from PIL import Image

        self.cdp.js("document.activeElement && document.activeElement.blur()")
        time.sleep(0.15)
        img = Image.open(io.BytesIO(self.cdp.screenshot())).convert("RGB")
        if img.size != VIEWPORT:
            raise RuntimeError(f"unexpected screenshot size {img.size}")
        return img


def capture_walkthrough() -> list[tuple[Any, int]]:
    """Return ``(frame, duration_ms)`` pairs; the first frame doubles as the thumbnail."""
    frames: list[tuple[Any, int]] = []
    with api_server() as base, headless_browser() as cdp:
        ui = Console(cdp, base)

        # 1. Simple View: scenario 1 auto-loaded; scenario pills, the case card with its
        #    toggle switches, the live two-track flow (amber gate) and both verdicts
        ui.scroll(0)
        frames.append((ui.shot(), 3000))

        # 2. flip the "Customs form & temp log" switch ON: the gate turns green and the
        #    verdict flips live
        ui.mutate("attach-evidence")
        cdp.js("document.getElementById('toasts').replaceChildren()")
        ui.scroll(0)
        frames.append((ui.shot(), 3000))
        ui.mutate("attach-evidence")  # switch back OFF
        cdp.js("document.getElementById('toasts').replaceChildren()")

        # 3. Engineer View: the six-step trace and plain obligations above the proofs
        ui.mode("engineer")
        ui.tab("logic")
        ui.scroll(ui.anchor_top("pipeline"))
        frames.append((ui.shot(), 2200))

        # 4. the formal Horn proof tree with the substitution inspector
        ui.cdp.js(
            "(() => { const f = document.querySelector('#panel-logic details.fold--primary');"
            " f.open = true; document.querySelector('#panel-logic .node')"
            ".dispatchEvent(new PointerEvent('pointerenter')); })()"
        )
        ui.scroll(ui.anchor_top("inspector"))
        frames.append((ui.shot(), 2400))

        # 5. time conflict: the auto-opened Allen timeline pinpoints the overlap
        ui.run("de-temporal-sla-conflict")
        ui.scroll(ui.anchor_top("inspector"))
        frames.append((ui.shot(), 2200))

        # 6. parallel reroute: POP DAG after the parallel-execution simulation
        ui.run("de-parallel-reroute")
        ui.tab("plan")
        ui.click(".sim .btn")
        ui.scroll(ui.anchor_top("inspector"))
        frames.append((ui.shot(), 2400))

        # 7. behavior-tree waterfall and developer export, then loop back to frame 0
        ui.tab("trace")
        ui.scroll(ui.anchor_top("inspector"))
        frames.append((ui.shot(), 2000))
    return frames


def write_gif(frames: list[tuple[Any, int]], path: Path) -> None:
    from PIL import Image

    quantized = [
        img.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        for img, _ in frames
    ]
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=[d for _, d in frames],
        loop=0,
        optimize=True,
        disposal=1,
    )


# --------------------------------------------------------------------------- architecture diagram

DIAGRAM_SIZE = (1320, 640)
FONT = "'Segoe UI', system-ui, -apple-system, 'Helvetica Neue', Helvetica, Arial, sans-serif"
INK, MUTED, LINE = "#0F172A", "#475569", "#94A3B8"
THEMES = {
    # role: (fill, stroke, accent)
    "io": ("#F8FAFC", "#CBD5E1", "#334155"),
    "neural": ("#EFF6FF", "#93C5FD", "#1D4ED8"),
    "symbolic": ("#F5F3FF", "#C4B5FD", "#6D28D9"),
    "gate": ("#FFFBEB", "#FCD34D", "#B45309"),
    "yes": ("#ECFDF5", "#6EE7B7", "#047857"),
    "no": ("#FFF1F2", "#FDA4AF", "#BE123C"),
}
ICONS = {
    # 24x24 stroke icons, drawn inline (no fonts, no bitmaps)
    "doc": "M7 3h7l4 4v14H7z M14 3v4h4 M10 12h5 M10 16h5",
    "search": "M10.5 4a6.5 6.5 0 1 1 0 13a6.5 6.5 0 0 1 0-13z M15.5 15.5L20 20",
    "route": "M6 20V8 M6 8a2 2 0 1 0 0-4a2 2 0 0 0 0 4z M6 12h8a4 4 0 0 0 4-4V5 "
    "M15 7l3-3l3 3 M18 20a2 2 0 1 0 0-4a2 2 0 0 0 0 4z",
    "braces": "M8 4c-2 0-3 1-3 3v2c0 1.5-1 3-2 3c1 0 2 1.5 2 3v2c0 2 1 3 3 3 "
    "M16 4c2 0 3 1 3 3v2c0 1.5 1 3 2 3c-1 0-2 1.5-2 3v2c0 2-1 3-3 3",
    "tree": "M12 4v5 M12 9H6v4 M12 9h6v4 M6 13v0 M4 13h4v4H4z M16 13h4v4h-4z M10 2h4v4h-4z",
    "clock": "M12 3a9 9 0 1 1 0 18a9 9 0 0 1 0-18z M12 7v5l3 3",
    "plan": "M4 6h5 M4 12h9 M4 18h7 M15 6h5 M17 12h3 M13 18h7 M9 6l6 6 M13 12l-2 6",
    "check": "M12 3l8 3v6c0 5-3.5 8-8 9c-4.5-1-8-4-8-9V6z M8.5 12l2.5 2.5l4.5-5",
    "play": "M7 4v16l13-8z",
    "user": "M12 4a4 4 0 1 1 0 8a4 4 0 0 1 0-8z M4 21c1-4.5 4.5-7 8-7s7 2.5 8 7",
}


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_box(
    box_id: str,
    x: float,
    y: float,
    w: float,
    h: float,
    role: str,
    icon: str,
    title: list[str],
    lines: list[str],
    center: bool = False,
) -> str:
    fill, stroke, accent = THEMES[role]
    out = [
        f'<g class="box" id="{box_id}">',
        f'<rect class="frame" x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1.5" filter="url(#shadow)"/>',
        f'<rect x="{x}" y="{y + 12}" width="4" height="{h - 24}" rx="2" fill="{accent}"/>',
    ]
    title_h, line_h = 21, 19
    block = len(title) * title_h + (6 if lines else 0) + len(lines) * line_h
    top = y + (h - block) / 2 + 15
    icon_y = top - 15
    out.append(
        f'<g transform="translate({x + 16},{icon_y}) scale(0.92)" fill="none" stroke="{accent}" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f'<path d="{ICONS[icon]}"/></g>'
    )
    tx = x + 48
    anchor = "start"
    if center:
        tx, anchor = x + w / 2 + 14, "middle"
    for i, t in enumerate(title):
        out.append(
            f'<text x="{tx}" y="{top + i * title_h}" font-size="16.5" font-weight="700" '
            f'fill="{INK}" text-anchor="{anchor}">{_esc(t)}</text>'
        )
    base = top + len(title) * title_h + 6
    for i, t in enumerate(lines):
        out.append(
            f'<text x="{tx}" y="{base + i * line_h}" font-size="14" fill="{MUTED}" '
            f'text-anchor="{anchor}">{_esc(t)}</text>'
        )
    out.append("</g>")
    return "\n".join(out)


def arrow(
    points: list[tuple[float, float]],
    color: str = LINE,
    label: str = "",
    label_at: tuple[float, float] | None = None,
    label_role: str | None = None,
    dashed: bool = False,
    head: bool = True,
) -> str:
    d = "M" + " L".join(f"{px},{py}" for px, py in points)
    marker = {LINE: "arrow", "#047857": "arrow-yes", "#BE123C": "arrow-no"}[color]
    dash = ' stroke-dasharray="5 5"' if dashed else ""
    tip = f' marker-end="url(#{marker})"' if head else ""
    out = [
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"{dash} '
        f'stroke-linejoin="round"{tip}/>'
    ]
    if label and label_at and label_role:
        fill, stroke, accent = THEMES[label_role]
        lx, ly = label_at
        wid = 9 + 7.6 * len(label)
        out.append(
            f'<g class="label"><rect class="frame" x="{lx - wid / 2}" y="{ly - 12}" width="{wid}" '
            f'height="24" rx="12" fill="{fill}" stroke="{stroke}"/>'
            f'<text x="{lx}" y="{ly + 4.5}" font-size="13" font-weight="700" fill="{accent}" '
            f'text-anchor="middle">{_esc(label)}</text></g>'
        )
    return "\n".join(out)


def stage_label(x: float, w: float, num: str, text: str) -> str:
    cx = x + w / 2
    badge = ""
    if num:
        badge = (
            f'<circle cx="{cx - 8.4 * len(text) / 2 - 18}" cy="58" r="10" fill="{INK}"/>'
            f'<text x="{cx - 8.4 * len(text) / 2 - 18}" y="62.5" font-size="12" font-weight="700" '
            f'fill="#FFFFFF" text-anchor="middle">{num}</text>'
        )
    return (
        f'<g class="stage">{badge}<text x="{cx}" y="63" font-size="12.5" font-weight="700" '
        f'letter-spacing="1.1" fill="{MUTED}" text-anchor="middle">{_esc(text)}</text></g>'
    )


def architecture_svg() -> str:
    w, h = DIAGRAM_SIZE
    parts: list[str] = []
    add = parts.append

    # column geometry
    c_in, c1, c2, c3 = (26, 136), (190, 214), (440, 192), (668, 208)
    gate_cx, gate_cy = 960, 300
    c_out = (1052, 218)
    mid = 300  # main-pipeline centre line

    add(stage_label(c_in[0], c_in[1], "", "INPUT"))
    add(stage_label(c1[0], c1[1], "1", "RETRIEVE & ROUTE"))
    add(stage_label(c2[0], c2[1], "2", "EXTRACT"))
    add(stage_label(c3[0], c3[1], "3", "VERIFY (SYMBOLIC)"))
    add(stage_label(gate_cx - 60, 120, "", "DECIDE"))
    add(stage_label(c_out[0], c_out[1], "4", "PLAN & ACT"))

    add(
        svg_box(
            "input",
            c_in[0],
            mid - 60,
            c_in[1],
            120,
            "io",
            "doc",
            ["DE / EN", "Logistics", "Request"],
            [],
        )
    )
    add(
        svg_box(
            "retrieval",
            c1[0],
            96,
            c1[1],
            160,
            "symbolic",
            "search",
            ["Hybrid Retrieval"],
            ["BM25 + Bigrams", "Concept-Hash Dense", "DE Decompounding", "→ RRF Fusion"],
        )
    )
    add(
        svg_box(
            "router",
            c1[0],
            344,
            c1[1],
            120,
            "neural",
            "route",
            ["RL Tier Router"],
            ["Q-Learning / PPO", "cheapest capable tier"],
        )
    )
    add(
        svg_box(
            "extract",
            c2[0],
            mid - 92,
            c2[1],
            184,
            "neural",
            "braces",
            ["LLM Semantic", "Frame Extraction"],
            ["Pydantic v2 schema", "Retry & Tier", "Escalation"],
        )
    )
    add(
        svg_box(
            "horn",
            c3[0],
            120,
            c3[1],
            140,
            "symbolic",
            "tree",
            ["Horn / Datalog KB"],
            ["Forward + Tabled", "Backward Chaining", "→ Proof Trees"],
        )
    )
    add(
        svg_box(
            "allen",
            c3[0],
            340,
            c3[1],
            140,
            "symbolic",
            "clock",
            ["Allen Interval", "Network"],
            ["PC-2 + Provenance", "Backtracking Refinement"],
        )
    )

    # decision diamond
    r = 70
    add(
        f'<g class="box" id="gate"><path class="frame" d="M{gate_cx},{gate_cy - r} L{gate_cx + r},{gate_cy} '
        f'L{gate_cx},{gate_cy + r} L{gate_cx - r},{gate_cy} Z" fill="{THEMES["gate"][0]}" '
        f'stroke="{THEMES["gate"][1]}" stroke-width="1.5" filter="url(#shadow)"/>'
        f'<text x="{gate_cx}" y="{gate_cy - 9}" font-size="14" font-weight="700" fill="{INK}" '
        f'text-anchor="middle">Compliant &amp;</text>'
        f'<text x="{gate_cx}" y="{gate_cy + 9}" font-size="14" font-weight="700" fill="{INK}" '
        f'text-anchor="middle">Temporally</text>'
        f'<text x="{gate_cx}" y="{gate_cy + 27}" font-size="14" font-weight="700" fill="{INK}" '
        f'text-anchor="middle">Consistent?</text></g>'
    )

    # yes track (top right)
    add(
        svg_box(
            "plan",
            c_out[0],
            80,
            c_out[1],
            136,
            "yes",
            "plan",
            ["Planning"],
            ["HTN → A* Optimal", "Bindings → POP", "Parallel DAG /", "AND-OR Contingency"],
        )
    )
    add(
        svg_box(
            "linear",
            c_out[0],
            244,
            c_out[1],
            64,
            "gate",
            "check",
            ["All Linearizations", "Valid?"],
            [],
        )
    )
    add(
        svg_box(
            "execute",
            c_out[0],
            334,
            c_out[1],
            96,
            "yes",
            "play",
            ["Guarded Tool", "Execution"],
            ["+ JSON Audit Trace"],
        )
    )
    # no track (bottom right)
    add(
        svg_box(
            "hitl",
            c_out[0],
            484,
            c_out[1],
            104,
            "no",
            "user",
            ["Human-in-the-Loop", "Escalation"],
            ["(RUNNING)"],
        )
    )

    # main-pipeline arrows
    add(arrow([(c_in[0] + c_in[1], mid), (c1[0] - 14, mid), (c1[0] - 14, 176), (c1[0] - 4, 176)]))
    add(arrow([(c1[0] + c1[1] / 2, 256), (c1[0] + c1[1] / 2, 340)]))
    add(arrow([(c1[0] + c1[1], 404), (422, 404), (422, mid), (c2[0] - 4, mid)]))
    add(arrow([(c2[0] + c2[1], mid - 40), (650, mid - 40), (650, 190), (c3[0] - 4, 190)]))
    add(arrow([(c2[0] + c2[1], mid + 40), (650, mid + 40), (650, 410), (c3[0] - 4, 410)]))
    add(arrow([(c3[0] + c3[1], 190), (gate_cx - 30, 190), (gate_cx - 30, gate_cy - r + 28)]))
    add(arrow([(c3[0] + c3[1], 410), (gate_cx - 30, 410), (gate_cx - 30, gate_cy + r - 28)]))

    # decision branches
    yes, no = THEMES["yes"][2], THEMES["no"][2]
    add(
        arrow(
            [(gate_cx, gate_cy - r), (gate_cx, 150), (c_out[0] - 4, 150)],
            color=yes,
            label="Yes",
            label_at=(gate_cx, 186),
            label_role="yes",
        )
    )
    add(
        arrow(
            [(gate_cx, gate_cy + r), (gate_cx, 536), (c_out[0] - 4, 536)],
            color=no,
            label="No",
            label_at=(gate_cx, 420),
            label_role="no",
        )
    )
    add(arrow([(c_out[0] + c_out[1] / 2, 216), (c_out[0] + c_out[1] / 2, 240)], color=yes))
    add(
        arrow(
            [(c_out[0] + c_out[1] / 2, 308), (c_out[0] + c_out[1] / 2, 330)],
            color=yes,
            label="Yes",
            label_at=(c_out[0] + c_out[1] / 2 + 40, 319),
            label_role="yes",
        )
    )
    # failure fallbacks to HITL, along the right edge
    rx = c_out[0] + c_out[1] + 14
    add(
        arrow(
            [(c_out[0] + c_out[1], 274), (rx, 274), (rx, 520), (c_out[0] + c_out[1] + 4, 520)],
            color=no,
            dashed=True,
        )
    )
    add(arrow([(c_out[0] + c_out[1], 400), (rx, 400)], color=no, dashed=True, head=False))
    add(
        f'<text x="{rx + 7}" y="462" font-size="12.5" font-weight="700" fill="{no}" '
        f'transform="rotate(90 {rx + 7} 462)" text-anchor="middle">fails → escalate</text>'
    )

    # legend
    lg_y = 604
    legend = [
        ("neural", "Learned / LLM"),
        ("symbolic", "Deterministic symbolic"),
        ("yes", "Verified path"),
        ("no", "Escalation path"),
    ]
    lx = 30.0
    for role, text in legend:
        fill, stroke, _ = THEMES[role]
        add(
            f'<rect x="{lx}" y="{lg_y - 11}" width="22" height="14" rx="4" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="1.5"/>'
        )
        add(f'<text x="{lx + 30}" y="{lg_y + 0.5}" font-size="13" fill="{MUTED}">{text}</text>')
        lx += 44 + 7.0 * len(text) + 18
    add(
        f'<text x="{w - 30}" y="{lg_y + 0.5}" font-size="13" fill="{MUTED}" text-anchor="end">'
        "Every request returns a JSON audit trace: proofs, temporal network, plan DAG, "
        "routing, cost</text>"
    )

    defs = f"""
<defs>
  <pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse">
    <circle cx="2" cy="2" r="1.1" fill="#E2E8F0"/>
  </pattern>
  <filter id="shadow" x="-10%" y="-10%" width="120%" height="130%">
    <feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#0F172A" flood-opacity="0.08"/>
  </filter>
  <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" markerHeight="8"
    orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{LINE}"/></marker>
  <marker id="arrow-yes" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" markerHeight="8"
    orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#047857"/></marker>
  <marker id="arrow-no" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" markerHeight="8"
    orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#BE123C"/></marker>
</defs>"""
    canvas = (
        f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="16" fill="#FFFFFF" '
        f'stroke="#E2E8F0" stroke-width="2"/>'
        f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="16" fill="url(#dots)"/>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="{FONT}">{defs}{canvas}\n' + "\n".join(parts) + "</svg>"
    )


LAYOUT_CHECK = """
(() => {
  const problems = [];
  const boxes = [...document.querySelectorAll('g.box, g.label')];
  for (const g of boxes) {
    const frame = g.querySelector('.frame').getBBox();
    for (const t of g.querySelectorAll('text')) {
      const b = t.getBBox();
      if (b.x < frame.x + 2 || b.y < frame.y + 1 || b.x + b.width > frame.x + frame.width - 2
          || b.y + b.height > frame.y + frame.height - 1) {
        problems.push(`${g.id || 'label'}: "${t.textContent}" overflows its frame`);
      }
    }
  }
  const frames = [...document.querySelectorAll('g.box > .frame')].map(f => [f.parentNode.id, f.getBBox()]);
  for (let i = 0; i < frames.length; i++) for (let j = i + 1; j < frames.length; j++) {
    const [a, A] = frames[i], [b, B] = frames[j];
    if (A.x < B.x + B.width && B.x < A.x + A.width && A.y < B.y + B.height && B.y < A.y + A.height)
      problems.push(`${a} overlaps ${b}`);
  }
  const texts = [...document.querySelectorAll('text')].map(t => [t.textContent, t.getBBox()]);
  for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) {
    const [a, A] = texts[i], [b, B] = texts[j];
    if (A.x < B.x + B.width - 1 && B.x < A.x + A.width - 1 && A.y < B.y + B.height - 2
        && B.y < A.y + A.height - 2) problems.push(`text "${a}" collides with "${b}"`);
  }
  return problems;
})()
"""


def render_diagram(path: Path, scale: float = 1.0) -> list[str]:
    w, h = DIAGRAM_SIZE
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
        "html,body{margin:0;background:transparent}svg{display:block}</style></head><body>"
        + architecture_svg()
        + "</body></html>"
    )
    with tempfile.TemporaryDirectory(prefix="readme-diagram-") as tmp:
        page = Path(tmp) / "architecture.html"
        page.write_text(html, encoding="utf-8")
        with headless_browser() as cdp:
            cdp.call(
                "Emulation.setDeviceMetricsOverride",
                width=w,
                height=h,
                deviceScaleFactor=scale,
                mobile=False,
            )
            cdp.call(
                "Emulation.setDefaultBackgroundColorOverride",
                color={"r": 0, "g": 0, "b": 0, "a": 0},
            )
            navigate(cdp, page.as_uri())
            problems: list[str] = cdp.js(LAYOUT_CHECK)
            path.write_bytes(cdp.screenshot({"x": 0, "y": 0, "width": w, "height": h}))
    return problems


# --------------------------------------------------------------------------- main


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["gif", "diagram"], default=None)
    parser.add_argument("--out-dir", type=Path, default=ASSETS)
    parser.add_argument(
        "--frames-dir", type=Path, default=None, help="also save each GIF frame as PNG"
    )
    args = parser.parse_args()
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    if args.only in (None, "diagram"):
        target = out / "architecture.png"
        problems = render_diagram(target)
        for p in problems:
            print("layout:", p)
        if problems:
            raise SystemExit(f"{len(problems)} layout problem(s) in the architecture diagram")
        print(f"wrote {target} ({target.stat().st_size / 1024:.0f} KiB)")

    if args.only in (None, "gif"):
        frames = capture_walkthrough()
        if args.frames_dir:
            args.frames_dir.mkdir(parents=True, exist_ok=True)
            for i, (img, _) in enumerate(frames):
                img.save(args.frames_dir / f"frame_{i:02d}.png")
        target = out / "xai-console-demo.gif"
        write_gif(frames, target)
        total = sum(d for _, d in frames) / 1000
        size_mb = target.stat().st_size / 1e6
        print(f"wrote {target}: {len(frames)} frames, {total:.2f} s loop, {size_mb:.2f} MB")
        if size_mb >= 2.5:
            raise SystemExit("GIF exceeds the 2.5 MB budget")


if __name__ == "__main__":
    main()
