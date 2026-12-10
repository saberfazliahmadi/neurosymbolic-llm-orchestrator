"""Render the animated architecture infographic (GIF, MP4 and PNG keyframe).

The graphic contrasts a pure-LLM pipeline with the neuro-symbolic orchestrator and
animates the data flow through both. Every frame is drawn at 2x (2160 x 2160) and
downsampled with LANCZOS to 1080 x 1080, so shapes and text stay sharp.

Usage::

    pip install pillow "imageio[ffmpeg]"      # tooling only, not a runtime dependency
    python scripts/generate_linkedin_infographic.py
    python scripts/generate_linkedin_infographic.py --inspect-dir /tmp/frames

Outputs (default ``docs/assets/``):

* ``neurosymbolic_flow.gif``          1080 x 1080, 20 fps, one seamless loop
* ``neurosymbolic_flow.mp4``          1080 x 1080, 30 fps, H.264 yuv420p, two loops
* ``neurosymbolic_flow_preview.png``  peak-activity keyframe
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

# --------------------------------------------------------------------------- canvas

SIZE = 1080
SS = 2  # supersampling factor
LOOP_SECONDS = 6.5
PREVIEW_T = 0.585  # both guarded branches active

Point = tuple[float, float]
Box = tuple[float, float, float, float]
RGB = tuple[int, int, int]
FontT = ImageFont.FreeTypeFont | ImageFont.ImageFont


def hex_rgb(value: str) -> RGB:
    value = value.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


BG = hex_rgb("#F8FAFC")
CARD = hex_rgb("#FFFFFF")
CARD_BORDER = hex_rgb("#CBD5E1")
TEXT = hex_rgb("#0F172A")
TEXT_2 = hex_rgb("#475569")
DARK = hex_rgb("#0F172A")
DARK_PILL = hex_rgb("#1E293B")
DARK_PILL_BORDER = hex_rgb("#334155")
WHITE = hex_rgb("#FFFFFF")


@dataclass(frozen=True)
class Accent:
    """One semantic colour family."""

    main: RGB
    tint: RGB
    border: RGB


ROSE = Accent(hex_rgb("#E11D48"), hex_rgb("#FFF1F2"), hex_rgb("#FDA4AF"))
EMERALD = Accent(hex_rgb("#059669"), hex_rgb("#ECFDF5"), hex_rgb("#6EE7B7"))
BLUE = Accent(hex_rgb("#2563EB"), hex_rgb("#EFF6FF"), hex_rgb("#93C5FD"))
AMBER = Accent(hex_rgb("#D97706"), hex_rgb("#FFFBEB"), hex_rgb("#FCD34D"))


def s(v: float) -> int:
    """Final-canvas units -> supersampled pixels."""
    return round(v * SS)


def sbox(b: Box) -> tuple[int, int, int, int]:
    return s(b[0]), s(b[1]), s(b[2]), s(b[3])


def lerp(a: float, b: float, k: float) -> float:
    return a + (b - a) * k


def mix(c1: RGB, c2: RGB, k: float) -> RGB:
    k = max(0.0, min(1.0, k))
    return (
        round(lerp(c1[0], c2[0], k)),
        round(lerp(c1[1], c2[1], k)),
        round(lerp(c1[2], c2[2], k)),
    )


def smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def bump(t: float, a: float, b: float, c: float, d: float) -> float:
    """0 before a, eases to 1 at b, holds to c, eases back to 0 at d."""
    if t <= a or t >= d:
        return 0.0
    if t < b:
        return smooth((t - a) / (b - a))
    if t <= c:
        return 1.0
    return 1.0 - smooth((t - c) / (d - c))


# --------------------------------------------------------------------------- fonts

_FONT_CANDIDATES = {
    "bold": [
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
    "regular": [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ],
    "mono": [
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ],
}
_font_cache: dict[tuple[str, int], FontT] = {}


def font(kind: str, size: float) -> FontT:
    """TrueType font at ``size`` final-canvas pixels (rendered at the supersampled size)."""
    key = (kind, s(size))
    if key not in _font_cache:
        for path in _FONT_CANDIDATES[kind]:
            if Path(path).exists():
                _font_cache[key] = ImageFont.truetype(path, key[1])
                break
        else:
            _font_cache[key] = ImageFont.load_default(key[1])
    return _font_cache[key]


def text_w(text: str, f: FontT) -> float:
    return f.getlength(text) / SS


# --------------------------------------------------------------------------- scene model


@dataclass
class Node:
    """A card in the diagram."""

    key: str
    box: Box
    title: str
    subs: list[str] = field(default_factory=list)
    accent: Accent = BLUE
    title_size: float = 25
    sub_size: float = 20
    highlight_last_sub: bool = False
    pills: int = 0
    check: bool = False

    @property
    def cx(self) -> float:
        return (self.box[0] + self.box[2]) / 2

    @property
    def cy(self) -> float:
        return (self.box[1] + self.box[3]) / 2


@dataclass
class Connector:
    """A polyline arrow with marching-ants dashes in the flow direction."""

    points: list[Point]
    accent: Accent


NODES: dict[str, Node] = {
    # pure-LLM band
    "req": Node("req", (80, 220, 330, 284), "DE/EN Request", accent=ROSE, title_size=24),
    "llm": Node("llm", (415, 220, 665, 284), "Frontier LLM ($$$)", accent=ROSE, title_size=24),
    "tools": Node("tools", (750, 220, 1000, 284), "Direct Tool Calls", accent=ROSE, title_size=24),
    # neuro-symbolic band, row 1
    "ir": Node("ir", (75, 462, 345, 572), "1. Hybrid IR", ["DE Compounds + RRF"]),
    "router": Node(
        "router",
        (405, 462, 675, 572),
        "2. RL Router",
        ["PPO / Q-Learning", "-73% sim. cost"],
        highlight_last_sub=True,
    ),
    "parser": Node("parser", (735, 462, 1005, 572), "3. LLM Parser", ["Pydantic v2 JSON"]),
    # row 2
    "verifier": Node(
        "verifier", (60, 650, 340, 770), "4. Symbolic Verifier", ["Horn Proof + Allen SLA"], EMERALD
    ),
    "plan": Node(
        "plan", (480, 642, 740, 778), "5. HTN / POP / A*", ["Parallel Tool DAG"], EMERALD, pills=3
    ),
    "bt": Node(
        "bt", (795, 660, 1015, 760), "6. Behavior Tree", ["Safe Execution"], EMERALD, check=True
    ),
    "hitl": Node(
        "hitl",
        (480, 818, 1015, 908),
        "Human Escalation (HITL)",
        ["Blocked + XAI Proof Tree"],
        AMBER,
    ),
}

CONNECTORS: dict[str, Connector] = {
    "top1": Connector([(330, 252), (415, 252)], ROSE),
    "top2": Connector([(665, 252), (750, 252)], ROSE),
    "m1": Connector([(345, 517), (405, 517)], BLUE),
    "m2": Connector([(675, 517), (735, 517)], BLUE),
    "m3": Connector([(870, 572), (870, 611), (200, 611), (200, 650)], BLUE),
    "ok": Connector([(340, 710), (480, 710)], EMERALD),
    "ok2": Connector([(740, 710), (795, 710)], EMERALD),
    "bad": Connector([(200, 770), (200, 863), (480, 863)], AMBER),
}

CHIPS = ["Missed rule", "SLA conflict", "Wrong order", "No proof"]
KPIS = [
    "Deterministic Rule & SLA Check",
    "XAI Proof Tree",
    "~73% Lower Sim. Cost",
    "FastAPI + Offline UI",
]
CAPTION = "github.com/saberfazliahmadi/neurosymbolic-llm-orchestrator"
TITLE = "Why Production LLMs Need a Symbolic Layer"
SUBTITLE = "Pure LLM Prompting vs. Neuro-Symbolic Orchestration (DE/EN Operations)"

TOP_BAND: Box = (40, 155, 1040, 365)
MAIN_BAND: Box = (40, 395, 1040, 930)
FOOTER: Box = (40, 950, 1040, 1030)

# --------------------------------------------------------------------------- timeline


@dataclass(frozen=True)
class Packet:
    """An orb that travels along a connector during ``[start, end]``."""

    connector: str
    start: float
    end: float
    accent: Accent


PACKETS = [
    Packet("top1", 0.05, 0.14, ROSE),
    Packet("top2", 0.21, 0.30, ROSE),
    Packet("m1", 0.07, 0.15, BLUE),
    Packet("m2", 0.22, 0.30, BLUE),
    Packet("m3", 0.36, 0.48, BLUE),
    Packet("ok", 0.53, 0.61, EMERALD),
    Packet("ok2", 0.67, 0.74, EMERALD),
    Packet("bad", 0.55, 0.68, AMBER),
]

GLOW: dict[str, Callable[[float], float]] = {
    "req": lambda t: bump(t, 0.0, 0.03, 0.05, 0.12),
    "llm": lambda t: bump(t, 0.12, 0.15, 0.20, 0.27),
    "tools": lambda t: bump(t, 0.28, 0.31, 0.50, 0.62),
    "ir": lambda t: bump(t, 0.0, 0.04, 0.07, 0.15),
    "router": lambda t: bump(t, 0.13, 0.16, 0.22, 0.29),
    "parser": lambda t: bump(t, 0.28, 0.31, 0.36, 0.43),
    "verifier": lambda t: bump(t, 0.46, 0.49, 0.56, 0.66),
    "plan": lambda t: bump(t, 0.59, 0.62, 0.68, 0.76),
    "bt": lambda t: bump(t, 0.72, 0.75, 0.84, 0.95),
    "hitl": lambda t: bump(t, 0.66, 0.69, 0.82, 0.94),
}


def chip_pulse(t: float) -> float:
    env = bump(t, 0.29, 0.33, 0.52, 0.64)
    return env * (0.75 + 0.25 * math.cos((t - 0.33) * 2 * math.pi * 6))


def label_glow(key: str, t: float) -> float:
    if key == "ok":
        return bump(t, 0.51, 0.55, 0.70, 0.80)
    return bump(t, 0.53, 0.57, 0.76, 0.86)


# --------------------------------------------------------------------------- drawing primitives


def rounded(
    draw: ImageDraw.ImageDraw,
    b: Box,
    r: float,
    fill: RGB | None,
    outline: RGB | None,
    width: float = 0,
) -> None:
    draw.rounded_rectangle(
        sbox(b), radius=s(r), fill=fill, outline=outline, width=s(width) if width else 0
    )


def draw_text(
    draw: ImageDraw.ImageDraw, xy: Point, text: str, f: FontT, fill: RGB, anchor: str = "la"
) -> None:
    draw.text((s(xy[0]), s(xy[1])), text, font=f, fill=fill, anchor=anchor)


def draw_check(
    draw: ImageDraw.ImageDraw, cx: float, cy: float, size: float, color: RGB, width: float = 3
) -> None:
    pts = [
        (cx - size * 0.5, cy),
        (cx - size * 0.12, cy + size * 0.38),
        (cx + size * 0.55, cy - size * 0.42),
    ]
    draw.line([(s(x), s(y)) for x, y in pts], fill=color, width=s(width), joint="curve")


def draw_cross(
    draw: ImageDraw.ImageDraw, cx: float, cy: float, size: float, color: RGB, width: float = 3
) -> None:
    h = size / 2
    draw.line([(s(cx - h), s(cy - h)), (s(cx + h), s(cy + h))], fill=color, width=s(width))
    draw.line([(s(cx - h), s(cy + h)), (s(cx + h), s(cy - h))], fill=color, width=s(width))


def polyline_length(points: Sequence[Point]) -> float:
    return sum(math.dist(a, b) for a, b in itertools.pairwise(points))


def point_at(points: Sequence[Point], dist: float) -> Point:
    for a, b in itertools.pairwise(points):
        seg = math.dist(a, b)
        if dist <= seg:
            k = dist / seg if seg else 0.0
            return lerp(a[0], b[0], k), lerp(a[1], b[1], k)
        dist -= seg
    return points[-1]


DASH_ON = 11.0
DASH_OFF = 8.0
DASH_PERIOD = DASH_ON + DASH_OFF
DASH_CYCLES = 9  # whole dash periods per loop -> seamless marching ants
HEAD = 13.0


def draw_connector(draw: ImageDraw.ImageDraw, c: Connector, t: float) -> None:
    pts = c.points
    total = polyline_length(pts)
    usable = total - HEAD + 2
    # quiet track underneath
    draw.line(
        [(s(x), s(y)) for x, y in pts],
        fill=mix(c.accent.border, WHITE, 0.35),
        width=s(3),
        joint="curve",
    )
    phase = (t * DASH_CYCLES * DASH_PERIOD) % DASH_PERIOD
    start = -DASH_PERIOD + phase
    while start < usable:
        a = max(0.0, start)
        b = min(usable, start + DASH_ON)
        if b > a:
            seg = [point_at(pts, a)]
            # include interior corners so dashes follow the elbow
            acc = 0.0
            for p, q in itertools.pairwise(pts):
                acc += math.dist(p, q)
                if a < acc < b:
                    seg.append(q)
            seg.append(point_at(pts, b))
            draw.line(
                [(s(x), s(y)) for x, y in seg], fill=c.accent.main, width=s(3.4), joint="curve"
            )
        start += DASH_PERIOD
    # arrow head
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    ang = math.atan2(y1 - y0, x1 - x0)
    tip = (x1, y1)
    left = (
        x1 - HEAD * math.cos(ang) + HEAD * 0.55 * math.sin(ang),
        y1 - HEAD * math.sin(ang) - HEAD * 0.55 * math.cos(ang),
    )
    right = (
        x1 - HEAD * math.cos(ang) - HEAD * 0.55 * math.sin(ang),
        y1 - HEAD * math.sin(ang) + HEAD * 0.55 * math.cos(ang),
    )
    draw.polygon([(s(p[0]), s(p[1])) for p in (tip, left, right)], fill=c.accent.main)


def draw_glow(overlay: ImageDraw.ImageDraw, b: Box, r: float, color: RGB, g: float) -> None:
    """Soft outer glow built from concentric translucent rounded rectangles."""
    for i, alpha in enumerate((38, 26, 16, 9)):
        pad = 3 + i * 4
        overlay.rounded_rectangle(
            sbox((b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)),
            radius=s(r + pad),
            outline=(*color, round(alpha * 2.2 * g)),
            width=s(4),
        )


def draw_orb(overlay: ImageDraw.ImageDraw, p: Point, color: RGB, strength: float = 1.0) -> None:
    for radius, alpha in ((22, 22), (16, 40), (12, 70)):
        overlay.ellipse(
            (s(p[0] - radius), s(p[1] - radius), s(p[0] + radius), s(p[1] + radius)),
            fill=(*color, round(alpha * strength)),
        )
    overlay.ellipse(
        (s(p[0] - 8), s(p[1] - 8), s(p[0] + 8), s(p[1] + 8)), fill=(*color, round(255 * strength))
    )
    overlay.ellipse(
        (s(p[0] - 3.5), s(p[1] - 3.5), s(p[0] + 3.5), s(p[1] + 3.5)),
        fill=(*WHITE, round(235 * strength)),
    )


# --------------------------------------------------------------------------- static layer


def tag_pill(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, color: RGB) -> None:
    f = font("mono", 18)
    w = text_w(text, f) + 28
    rounded(draw, (x, y, x + w, y + 32), 16, color, None)
    draw_text(draw, (x + w / 2, y + 16), text, f, WHITE, "mm")


def static_layer() -> Image.Image:
    """Background, band containers, shadows, header and footer (identical in every frame)."""
    img = Image.new("RGB", (s(SIZE), s(SIZE)), BG)

    shadow = Image.new("L", img.size, 0)
    sd = ImageDraw.Draw(shadow)
    for node in NODES.values():
        x0, y0, x1, y1 = node.box
        sd.rounded_rectangle(sbox((x0, y0 + 4, x1, y1 + 6)), radius=s(14), fill=60)
    sd.rounded_rectangle(
        sbox((MAIN_BAND[0], MAIN_BAND[1] + 4, MAIN_BAND[2], MAIN_BAND[3] + 6)),
        radius=s(26),
        fill=40,
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(s(9)))
    shade = Image.new("RGB", img.size, hex_rgb("#64748B"))
    img = Image.composite(shade, img, shadow.point(lambda v: round(v * 0.55)))

    d = ImageDraw.Draw(img)
    # header
    f_title = font("bold", 42)
    draw_text(d, (SIZE / 2, 62), TITLE, f_title, TEXT, "mm")
    draw_text(d, (SIZE / 2, 112), SUBTITLE, font("regular", 22), TEXT_2, "mm")

    # bands
    rounded(d, TOP_BAND, 24, ROSE.tint, ROSE.border, 2)
    tag_pill(d, 64, 172, "PURE LLM BASELINE", ROSE.main)
    draw_text(
        d,
        (1016, 188),
        "Prompt -> Direct Action",
        font("regular", 18),
        mix(ROSE.main, TEXT_2, 0.4),
        "rm",
    )
    rounded(d, MAIN_BAND, 24, CARD, CARD_BORDER, 2)
    tag_pill(d, 64, 412, "NEURO-SYMBOLIC ORCHESTRATOR", EMERALD.main)
    draw_text(d, (1016, 428), "Verify before any action", font("regular", 18), TEXT_2, "rm")

    # footer KPI strip
    rounded(d, FOOTER, 20, DARK, None)
    f_kpi = font("bold", 17)
    widths = [text_w(k, f_kpi) + 38 + 14 for k in KPIS]
    gap = (FOOTER[2] - FOOTER[0] - 40 - sum(widths)) / (len(KPIS) - 1)
    if gap < 10:
        raise ValueError(f"KPI labels too long for the footer strip (gap {gap:.1f} px)")
    x = FOOTER[0] + 20
    cy = (FOOTER[1] + FOOTER[3]) / 2
    for kpi, w in zip(KPIS, widths, strict=True):
        rounded(d, (x, cy - 21, x + w, cy + 21), 21, DARK_PILL, DARK_PILL_BORDER, 1.5)
        draw_check(d, x + 22, cy, 13, EMERALD.border, 2.6)
        draw_text(d, (x + 38, cy), kpi, f_kpi, WHITE, "lm")
        x += w + gap
    draw_text(d, (SIZE / 2, 1053), CAPTION, font("mono", 18), TEXT_2, "mm")
    return img


# --------------------------------------------------------------------------- dynamic layer


def draw_node(draw: ImageDraw.ImageDraw, node: Node, g: float) -> None:
    fill = mix(CARD, node.accent.tint, 0.85 * g)
    border = mix(CARD_BORDER, node.accent.main, g)
    rounded(draw, node.box, 14, fill, border, 2 + 1.5 * g)
    y0, y1 = node.box[1], node.box[3]
    f_title = font("bold", node.title_size)
    f_sub = font("regular", node.sub_size)
    f_sub_b = font("bold", node.sub_size)
    title_h = node.title_size * 1.2
    sub_h = node.sub_size * 1.3
    pills_h = 26 if node.pills else 0
    check_w = 26 if node.check else 0
    total = title_h + sub_h * len(node.subs) + (6 if node.subs else 0) + pills_h
    y = (y0 + y1) / 2 - total / 2
    draw_text(draw, (node.cx, y + title_h / 2), node.title, f_title, TEXT, "mm")
    y += title_h + (6 if node.subs else 0)
    for i, sub in enumerate(node.subs):
        last = i == len(node.subs) - 1
        emph = node.highlight_last_sub and last
        f = f_sub_b if emph else f_sub
        color = node.accent.main if emph else TEXT_2
        if node.check and last:
            w = text_w(sub, f) + check_w
            sx = node.cx - w / 2
            draw_text(draw, (sx, y + sub_h / 2), sub, f, color, "lm")
            draw_check(draw, sx + text_w(sub, f) + 15, y + sub_h / 2, 14, node.accent.main, 3)
        else:
            draw_text(draw, (node.cx, y + sub_h / 2), sub, f, color, "mm")
        y += sub_h
    if node.pills:
        pw, gap = 52, 10
        total_w = node.pills * pw + (node.pills - 1) * gap
        px0 = node.cx - total_w / 2
        for i in range(node.pills):
            a = px0 + i * (pw + gap)
            col = mix(node.accent.border, node.accent.main, g)
            rounded(draw, (a, y + 6, a + pw, y + 20), 7, col, None)


def draw_chips(draw: ImageDraw.ImageDraw, overlay: ImageDraw.ImageDraw, t: float) -> None:
    f = font("bold", 19)
    widths = [text_w(c, f) + 56 for c in CHIPS]
    left, right = 80.0, 1000.0
    gap = (right - left - sum(widths)) / (len(CHIPS) - 1)
    x = left
    p = chip_pulse(t)
    for chip, w in zip(CHIPS, widths, strict=True):
        b = (x, 304, x + w, 346)
        if p > 0:
            draw_glow(overlay, b, 21, ROSE.main, p)
        fill = mix(CARD, hex_rgb("#FFE4E6"), 0.4 + 0.6 * p)
        rounded(draw, b, 21, fill, mix(ROSE.border, ROSE.main, p), 2 + 1.2 * p)
        draw_cross(draw, x + 24, 325, 12, ROSE.main, 3)
        draw_text(draw, (x + 40, 325), chip, f, mix(TEXT, ROSE.main, 0.75), "lm")
        x += w + gap


def draw_branch_label(
    draw: ImageDraw.ImageDraw,
    overlay: ImageDraw.ImageDraw,
    center: Point,
    text: str,
    accent: Accent,
    g: float,
    icon: str,
) -> None:
    f = font("bold", 18)
    w = text_w(text, f) + 52
    b = (center[0] - w / 2, center[1] - 17, center[0] + w / 2, center[1] + 17)
    if g > 0:
        draw_glow(overlay, b, 17, accent.main, g)
    rounded(draw, b, 17, mix(accent.tint, WHITE, 0.0), mix(accent.border, accent.main, g), 2)
    tx = b[0] + 16
    draw_text(draw, (tx, center[1]), text, f, accent.main, "lm")
    ix = tx + text_w(text, f) + 14
    if icon == "check":
        draw_check(draw, ix, center[1], 13, accent.main, 3)
    else:
        draw.ellipse(
            (s(ix - 7), s(center[1] - 7), s(ix + 7), s(center[1] + 7)),
            outline=accent.main,
            width=s(2.6),
        )
        draw.line(
            [(s(ix), s(center[1] - 3.5)), (s(ix), s(center[1] + 1))], fill=accent.main, width=s(2.4)
        )
        draw.ellipse(
            (s(ix - 1.4), s(center[1] + 2.6), s(ix + 1.4), s(center[1] + 5.4)), fill=accent.main
        )


def render(t: float, base: Image.Image) -> Image.Image:
    """Render one 1080 x 1080 frame at loop phase ``t`` in [0, 1)."""
    t %= 1.0
    img = base.copy()
    overlay_img = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay_img)
    d = ImageDraw.Draw(img)

    for c in CONNECTORS.values():
        draw_connector(d, c, t)
    for key, node in NODES.items():
        g = GLOW[key](t)
        if g > 0:
            draw_glow(od, node.box, 14, node.accent.main, g)
        draw_node(d, node, g)
    draw_chips(d, od, t)

    for pk in PACKETS:
        if pk.start <= t <= pk.end:
            k = smooth((t - pk.start) / (pk.end - pk.start))
            pts = CONNECTORS[pk.connector].points
            fade = min(1.0, (t - pk.start) / 0.015, (pk.end - t) / 0.015)
            draw_orb(od, point_at(pts, k * polyline_length(pts)), pk.accent.main, max(0.0, fade))

    img = Image.alpha_composite(img.convert("RGBA"), overlay_img).convert("RGB")
    # branch labels sit beside their wires, above glows and packets
    labels = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(labels)
    d = ImageDraw.Draw(img)
    draw_branch_label(d, ld, (410, 743), "Verified", EMERALD, label_glow("ok", t), "check")
    draw_branch_label(
        d, ld, (342, 829), "Violation / Conflict", AMBER, label_glow("bad", t), "alert"
    )
    img = Image.alpha_composite(img.convert("RGBA"), labels).convert("RGB")
    return img.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


# --------------------------------------------------------------------------- encoders


TRANSPARENT = 255  # palette index reserved for "unchanged since previous frame"


def build_palette(frames: Sequence[Image.Image]) -> Image.Image:
    """One global 255-colour palette so flat colours never shimmer between frames."""
    thumbs = [f.resize((360, 360), Image.Resampling.NEAREST) for f in frames]
    sheet = Image.new("RGB", (360 * len(thumbs), 360))
    for i, th in enumerate(thumbs):
        sheet.paste(th, (360 * i, 0))
    return sheet.quantize(
        colors=TRANSPARENT, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )


def write_gif(path: Path, base: Image.Image, fps: int) -> int:
    """Encode one loop; pixels unchanged from the previous frame become transparent.

    Marching ants touch every connector in every frame, so bounding-box cropping alone
    saves little; transparent inter-frame deltas leave LZW long runs to compress.
    """
    import numpy as np

    n = round(LOOP_SECONDS * fps)
    frames = [render(i / n, base) for i in range(n)]
    palette = build_palette([frames[round(n * k)] for k in (0.1, 0.32, 0.45, 0.6, 0.72, 0.85)])
    indexed = [np.asarray(f.quantize(palette=palette, dither=Image.Dither.NONE)) for f in frames]
    pal = palette.getpalette() or []
    pal = (pal + [0] * 768)[:768]
    out: list[Image.Image] = []
    for i, arr in enumerate(indexed):
        if i == 0:
            delta = arr
        else:
            delta = np.where(arr == indexed[i - 1], TRANSPARENT, arr).astype(np.uint8)
        im = Image.fromarray(delta, mode="P")
        im.putpalette(pal)
        out.append(im)
    out[0].save(
        path,
        save_all=True,
        append_images=out[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=False,
        disposal=1,
        transparency=TRANSPARENT,
    )
    return n


def write_mp4(path: Path, base: Image.Image, fps: int, loops: int) -> int:
    import imageio.v2 as imageio
    import numpy as np

    n = round(LOOP_SECONDS * fps)
    frames = [np.asarray(render(i / n, base)) for i in range(n)]
    writer = imageio.get_writer(
        str(path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=8,
        quality=None,
        ffmpeg_params=[
            "-crf",
            "16",
            "-preset",
            "slow",
            "-tune",
            "animation",
            "-movflags",
            "+faststart",
        ],
    )
    try:
        for _ in range(loops):
            for frame in frames:
                writer.append_data(frame)
    finally:
        writer.close()
    return n * loops


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "docs" / "assets"
    )
    parser.add_argument("--gif-fps", type=int, default=20)
    parser.add_argument("--mp4-fps", type=int, default=30)
    parser.add_argument("--mp4-loops", type=int, default=2)
    parser.add_argument(
        "--inspect-dir", type=Path, default=None, help="also write early/mid/late PNG frames here"
    )
    parser.add_argument(
        "--skip-video", action="store_true", help="only write the PNG keyframe (fast layout check)"
    )
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    base = static_layer()

    preview = args.out_dir / "neurosymbolic_flow_preview.png"
    render(PREVIEW_T, base).save(preview, optimize=True)
    print(f"wrote {preview}")
    if args.inspect_dir is not None:
        args.inspect_dir.mkdir(parents=True, exist_ok=True)
        for label, t in (("early", 0.12), ("mid", 0.40), ("late", 0.70), ("idle", 0.98)):
            out = args.inspect_dir / f"frame_{label}.png"
            render(t, base).save(out)
            print(f"wrote {out}")
    if args.skip_video:
        return 0

    gif = args.out_dir / "neurosymbolic_flow.gif"
    n_gif = write_gif(gif, base, args.gif_fps)
    print(f"wrote {gif}: {n_gif} frames @ {args.gif_fps} fps = {n_gif / args.gif_fps:.2f} s")
    mp4 = args.out_dir / "neurosymbolic_flow.mp4"
    n_mp4 = write_mp4(mp4, base, args.mp4_fps, args.mp4_loops)
    print(f"wrote {mp4}: {n_mp4} frames @ {args.mp4_fps} fps = {n_mp4 / args.mp4_fps:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
