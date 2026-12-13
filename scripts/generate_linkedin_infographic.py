"""Render the animated "Why AI agents fail in production" infographic (GIF, MP4, PNG).

The graphic contrasts a standard AI agent (prompt -> blind tool calls) with the verified
orchestrator pipeline and animates the data flow through both in four beats:

1. ``0.0-2.5 s``  standard agent track runs into the red failure pills (problem hook)
2. ``2.5-6.5 s``  steps 1 -> 4, "All checks pass", step 5 parallel bars fill, step 6 runs
3. ``6.5-8.5 s``  step 4 -> "Rule or deadline violated" -> stop & escalate to a human
4. ``8.5-11.5 s`` full diagram holds while the bottom call-to-action banner pulses

Frame 0 (the poster frame) always shows the complete diagram at rest. Every frame is
drawn at 2x (2160 x 2160) and downsampled with LANCZOS to 1080 x 1080, so shapes and
text stay sharp on phone screens.

Two variants share the same diagram and differ only in the call-to-action banner:

* ``github``   -> ``neurosymbolic_flow.{gif,mp4}`` + ``neurosymbolic_flow_preview.png``
* ``linkedin`` -> ``neurosymbolic_flow_linkedin.{gif,mp4}`` (adds a "Link in 1st comment" pill)

Usage::

    pip install pillow numpy "imageio[ffmpeg]"   # tooling only, not a runtime dependency
    python scripts/generate_linkedin_infographic.py
    python scripts/generate_linkedin_infographic.py --variant linkedin --inspect-dir /tmp/f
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
LOOP_SECONDS = 11.5
PREVIEW_SECONDS = 7.9  # safe-execution and human-escalation paths both lit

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
DARK_BORDER = hex_rgb("#334155")
DARK_MUTED = hex_rgb("#94A3B8")
WHITE = hex_rgb("#FFFFFF")
GOLD = hex_rgb("#FBBF24")
GOLD_DEEP = hex_rgb("#F59E0B")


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
    """0 before a, eases to 1 at b, holds to c, eases back to 0 at d (all in seconds)."""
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


# --------------------------------------------------------------------------- copy

TITLE = "Why AI Agents Fail in Production \u2014 And How to Fix It"
SUBTITLE = [
    ("Standard AI Agents (Guess & Hope)", ROSE.main),
    ("   vs.   ", TEXT_2),
    ("Verified Agents (Check & Prove)", EMERALD.main),
]
REPO_PATH = "github.com/saberfazliahmadi/neurosymbolic-llm-orchestrator"
CHIPS = ["Misses rules", "Breaks deadlines", "Wrong tool order", "Zero proof"]
VALUES = [
    "Catches Rule & Time Conflicts",
    "Full Audit Proof",
    "~73% Lower Sim. Cost",
    "Free Offline Demo UI",
]


@dataclass(frozen=True)
class Variant:
    """One output flavour; only the call-to-action banner differs between variants."""

    key: str
    stem: str
    headline: str
    pill: str | None
    gif_fps: int
    gif_limit_mb: float


VARIANTS: dict[str, Variant] = {
    "github": Variant(
        "github",
        "neurosymbolic_flow",
        "Open-Source (MIT) \u2014 Try the offline demo below & Star this repo",
        None,
        20,
        2.5,
    ),
    "linkedin": Variant(
        "linkedin",
        "neurosymbolic_flow_linkedin",
        "Open-Source (MIT) \u2014 Try the offline demo & Star on GitHub",
        "Link in 1st comment",
        20,
        4.5,
    ),
}

# --------------------------------------------------------------------------- scene model

Span = tuple[str, bool]  # (text, emphasised in the node's accent colour)


@dataclass
class Node:
    """A card in the diagram: bold plain-English title, muted technical sub-line."""

    key: str
    box: Box
    title: str
    sub: list[Span] = field(default_factory=list)
    accent: Accent = BLUE
    title_size: float = 23
    sub_size: float = 17
    bars: int = 0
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


TOP_CARD: Box = (40, 124, 1040, 332)
MAIN_CARD: Box = (40, 346, 1040, 834)
VALUE_Y = (848.0, 890.0)
CTA: Box = (40, 904, 1040, 1052)

NODES: dict[str, Node] = {
    # standard agent band
    "req": Node(
        "req", (72, 186, 352, 262), "Real-World Request", [("Rules, deadlines, tools", False)], ROSE
    ),
    "llm": Node(
        "llm", (400, 186, 680, 262), "Expensive LLM ($$$)", [("Guesses from text", False)], ROSE
    ),
    "tools": Node(
        "tools", (728, 186, 1008, 262), "Blind Tool Calls", [("Acts immediately", False)], ROSE
    ),
    # verified band, row 1
    "ir": Node(
        "ir", (70, 410, 357, 496), "1. Find Right Policies", [("Hybrid Search (DE/EN)", False)]
    ),
    "router": Node(
        "router",
        (397, 410, 683, 496),
        "2. Pick Cheapest Model",
        [("RL Router \u00b7 ", False), ("~73% lower sim. cost", True)],
    ),
    "parser": Node(
        "parser",
        (723, 410, 1010, 496),
        "3. Extract Clean Facts",
        [("LLM \u2192 Typed JSON", False)],
    ),
    # row 2
    "verifier": Node(
        "verifier",
        (70, 550, 390, 660),
        "4. Check Rules & Deadlines",
        [("Horn Logic + Allen SLA", False)],
        EMERALD,
    ),
    "plan": Node(
        "plan",
        (590, 550, 1010, 660),
        "5. Plan Safe Parallel Steps",
        [("HTN / POP / A* DAG", False)],
        EMERALD,
        bars=3,
    ),
    # row 3: the two possible outcomes side by side
    "hitl": Node(
        "hitl",
        (70, 724, 520, 814),
        "Stop & Escalate to Human",
        [("0 tools run", True), (" \u00b7 Exact proof attached", False)],
        AMBER,
    ),
    "bt": Node(
        "bt",
        (590, 724, 1010, 814),
        "6. Execute Safely",
        [("Guarded Behavior Tree", False)],
        EMERALD,
        check=True,
    ),
}

CONNECTORS: dict[str, Connector] = {
    "top1": Connector([(352, 224), (400, 224)], ROSE),
    "top2": Connector([(680, 224), (728, 224)], ROSE),
    "m1": Connector([(357, 453), (397, 453)], BLUE),
    "m2": Connector([(683, 453), (723, 453)], BLUE),
    "m3": Connector([(866, 496), (866, 523), (230, 523), (230, 550)], BLUE),
    "ok": Connector([(390, 600), (590, 600)], EMERALD),
    "ok2": Connector([(800, 660), (800, 724)], EMERALD),
    "bad": Connector([(230, 660), (230, 724)], AMBER),
}

OK_LABEL = ("All checks pass", (490.0, 634.0))
BAD_LABEL = ("Rule or deadline violated", (248.0, 692.0))  # left-anchored beside the wire

# --------------------------------------------------------------------------- timeline (seconds)


@dataclass(frozen=True)
class Packet:
    """An orb that travels along a connector during ``[start, end]`` seconds."""

    connector: str
    start: float
    end: float
    accent: Accent


PACKETS = [
    # beat 1: standard agent
    Packet("top1", 0.35, 0.85, ROSE),
    Packet("top2", 1.10, 1.60, ROSE),
    # beat 2: verified path
    Packet("m1", 2.85, 3.25, BLUE),
    Packet("m2", 3.50, 3.90, BLUE),
    Packet("m3", 4.15, 4.75, BLUE),
    Packet("ok", 5.00, 5.40, EMERALD),
    Packet("ok2", 5.95, 6.25, EMERALD),
    # beat 3: violation branch
    Packet("bad", 6.90, 7.55, AMBER),
]

GLOW: dict[str, Callable[[float], float]] = {
    "req": lambda t: bump(t, 0.00, 0.20, 0.45, 0.85),
    "llm": lambda t: bump(t, 0.75, 0.95, 1.20, 1.60),
    "tools": lambda t: bump(t, 1.50, 1.70, 2.50, 3.10),
    "ir": lambda t: bump(t, 2.50, 2.70, 2.90, 3.30),
    "router": lambda t: bump(t, 3.15, 3.35, 3.55, 3.95),
    "parser": lambda t: bump(t, 3.80, 4.00, 4.20, 4.60),
    "verifier": lambda t: max(bump(t, 4.60, 4.80, 5.30, 5.90), bump(t, 6.45, 6.65, 7.05, 7.60)),
    "plan": lambda t: bump(t, 5.30, 5.50, 6.00, 6.60),
    "bt": lambda t: bump(t, 6.10, 6.30, 8.50, 11.20),
    "hitl": lambda t: bump(t, 7.45, 7.65, 8.60, 11.20),
}


def glow_accent(key: str, t: float) -> Accent:
    """Step 4 glows green while checks pass (beat 2) and amber when it blocks (beat 3)."""
    if key == "verifier" and t > 6.2:
        return AMBER
    return NODES[key].accent


def chip_pulse(t: float) -> float:
    env = bump(t, 1.60, 1.90, 2.70, 3.30)
    return env * (0.75 + 0.25 * math.cos((t - 1.9) * 2 * math.pi * 1.25))


def label_glow(key: str, t: float) -> float:
    if key == "ok":
        return bump(t, 4.85, 5.05, 6.30, 6.90)
    return bump(t, 6.60, 6.80, 8.40, 9.10)


def bar_strength(t: float) -> float:
    return bump(t, 5.40, 5.55, 9.00, 11.00)


def bar_fill(t: float, i: int) -> float:
    if t < 5.40:
        return 0.0
    return smooth((t - 5.45 - 0.09 * i) / 0.45)


def cta_env(t: float) -> float:
    return bump(t, 8.50, 8.90, 11.00, 11.45)


def cta_wave(t: float) -> float:
    """0..1 oscillation (two soft pulses) used for colour and glow during the CTA beat."""
    return 0.5 - 0.5 * math.cos((t - 8.5) * 2 * math.pi / 1.25)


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


def draw_warning(draw: ImageDraw.ImageDraw, cx: float, cy: float, size: float, color: RGB) -> None:
    """Filled warning triangle with a white exclamation mark."""
    h = size * 0.9
    tri = [(cx, cy - h / 2), (cx + size / 2, cy + h / 2), (cx - size / 2, cy + h / 2)]
    draw.polygon([(s(x), s(y)) for x, y in tri], fill=color)
    draw.line(
        [(s(cx), s(cy - h * 0.12)), (s(cx), s(cy + h * 0.17))], fill=WHITE, width=s(size * 0.13)
    )
    r = size * 0.075
    draw.ellipse((s(cx - r), s(cy + h * 0.3 - r), s(cx + r), s(cy + h * 0.3 + r)), fill=WHITE)


def star_points(cx: float, cy: float, r: float) -> list[tuple[int, int]]:
    pts: list[tuple[int, int]] = []
    for i in range(10):
        rad = r if i % 2 == 0 else r * 0.44
        ang = -math.pi / 2 + i * math.pi / 5
        pts.append((s(cx + rad * math.cos(ang)), s(cy + rad * math.sin(ang))))
    return pts


def draw_down_arrow(draw: ImageDraw.ImageDraw, cx: float, cy: float, color: RGB) -> None:
    draw.line([(s(cx), s(cy - 9)), (s(cx), s(cy + 6))], fill=color, width=s(3))
    head = [(cx - 6.5, cy + 1), (cx + 6.5, cy + 1), (cx, cy + 9)]
    draw.polygon([(s(x), s(y)) for x, y in head], fill=color)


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
DASH_CYCLES = 16  # whole dash periods per loop -> seamless marching ants
HEAD = 13.0


def draw_connector(draw: ImageDraw.ImageDraw, c: Connector, phase01: float) -> None:
    pts = c.points
    total = polyline_length(pts)
    usable = total - HEAD + 2
    draw.line(
        [(s(x), s(y)) for x, y in pts],
        fill=mix(c.accent.border, WHITE, 0.35),
        width=s(3),
        joint="curve",
    )
    phase = (phase01 * DASH_CYCLES * DASH_PERIOD) % DASH_PERIOD
    start = -DASH_PERIOD + phase
    while start < usable:
        a = max(0.0, start)
        b = min(usable, start + DASH_ON)
        if b > a:
            seg = [point_at(pts, a)]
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
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    ang = math.atan2(y1 - y0, x1 - x0)
    left = (
        x1 - HEAD * math.cos(ang) + HEAD * 0.55 * math.sin(ang),
        y1 - HEAD * math.sin(ang) - HEAD * 0.55 * math.cos(ang),
    )
    right = (
        x1 - HEAD * math.cos(ang) - HEAD * 0.55 * math.sin(ang),
        y1 - HEAD * math.sin(ang) + HEAD * 0.55 * math.cos(ang),
    )
    draw.polygon([(s(p[0]), s(p[1])) for p in ((x1, y1), left, right)], fill=c.accent.main)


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


# --------------------------------------------------------------------------- layout checks


def check_fits(what: str, need: float, room: float) -> None:
    """Fail loudly instead of rendering clipped or touching text."""
    if need > room:
        raise ValueError(f"{what}: needs {need:.1f} px but only {room:.1f} px available")


def validate_layout() -> None:
    check_fits("title", text_w(TITLE, font("bold", 38)), SIZE - 80)
    sub_w = sum(text_w(t, font("bold", 21)) for t, _ in SUBTITLE)
    check_fits("subtitle", sub_w, SIZE - 80)
    for node in NODES.values():
        room = node.box[2] - node.box[0] - 24
        extra = 30 if node.check else 0
        check_fits(
            f"{node.key} title", text_w(node.title, font("bold", node.title_size)) + extra, room
        )
        sub_w = sum(text_w(t, font("regular", node.sub_size)) for t, _ in node.sub)
        check_fits(f"{node.key} sub", sub_w, room)
    gap = NODES["plan"].box[0] - NODES["verifier"].box[2]
    check_fits("ok label", branch_label_width(OK_LABEL[0]), gap - 8)
    bad_right = BAD_LABEL[1][0] + branch_label_width(BAD_LABEL[0])
    check_fits("bad label", bad_right, NODES["hitl"].box[2])


# --------------------------------------------------------------------------- static layer


def tag_pill(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, color: RGB) -> float:
    f = font("mono", 18)
    w = text_w(text, f) + 28
    rounded(draw, (x, y, x + w, y + 32), 16, color, None)
    draw_text(draw, (x + w / 2, y + 16), text, f, WHITE, "mm")
    return x + w


def band_header(
    draw: ImageDraw.ImageDraw, y: float, tag: str, name: str, micro: str, accent: Accent
) -> None:
    end = tag_pill(draw, 62, y, tag, accent.main)
    draw_text(draw, (end + 12, y + 16), f"\u00b7  {name}", font("bold", 19), accent.main, "lm")
    draw_text(
        draw, (1016, y + 16), micro, font("regular", 18), mix(accent.main, TEXT_2, 0.45), "rm"
    )


def static_layer() -> Image.Image:
    """Background, band containers, shadows, header and value strip (same in every frame)."""
    img = Image.new("RGB", (s(SIZE), s(SIZE)), BG)

    shadow = Image.new("L", img.size, 0)
    sd = ImageDraw.Draw(shadow)
    for node in NODES.values():
        x0, y0, x1, y1 = node.box
        sd.rounded_rectangle(sbox((x0, y0 + 4, x1, y1 + 6)), radius=s(14), fill=60)
    for band, fill in ((MAIN_CARD, 40), (CTA, 70)):
        sd.rounded_rectangle(
            sbox((band[0], band[1] + 4, band[2], band[3] + 6)), radius=s(24), fill=fill
        )
    shadow = shadow.filter(ImageFilter.GaussianBlur(s(9)))
    shade = Image.new("RGB", img.size, hex_rgb("#64748B"))
    img = Image.composite(shade, img, shadow.point(lambda v: round(v * 0.55)))

    d = ImageDraw.Draw(img)
    # header
    draw_text(d, (SIZE / 2, 52), TITLE, font("bold", 38), TEXT, "mm")
    f_sub = font("bold", 21)
    x = SIZE / 2 - sum(text_w(t, f_sub) for t, _ in SUBTITLE) / 2
    for text, color in SUBTITLE:
        draw_text(d, (x, 97), text, f_sub, color, "lm")
        x += text_w(text, f_sub)

    # bands
    rounded(d, TOP_CARD, 24, ROSE.tint, ROSE.border, 2)
    band_header(
        d, 140, "WITHOUT SAFETY LAYER", "Standard AI Agent", "Prompt \u2192 Blind Action", ROSE
    )
    rounded(d, MAIN_CARD, 24, CARD, CARD_BORDER, 2)
    band_header(
        d, 362, "WITH SAFETY LAYER", "Open-Source Orchestrator", "Verify before any action", EMERALD
    )

    # value strip
    f_val = font("bold", 17)
    widths = [text_w(v, f_val) + 38 + 16 for v in VALUES]
    gap = (MAIN_CARD[2] - MAIN_CARD[0] - sum(widths)) / (len(VALUES) - 1)
    check_fits("value strip", 12, gap)
    x = MAIN_CARD[0]
    y0, y1 = VALUE_Y
    cy = (y0 + y1) / 2
    for value, w in zip(VALUES, widths, strict=True):
        rounded(d, (x, y0, x + w, y1), (y1 - y0) / 2, EMERALD.tint, EMERALD.border, 1.5)
        draw_check(d, x + 22, cy, 13, EMERALD.main, 2.8)
        draw_text(d, (x + 38, cy), value, f_val, TEXT, "lm")
        x += w + gap
    return img


# --------------------------------------------------------------------------- dynamic layer


def draw_spans(
    draw: ImageDraw.ImageDraw, x: float, cy: float, spans: Sequence[Span], f: FontT, accent: RGB
) -> None:
    for text, emph in spans:
        draw_text(draw, (x, cy), text, f, accent if emph else TEXT_2, "lm")
        x += text_w(text, f)


def draw_node(draw: ImageDraw.ImageDraw, node: Node, g: float, accent: Accent, t: float) -> None:
    fill = mix(CARD, accent.tint, 0.85 * g)
    border = mix(CARD_BORDER, accent.main, g)
    rounded(draw, node.box, 14, fill, border, 2 + 1.5 * g)
    f_title = font("bold", node.title_size)
    f_sub = font("regular", node.sub_size)
    title_h = node.title_size * 1.25
    sub_h = node.sub_size * 1.35
    bars_h = 24 if node.bars else 0
    total = title_h + 4 + sub_h + bars_h
    y = node.cy - total / 2

    tw = text_w(node.title, f_title) + (28 if node.check else 0)
    tx = node.cx - tw / 2
    draw_text(draw, (tx, y + title_h / 2), node.title, f_title, TEXT, "lm")
    if node.check:
        draw_check(draw, tx + tw - 10, y + title_h / 2, 16, node.accent.main, 3.4)
    y += title_h + 4
    sw = sum(text_w(t_, f_sub) for t_, _ in node.sub)
    draw_spans(draw, node.cx - sw / 2, y + sub_h / 2, node.sub, f_sub, node.accent.main)
    y += sub_h
    if node.bars:
        bw, gap = 92, 14
        total_w = node.bars * bw + (node.bars - 1) * gap
        bx = node.cx - total_w / 2
        strength = bar_strength(t)
        for i in range(node.bars):
            a = bx + i * (bw + gap)
            track = (a, y + 8, a + bw, y + 22)
            rounded(draw, track, 7, mix(EMERALD.tint, EMERALD.border, 0.55), None)
            k = bar_fill(t, i)
            if strength > 0 and k > 0:
                w = max(14.0, bw * k)
                col = mix(EMERALD.border, EMERALD.main, strength)
                rounded(draw, (a, y + 8, a + w, y + 22), 7, col, None)


def draw_chips(draw: ImageDraw.ImageDraw, overlay: ImageDraw.ImageDraw, t: float) -> None:
    f = font("bold", 19)
    widths = [text_w(c, f) + 58 for c in CHIPS]
    left, right = 72.0, 1008.0
    gap = (right - left - sum(widths)) / (len(CHIPS) - 1)
    x = left
    p = chip_pulse(t)
    for chip, w in zip(CHIPS, widths, strict=True):
        b = (x, 278, x + w, 318)
        if p > 0:
            draw_glow(overlay, b, 20, ROSE.main, p)
        fill = mix(CARD, hex_rgb("#FFE4E6"), 0.4 + 0.6 * p)
        rounded(draw, b, 20, fill, mix(ROSE.border, ROSE.main, p), 2 + 1.2 * p)
        draw_cross(draw, x + 24, 298, 12, ROSE.main, 3)
        draw_text(draw, (x + 40, 298), chip, f, mix(TEXT, ROSE.main, 0.75), "lm")
        x += w + gap


def branch_label_width(text: str) -> float:
    return text_w(text, font("bold", 17)) + 50


def draw_branch_label(
    draw: ImageDraw.ImageDraw,
    overlay: ImageDraw.ImageDraw,
    anchor: Point,
    text: str,
    accent: Accent,
    g: float,
    icon: str,
    centered: bool,
) -> None:
    f = font("bold", 17)
    w = branch_label_width(text)
    x0 = anchor[0] - w / 2 if centered else anchor[0]
    b = (x0, anchor[1] - 17, x0 + w, anchor[1] + 17)
    if g > 0:
        draw_glow(overlay, b, 17, accent.main, g)
    rounded(draw, b, 17, accent.tint, mix(accent.border, accent.main, 0.35 + 0.65 * g), 2)
    tx = b[0] + 15
    draw_text(draw, (tx, anchor[1]), text, f, accent.main, "lm")
    ix = tx + text_w(text, f) + 15
    if icon == "check":
        draw_check(draw, ix, anchor[1], 13, accent.main, 3)
    else:
        draw_warning(draw, ix, anchor[1] - 1, 17, accent.main)


def cta_layout(v: Variant) -> tuple[FontT, float, float | None]:
    """Headline font, headline start x and (LinkedIn only) pill left edge."""
    pill_left: float | None = None
    if v.pill is not None:
        pill_w = text_w(v.pill, font("bold", 19)) + 20 + 22 + 20
        pill_left = CTA[2] - 28 - pill_w
    for size in (24, 23, 22, 21, 20):
        f = font("bold", size)
        content = 40 + text_w(v.headline, f)  # star + gap + headline
        if pill_left is None:
            return f, (CTA[0] + CTA[2]) / 2 - content / 2, None
        if CTA[0] + 32 + content <= pill_left - 28:
            return f, CTA[0] + 32, pill_left
    raise ValueError(f"CTA headline too long for the {v.key} banner")


def draw_cta(draw: ImageDraw.ImageDraw, overlay: ImageDraw.ImageDraw, v: Variant, t: float) -> None:
    e = cta_env(t)
    wave = cta_wave(t)
    accent = mix(GOLD, EMERALD.border, wave)
    if e > 0:
        draw_glow(overlay, CTA, 24, accent, e * (0.65 + 0.35 * wave))
    border = mix(DARK_BORDER, accent, e)
    rounded(draw, CTA, 24, DARK, border, 2 + 2 * e)

    f_head, x, pill_left = cta_layout(v)
    head_y, path_y = 958.0, 1004.0
    # star halo (drawn into the overlay; the star itself is redrawn on top afterwards)
    if e > 0:
        cx, cy = x + 15, head_y
        reach = 26 * (1 + 0.15 * wave)
        steps = 12
        peak = 150 * e * (0.7 + 0.3 * wave)
        # ImageDraw overwrites RGBA pixels, so each ring carries its own (rising) alpha
        for i in range(steps):  # outer -> inner: a soft radial glow
            r = reach * (1 - i / steps) + 6
            overlay.ellipse(
                (s(cx - r), s(cy - r), s(cx + r), s(cy + r)),
                fill=(*GOLD, round(peak * ((i + 1) / steps) ** 1.6)),
            )
    draw_text(draw, (x + 40, head_y), v.headline, f_head, WHITE, "lm")
    if pill_left is None:
        draw_text(draw, (SIZE / 2, path_y), REPO_PATH, font("mono", 19), DARK_MUTED, "mm")
    else:
        draw_text(draw, (x + 40, path_y), REPO_PATH, font("mono", 18), DARK_MUTED, "lm")
        f_pill = font("bold", 19)
        cy = (CTA[1] + CTA[3]) / 2
        pb = (pill_left, cy - 24, CTA[2] - 28, cy + 24)
        rounded(draw, pb, 24, mix(GOLD, hex_rgb("#FDE68A"), 0.35 * e * wave), None)
        draw_text(draw, (pb[0] + 20, cy), v.pill or "", f_pill, DARK, "lm")
        bob = 3.0 * e * math.sin((t - 8.5) * 2 * math.pi / 0.625)
        draw_down_arrow(draw, pb[2] - 28, cy + bob, DARK)


def draw_star(draw: ImageDraw.ImageDraw, v: Variant, t: float) -> None:
    _, x, _ = cta_layout(v)
    e = cta_env(t)
    r = 15 * (1 + 0.1 * e * cta_wave(t))
    draw.polygon(star_points(x + 15, 958, r), fill=mix(GOLD, GOLD_DEEP, 0.3))


def render_seconds(t: float, base: Image.Image, v: Variant) -> Image.Image:
    """Render one 1080 x 1080 frame at ``t`` seconds into the loop."""
    t %= LOOP_SECONDS
    phase = t / LOOP_SECONDS
    img = base.copy()
    overlay_img = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay_img)
    d = ImageDraw.Draw(img)

    for c in CONNECTORS.values():
        draw_connector(d, c, phase)
    for key, node in NODES.items():
        g = GLOW[key](t)
        accent = glow_accent(key, t)
        if g > 0:
            draw_glow(od, node.box, 14, accent.main, g)
        draw_node(d, node, g, accent, t)
    draw_chips(d, od, t)
    draw_cta(d, od, v, t)

    for pk in PACKETS:
        if pk.start <= t <= pk.end:
            k = smooth((t - pk.start) / (pk.end - pk.start))
            pts = CONNECTORS[pk.connector].points
            fade = min(1.0, (t - pk.start) / 0.1, (pk.end - t) / 0.1)
            draw_orb(od, point_at(pts, k * polyline_length(pts)), pk.accent.main, max(0.0, fade))

    img = Image.alpha_composite(img.convert("RGBA"), overlay_img).convert("RGB")
    # branch labels and the CTA star sit above glows and packets
    labels = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(labels)
    d = ImageDraw.Draw(img)
    draw_branch_label(d, ld, OK_LABEL[1], OK_LABEL[0], EMERALD, label_glow("ok", t), "check", True)
    draw_branch_label(d, ld, BAD_LABEL[1], BAD_LABEL[0], AMBER, label_glow("bad", t), "warn", False)
    img = Image.alpha_composite(img.convert("RGBA"), labels).convert("RGB")
    draw_star(ImageDraw.Draw(img), v, t)
    return img.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


# --------------------------------------------------------------------------- encoders


TRANSPARENT = 255  # palette index reserved for "unchanged since previous frame"


def loop_frames(base: Image.Image, v: Variant, fps: int) -> list[Image.Image]:
    n = round(LOOP_SECONDS * fps)
    return [render_seconds(i * LOOP_SECONDS / n, base, v) for i in range(n)]


def build_palette(frames: Sequence[Image.Image]) -> Image.Image:
    """One global 255-colour palette so flat colours never shimmer between frames."""
    thumbs = [f.resize((360, 360), Image.Resampling.NEAREST) for f in frames]
    sheet = Image.new("RGB", (360 * len(thumbs), 360))
    for i, th in enumerate(thumbs):
        sheet.paste(th, (360 * i, 0))
    return sheet.quantize(
        colors=TRANSPARENT, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )


def write_gif(path: Path, frames: Sequence[Image.Image], fps: int) -> None:
    """Encode one loop; pixels unchanged from the previous frame become transparent.

    Marching ants touch every connector in every frame, so bounding-box cropping alone
    saves little; transparent inter-frame deltas leave LZW long runs to compress.
    """
    import numpy as np

    n = len(frames)
    samples = [
        frames[min(n - 1, round(n * k / LOOP_SECONDS))] for k in (0.0, 2.2, 4.4, 5.8, 7.6, 9.4)
    ]
    palette = build_palette(samples)
    indexed = [np.asarray(f.quantize(palette=palette, dither=Image.Dither.NONE)) for f in frames]
    pal = palette.getpalette() or []
    pal = (pal + [0] * 768)[:768]
    out: list[Image.Image] = []
    for i, arr in enumerate(indexed):
        delta = arr if i == 0 else np.where(arr == indexed[i - 1], TRANSPARENT, arr)
        im = Image.fromarray(delta.astype(np.uint8), mode="P")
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


def write_mp4(path: Path, frames: Sequence[Image.Image], fps: int, loops: int) -> int:
    import imageio.v2 as imageio
    import numpy as np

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
    arrays = [np.asarray(f) for f in frames]
    try:
        for _ in range(loops):
            for arr in arrays:
                writer.append_data(arr)
    finally:
        writer.close()
    return len(arrays) * loops


# --------------------------------------------------------------------------- CLI

INSPECT_POINTS = (
    ("frame0", 0.0),
    ("beat1_red", 2.2),
    ("beat2_parallel", 5.75),
    ("beat2_execute", 6.4),
    ("beat3_escalate", 7.7),
    ("beat4_cta_emerald", 9.1),
    ("beat4_cta_gold", 9.75),
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "docs" / "assets"
    )
    parser.add_argument("--variant", choices=[*VARIANTS, "all"], default="all")
    parser.add_argument("--mp4-fps", type=int, default=30)
    parser.add_argument("--mp4-loops", type=int, default=1)
    parser.add_argument(
        "--inspect-dir", type=Path, default=None, help="also write one PNG per beat here"
    )
    parser.add_argument(
        "--skip-video", action="store_true", help="only write PNG frames (fast layout check)"
    )
    args = parser.parse_args(argv)

    validate_layout()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base = static_layer()
    chosen = list(VARIANTS.values()) if args.variant == "all" else [VARIANTS[args.variant]]
    status = 0
    for v in chosen:
        if v.key == "github":
            preview = args.out_dir / "neurosymbolic_flow_preview.png"
            render_seconds(PREVIEW_SECONDS, base, v).save(preview, optimize=True)
            print(f"wrote {preview}")
        if args.inspect_dir is not None:
            args.inspect_dir.mkdir(parents=True, exist_ok=True)
            for label, t in INSPECT_POINTS:
                out = args.inspect_dir / f"{v.key}_{label}.png"
                render_seconds(t, base, v).save(out)
            print(f"wrote {len(INSPECT_POINTS)} inspection frames for {v.key}")
        if args.skip_video:
            continue

        gif = args.out_dir / f"{v.stem}.gif"
        frames = loop_frames(base, v, v.gif_fps)
        write_gif(gif, frames, v.gif_fps)
        mb = gif.stat().st_size / 1e6
        print(
            f"wrote {gif}: {len(frames)} frames @ {v.gif_fps} fps = "
            f"{len(frames) / v.gif_fps:.2f} s, {mb:.2f} MB (limit {v.gif_limit_mb} MB)"
        )
        if mb >= v.gif_limit_mb:
            print(f"error: {gif.name} exceeds {v.gif_limit_mb} MB", file=sys.stderr)
            status = 1
        mp4 = args.out_dir / f"{v.stem}.mp4"
        n_mp4 = write_mp4(mp4, loop_frames(base, v, args.mp4_fps), args.mp4_fps, args.mp4_loops)
        print(
            f"wrote {mp4}: {n_mp4} frames @ {args.mp4_fps} fps = {n_mp4 / args.mp4_fps:.2f} s, "
            f"{mp4.stat().st_size / 1e6:.2f} MB"
        )
    return status


if __name__ == "__main__":
    sys.exit(main())
