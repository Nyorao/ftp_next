"""Editable SVG main figure for MERGE-pos (frozen A + one merged reference bank).

The bank holds the case reference slice r and the target's neighbours i-1/i+1;
one shared mask encoder and one position-key attention read it. Every block is
drawn from the code paths listed in README.md. Run with any Python 3 (no
third-party packages); render.js exports PNG/PDF with Chromium.
"""
from pathlib import Path
import math
import re

OUT = Path(__file__).resolve().parent
W, H = 2000, 1300
FONT = "Helvetica, Arial, 'Liberation Sans', sans-serif"

C = {
    "ink": "#344557", "muted": "#5F7183", "line": "#7F90A0", "panel": "#D8E1E9",
    "blue": "#EAF1F9", "blue2": "#D6E5F3", "blue_e": "#96B1CA",
    "green": "#E7F2EC", "green_e": "#A1B9AC",
    "lav": "#EEEAF7", "lav_e": "#B2A5CD",
    "rose": "#FBE9EC", "rose_e": "#D9A7B0",
    # reference branch: apricot = case slice r, gold = neighbours i-1 / i+1
    "apr": "#FDEDE1", "apr2": "#FBDCC6", "apr_e": "#E0A982", "apr_l": "#D39A70",
    "gold": "#FBF2DA", "gold_e": "#D8BA72", "gold_l": "#C9A75A",
    "grey": "#F2F4F7", "grey_e": "#AEB9C4", "frost": "#8EA9C2",
    "white": "#FFFFFF",
}
EDGE = {"blue": "blue_e", "blue2": "blue_e", "green": "green_e", "lav": "lav_e",
        "rose": "rose_e", "apr": "apr_e", "apr2": "apr_e", "gold": "gold_e",
        "grey": "grey_e", "white": "panel"}

out = []

# Arial / Liberation Sans advance widths (em) for stacking scripts.
_WIDTH = dict(zip("abcdefghijklmnopqrstuvwxyz", [.556, .556, .5, .556, .556, .278, .556, .556, .222, .222, .5, .222,
              .833, .556, .556, .556, .556, .333, .5, .278, .556, .5, .722, .5, .5, .5]))
_WIDTH.update({"′": .19, "ℓ": .42, "+": .584})


def width(s, size):
    return sum(_WIDTH.get(ch, .556) for ch in s) * size


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def rich(s, size):
    """Mini markup: _{sub}, ^{sup}, *italic*. Adjacent ^{a}_{b} are stacked."""
    tokens = re.findall(r"\^\{[^}]*\}_\{[^}]*\}|_\{[^}]*\}|\^\{[^}]*\}|\*|[^_^*]+|[_^]", s)
    parts, italic, shift = [], False, 0.0
    small = round(size * 0.68, 1)

    def span(text, dy=0.0, fs=None, dx=0.0):
        attrs = []
        if dy:
            attrs.append(f'dy="{dy:.1f}"')
        if dx:
            attrs.append(f'dx="{dx:.1f}"')
        if fs:
            attrs.append(f'font-size="{fs}"')
        if italic:
            attrs.append('font-style="italic"')
        return f"<tspan {' '.join(attrs)}>{esc(text)}</tspan>"

    for t in tokens:
        if t == "*":
            italic = not italic
            continue
        m = re.fullmatch(r"\^\{([^}]*)\}_\{([^}]*)\}", t)
        if m:
            sup, sub = m.groups()
            up, down = -size * 0.42, size * 0.30
            parts.append(span(sup, up - shift, small, 1.0))
            parts.append(span(sub, down - up, small, -width(sup, small)))
            shift = down
            continue
        if t.startswith("_{"):
            d = size * 0.30
            parts.append(span(t[2:-1], d - shift, small))
            shift = d
            continue
        if t.startswith("^{"):
            d = -size * 0.42
            parts.append(span(t[2:-1], d - shift, small))
            shift = d
            continue
        parts.append(span(t, -shift))
        shift = 0.0
    return "".join(parts)


def text(x, y, s, size=22, weight="normal", anchor="middle", color="ink"):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
               f'text-anchor="{anchor}" fill="{C.get(color, color)}" '
               f'dominant-baseline="central">{rich(s, size)}</text>')


def rect(x, y, w, h, fill="white", edge=None, r=9, lw=1.4, dash=None, opacity=None):
    e = C.get(edge or EDGE.get(fill, "panel"), edge)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o = f' fill-opacity="{opacity}"' if opacity is not None else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" '
               f'fill="{C.get(fill, fill)}"{o} stroke="{e}" stroke-width="{lw}"{d}/>')


def module(x, y, w, h, lines, fill="blue", size=22, weight="normal", edge=None, dash=None, gap=None):
    rect(x, y, w, h, fill, edge, dash=dash)
    lines = [lines] if isinstance(lines, str) else lines
    gap = gap or size * 1.22
    top = y + h / 2 - gap * (len(lines) - 1) / 2
    for i, item in enumerate(lines):
        s, sz, wt = (item, size, weight) if isinstance(item, str) else item
        text(x + w / 2, top + i * gap, s, sz, wt)


def path(points, color="line", lw=1.8, dash=None, arrow=True, radius=9):
    """Orthogonal polyline with rounded corners and an optional arrow head."""
    pts = [tuple(map(float, p)) for p in points]
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for i in range(1, len(pts) - 1):
        (x0, y0), (x1, y1), (x2, y2) = pts[i - 1], pts[i], pts[i + 1]
        l1 = max(abs(x1 - x0), abs(y1 - y0)); l2 = max(abs(x2 - x1), abs(y2 - y1))
        r = min(radius, l1 / 2, l2 / 2)
        ax = x1 - r * (x1 - x0) / l1 if l1 else x1
        ay = y1 - r * (y1 - y0) / l1 if l1 else y1
        bx = x1 + r * (x2 - x1) / l2 if l2 else x1
        by = y1 + r * (y2 - y1) / l2 if l2 else y1
        d += f" L{ax:.1f},{ay:.1f} Q{x1:.1f},{y1:.1f} {bx:.1f},{by:.1f}"
    d += f" L{pts[-1][0]:.1f},{pts[-1][1]:.1f}"
    marker = f' marker-end="url(#ah-{color})"' if arrow else ""
    da = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<path d="{d}" fill="none" stroke="{C.get(color, color)}" stroke-width="{lw}" '
               f'stroke-linecap="round" stroke-linejoin="round"{da}{marker}/>')


def dot(x, y, color="line", r=3.6):
    out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{C.get(color, color)}"/>')


def plus(x, y, color="line", r=12, fill="white"):
    c = C.get(color, color)
    out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{C.get(fill, fill)}" stroke="{c}" stroke-width="1.6"/>'
               f'<path d="M{x-r*.55},{y} H{x+r*.55} M{x},{y-r*.55} V{y+r*.55}" stroke="{c}" stroke-width="1.6"/>')


def spine(x, y, w, h, seg=False, fill="grey", edge="grey_e"):
    """Schematic sagittal slice card: vertebral column and canal line."""
    rect(x, y, w, h, fill, edge, r=6, lw=1.2)
    n = 6
    cx = x + w * 0.42
    top, bottom = y + h * 0.14, y + h * 0.86
    step = (bottom - top) / n
    vw, vh = w * 0.30, step * 0.66
    palette = ["#F6D2B8", "#F3C6A6"]
    for i in range(n):
        off = 3.0 * ((i - (n - 1) / 2) / ((n - 1) / 2)) ** 2
        vx = cx - vw / 2 - off
        vy = top + i * step + (step - vh) / 2
        f = palette[i % 2] if seg else "#FFFFFF"
        stroke = "#D59C7A" if seg else "#9FB0C2"
        out.append(f'<rect x="{vx:.1f}" y="{vy:.1f}" width="{vw:.1f}" height="{vh:.1f}" rx="2" '
                   f'fill="{f}" stroke="{stroke}" stroke-width="1"/>')
        if seg and i < n - 1:
            out.append(f'<rect x="{vx+1:.1f}" y="{vy+vh+0.6:.1f}" width="{vw-2:.1f}" height="{step-vh-1.2:.1f}" '
                       f'rx="1" fill="#BFE1D2"/>')
    canal = "#9DBBE3" if seg else "#A9B8C6"
    cw = 2.6 if seg else 1.5
    out.append(f'<path d="M{cx+vw/2+5:.1f},{top-2:.1f} Q{cx+vw/2+1:.1f},{(top+bottom)/2:.1f} '
               f'{cx+vw/2+5:.1f},{bottom+2:.1f}" fill="none" stroke="{canal}" stroke-width="{cw}"/>')


def triplet(x, y, card_w=52, card_h=64, gap=8, labels=None, styles=None):
    styles = styles or [("grey", "grey_e"), ("blue2", "blue_e"), ("grey", "grey_e")]
    for i in range(3):
        spine(x + i * (card_w + gap), y, card_w, card_h, fill=styles[i][0], edge=styles[i][1])
    if labels:
        for i, s in enumerate(labels):
            text(x + i * (card_w + gap) + card_w / 2, y + card_h + 20, s, 20, color="muted")


def snowflake(x, y, r=12, color="frost"):
    c = C.get(color, color)
    d = []
    for k in range(6):
        a = math.pi / 3 * k
        ex, ey = x + r * math.cos(a), y + r * math.sin(a)
        d.append(f"M{x:.1f},{y:.1f} L{ex:.1f},{ey:.1f}")
        for s in (1, -1):
            bx, by = x + 0.62 * r * math.cos(a), y + 0.62 * r * math.sin(a)
            b = a + s * math.pi / 4
            d.append(f"M{bx:.1f},{by:.1f} L{bx + 0.34*r*math.cos(b):.1f},{by + 0.34*r*math.sin(b):.1f}")
    out.append(f'<path d="{" ".join(d)}" stroke="{c}" stroke-width="1.8" stroke-linecap="round" fill="none"/>')


def bank_icon(x, y, s=11, gap=3):
    """Three stacked slots: case slice r (apricot) above neighbours i-1, i+1 (gold)."""
    for k, (f, e) in enumerate((("apr2", "apr_e"), ("gold", "gold_e"), ("gold", "gold_e"))):
        rect(x, y + k * (s + gap), s * 1.6, s, f, e, r=2, lw=1)


def badge(x, y, w, label, fill="blue", h=30, size=19):
    rect(x, y, w, h, fill, r=7, lw=1.2)
    text(x + w / 2, y + h / 2, label, size, color="muted")


def panel(x, y, w, h, title, tag=None):
    rect(x, y, w, h, "white", "panel", r=16, lw=1.6)
    text(x + 28, y + 44, title, 30, "bold", anchor="start")
    if tag:
        text(x + w - 26, y + 44, tag, 21, anchor="end", color="muted")


markers = []
for name in ("line", "apr_l", "frost", "ink"):
    markers.append(f'<marker id="ah-{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7.5" '
                   f'markerHeight="7.5" orient="auto-start-reverse"><path d="M0,1 L10,5 L0,9 z" '
                   f'fill="{C[name]}"/></marker>')

CASE = ("apr2", "apr_e")
NEIGH = ("gold", "gold_e")

# ================================================================ panel (a)
panel(20, 20, 1960, 700, "(a)  Semi-supervised training with a frozen reference source",
      "Inference: EMA teacher + frozen A")
yT, yS = 195, 585
BUS = 970

# inputs
rect(48, 96, 210, 172, "white", "panel", r=10)
text(153, 124, "Unlabeled triplets", 21, "bold")
triplet(73, 150)
text(153, 240, "*x*_{u}", 24)
rect(48, 482, 210, 172, "white", "panel", r=10)
text(153, 510, "Labeled triplets", 21, "bold")
triplet(73, 536)
text(153, 626, "*x*_{l}", 24)

# views
module(320, yT - 28, 200, 56, "Weak view", "blue")
module(320, 490, 200, 64, ["Strong view", "CutMix *M*"], "blue", size=21)
module(320, 586, 200, 52, "Strong view", "blue")
path([(258, yT), (320, yT)])
dot(290, yT)
path([(290, yT), (290, 522), (320, 522)])
path([(258, 612), (320, 612)])


def network(y0, title, badge_label, badge_fill, dashed):
    rect(600, y0, 580, 156, "white", "blue_e" if not dashed else "grey_e", r=12, lw=1.6,
         dash="7 5" if dashed else None)
    text(624, y0 + 34, title, 26, "bold", anchor="start")
    badge(1180 - 16 - 150, y0 + 18, 150, badge_label, badge_fill)
    yc = y0 + 103
    module(620, yc - 29, 165, 58, ["Shared 2D", "encoder"], "blue", size=20)
    module(805, yc - 29, 80, 58, "CRF", "green", size=21)
    module(905, yc - 29, 130, 58, "MERGE-pos", "apr2", size=20, weight="bold")
    module(1055, yc - 29, 109, 58, ["Decoder", "+ head"], "lav", size=20)
    for a, b in ((785, 805), (885, 905), (1035, 1055)):
        path([(a, yc), (b, yc)])
    return yc


network(92, "EMA teacher  *f*_{θ′}", "Stop gradient", "grey", True)
network(482, "Student  *f*_{θ}", "Trainable", "blue", False)
path([(520, yT), (620, yT)])
path([(520, 523), (560, 523), (560, yS), (620, yS)])
path([(520, 612), (560, 612), (560, yS)], arrow=False)

# reference slices: case slice r plus the target's neighbours i-1 / i+1, all in the same case
rect(330, 276, 222, 178, "white", "apr_e", r=10)
text(441, 300, "Reference slices", 21, "bold")
triplet(363, 318, card_w=44, card_h=56, gap=10, styles=[CASE, NEIGH, NEIGH])
for i, s in enumerate(("*r*", "*x*_{i−1}", "*x*_{i+1}")):
    text(385 + i * 54, 394, s, 20, color="muted")
text(441, 428, "same case", 19, color="muted")
module(596, 324, 222, 82, [("Frozen A", 23, "bold"), ("ContextUNet", 19, "normal")], "grey", gap=28)
snowflake(624, 365, 13)
path([(552, 365), (596, 365)], "apr_l")
rect(878, 337, 184, 56, "apr", "apr_e", r=9)
bank_icon(892, 344)
text(984, 365, "Merged bank", 20, "bold")
path([(818, 365), (878, 365)], "apr_l")
text(848, 346, "*P*", 21, color="apr_l")
path([(441, 454), (441, 470), (918, 470), (918, 393)], "apr_l")
text(680, 456, "images", 19, color="apr_l")
path([(BUS, 337), (BUS, 224)], "apr_l")
path([(BUS, 393), (BUS, 556)], "apr_l")

# EMA
path([(1105, 482), (1105, 250)], "frost", lw=1.8, dash="6 5")
text(1120, 365, "EMA update", 21, anchor="start", color="muted")

# teacher outputs
module(1232, yT - 26, 104, 52, "*p*^{t}_{u}", "white", size=24, edge="blue_e")
path([(1180, yT), (1232, yT)])
module(1384, yT - 32, 170, 64, ["Target", "CutMix *M*"], "blue", size=21)
path([(1336, yT), (1384, yT)])
module(1604, yT - 30, 230, 60, "Confidence filter", "blue", size=22)
path([(1554, yT), (1604, yT)])

# student outputs
module(1232, 494, 104, 52, "*p*^{s}_{u}", "white", size=24, edge="blue_e")
module(1232, 576, 104, 52, "*p*^{s}_{l}", "white", size=24, edge="blue_e")
dot(1206, yS)
path([(1180, yS), (1206, yS), (1206, 520), (1232, 520)])
path([(1206, yS), (1206, 602), (1232, 602)])

# losses
module(1604, 334, 230, 64, ["Unsupervised loss", "Masked CE"], "rose", size=21)
module(1604, 570, 230, 64, ["Supervised loss", "0.5 CE + 0.5 Dice"], "rose", size=21)
path([(1719, yT + 30), (1719, 334)])
text(1740, 266, "*ŷ*_{u}", 23, anchor="start")
path([(1336, 520), (1566, 520), (1566, 366), (1604, 366)])
path([(1336, 602), (1604, 602)])
module(1862, 579, 96, 46, "*y*_{l}", "grey", size=23)
path([(1862, 602), (1834, 602)])

# footer
rect(48, 672, 260, 36, "white", "panel", r=8)
text(178, 690, "*M*: shared CutMix mask", 20, color="muted")
text(890, 690, "*L* = *L*_{sup} + *λ*(*t*) *L*_{u}", 26)

# ================================================================ panel (b)
panel(20, 740, 1160, 540, "(b)  Reference-conditioned ContextUNet", "Student & teacher")
rows = [880, 938, 996, 1054, 1180]
lane = 1117
bh = 42
for x, label in ((390, "Shared encoder"), (610, "Fusion"), (780, "MERGE-pos"), (950, "Decoder")):
    text(x, 832, label, 21, "bold")
sizes = ["224²", "112²", "56²", "28²", "14²"]
for k, y in enumerate(rows):
    rect(280, y - bh / 2, 220, bh, "blue")
    text(296, y, f"E{k} · {sizes[k]}", 20, anchor="start")
    for j in range(3):
        rect(430 + j * 21, y - 8, 16, 16, "blue2" if j == 1 else "white", "blue_e", r=3, lw=1)
    if k < 4:
        path([(330, y + bh / 2), (330, rows[k + 1] - bh / 2)])
fusion = ["Center only", "Center only", "CRF2", "CRF3", "CRF4"]
for k, y in enumerate(rows):
    fill = "blue" if k < 2 else "green"
    module(540, y - bh / 2, 140, bh, fusion[k], fill, size=20, weight="normal" if k < 2 else "bold")
    path([(500, y), (540, y)])
for k, y in enumerate(rows[:4]):
    module(900, y - bh / 2, 100, bh, f"D{k}", "lav", size=21, weight="bold")
    if k < 3:
        path([(950, rows[k + 1] - bh / 2), (950, y + bh / 2)])
for k in range(3):
    path([(680, rows[k]), (900, rows[k])])
for y in rows[3:]:
    module(708, y - bh / 2, 144, bh, "MERGE-pos", "apr2", size=20, weight="bold")
    path([(680, y), (708, y)])
path([(852, rows[3]), (900, rows[3])])
path([(852, rows[4]), (950, rows[4]), (950, rows[3] + bh / 2)])
rect(356, lane - 21, 334, 42, "apr", "apr_e", r=9)
bank_icon(368, lane - 18, s=10, gap=2)
text(533, lane, "Shared mask encoder  (*r*, *x*_{i±1})", 19)
dot(780, lane, "apr_l")
path([(690, lane), (780, lane)], "apr_l", arrow=False)
path([(780, lane), (780, rows[3] + bh / 2)], "apr_l")
path([(780, lane), (780, rows[4] - bh / 2)], "apr_l")
text(795, lane - 20, "*V*", 19, anchor="start", color="apr_l")
text(795, lane + 21, "*V*", 19, anchor="start", color="apr_l")
module(1032, rows[0] - 26, 96, 52, ["1 × 1", "head"], "lav", size=19)
path([(1000, rows[0]), (1032, rows[0])])
spine(1046, 960, 68, 112, seg=True)
path([(1080, rows[0] + 26), (1080, 960)])
text(1080, 1100, "20-class", 20, color="muted")
text(1080, 1124, "center mask", 20, color="muted")
triplet(48, 972, card_w=56, card_h=72, gap=10, labels=["*x*_{i−1}", "*x*_{i}", "*x*_{i+1}"])
for i in range(3):
    path([(76 + i * 66, 972), (76 + i * 66, 948)], arrow=False)
path([(76, 948), (208, 948)], arrow=False)
path([(142, 948), (142, 916), (256, 916), (256, rows[0]), (280, rows[0])])
text(142, 1092, "Shared weights", 20, color="muted")
text(680, 1244, "CRF: center-residual fusion", 20, color="muted")
text(390, 1244, "Five feature scales", 20, color="muted")

# ================================================================ panel (c)
panel(1196, 740, 784, 540, "(c)  MERGE-pos reference attention", "at 1/8 and 1/16")
yQ, yK, yV = 884, 972, 1064
X0, X1 = 1220, 1330          # input chips
B0, B1 = 1350, 1500          # boxes
JQ, JE = 1522, 1558          # Q sum / source-embedding sum
A0, A1 = 1594, 1772          # attention block
O0, O1 = 1796, 1944          # output column
module(X0, yQ - 24, X1 - X0, 48, "*F*_{ℓ}", "green", size=23)
module(X0, yK - 24, X1 - X0, 48, "SI  *s*", "grey", size=22)
module(X0, yV - 30, X1 - X0, 60, [("*r*, *x*_{i±1}", 20, "normal"), ("+ *P*", 19, "normal")], "apr", gap=24)
module(B0, yQ - 26, B1 - B0, 52, "LN + Linear", "blue", size=20)
module(B0, yK - 26, B1 - B0, 52, "Sinusoidal PE", "grey", size=19)
module(B0, yV - 30, B1 - B0, 60, ["Mask encoder", "+ Linear"], "apr", size=19, gap=24)
for y in (yQ, yK, yV):
    path([(X1, y), (B0, y)], "apr_l" if y == yV else "line")
plus(JQ, yQ)
path([(B1, yQ), (JQ - 12, yQ)], arrow=False)
dot(JQ, yK)
path([(B1, yK), (JE - 12, yK)], arrow=False)
path([(JQ, yK), (JQ, yQ + 12)])
path([(JQ + 12, yQ), (A0, yQ)])
plus(JE, yK)
path([(JE + 12, yK), (A0, yK)])
module(JE - 24, 1004, 48, 30, "*e*_{src}", "gold", size=18)
path([(JE, 1004), (JE, yK + 12)])
path([(B1, yV), (A0, yV)], "apr_l")
text((JQ + 12 + A0) / 2, yQ - 16, "*Q*", 19, color="muted")
text((JE + 12 + A0) / 2, yK - 16, "*K*", 19, color="muted")
text(1520, yV - 16, "*V*", 19, color="apr_l")
rect(A0, 852, A1 - A0, 240, "apr", "apr_e", r=10)
text((A0 + A1) / 2, 890, "SI-window", 21, "bold")
text((A0 + A1) / 2, 916, "attention", 21, "bold")
text((A0 + A1) / 2, 968, "|Δ*s*| ≤ *w*", 20)
text((A0 + A1) / 2, 1002, "one softmax", 19, color="muted")
text((A0 + A1) / 2, 1028, "4 heads", 19, color="muted")
text((A0 + A1) / 2, 1054, "+ row bias", 19, color="muted")
OC = (O0 + O1) / 2
module(O0, 946, O1 - O0, 52, "1 × 1 conv", "blue", size=20)
module(O0, 1030, O1 - O0, 60, [("× tanh(*g*)", 20, "normal"), ("*g* = 0 at init", 18, "normal")], "apr", gap=24)
path([(A1, yK), (O0, yK)])
path([(OC, 998), (OC, 1030)])
plus(OC, 1140)
path([(OC, 1090), (OC, 1128)])
path([((X0 + X1) / 2, yQ - 24), ((X0 + X1) / 2, 832), (1964, 832), (1964, 1140), (OC + 12, 1140)])
path([(OC, 1152), (OC, 1186)])
text(OC, 1206, "*F*^{′}_{ℓ}", 24)
text(OC, 1238, "to decoder", 19, color="muted")

# illustration: one SI band read across the merged bank
gy, cell = 1134, 12
text(1236, 1124, "SI", 19, "bold", color="muted")
path([(1236, 1250), (1236, 1140)], "line", lw=1.5)


def grid(x0, band_fill=None, band_edge="blue_e", query=False):
    for i in range(7):
        d = abs(i - 3)
        for j in range(5):
            if query:
                fill = f'fill="{C["blue_e"] if (i == 3 and j == 2) else C["white"]}"'
            elif d <= 2:
                fill = f'fill="{C[band_fill]}" fill-opacity="{[0.95, 0.62, 0.34][d]}"'
            else:
                fill = f'fill="{C["white"]}"'
            out.append(f'<rect x="{x0 + j*cell}" y="{gy + i*cell}" width="{cell}" height="{cell}" '
                       f'{fill} stroke="{C[band_edge]}" stroke-width="0.9"/>')


qx0, r0, n0, n1 = 1256, 1378, 1456, 1534
grid(qx0, query=True)
grid(r0, "apr_e", "apr_e")
grid(n0, "gold_e", "gold_e")
grid(n1, "gold_e", "gold_e")
# dashed outline: the band rows of all three sources share one softmax
out.append(f'<rect x="{r0 - 5}" y="{gy + cell - 4}" width="{n1 + 5*cell - r0 + 10}" height="{5*cell + 8}" '
           f'rx="5" fill="none" stroke="{C["apr_l"]}" stroke-width="1.3" stroke-dasharray="4 3"/>')
qx, qy = qx0 + 2.5 * cell + 6, gy + 3.5 * cell
for i in range(1, 6):
    out.append(f'<path d="M{qx:.1f},{qy:.1f} L{r0 - 7:.1f},{gy + (i + .5) * cell:.1f}" '
               f'stroke="{C["apr_l"]}" stroke-width="1.1" fill="none"/>')
text(qx0 + 2.5 * cell, gy + 7 * cell + 22, "query", 19, color="muted")
text(r0 + 2.5 * cell, gy + 7 * cell + 22, "*r*", 20, color="muted")
text(n0 + 2.5 * cell, gy + 7 * cell + 22, "*x*_{i−1}", 20, color="muted")
text(n1 + 2.5 * cell, gy + 7 * cell + 22, "*x*_{i+1}", 20, color="muted")
bx = n1 + 5 * cell + 9
out.append(f'<path d="M{bx},{gy + cell} h6 V{gy + 6*cell} h-6" fill="none" stroke="{C["muted"]}" stroke-width="1.4"/>')
text(bx + 13, gy + 3.5 * cell, "± *w*", 19, anchor="start", color="muted")
text(1664, 1140, "Keys: SI + source", 19, anchor="start", color="muted")
text(1664, 1170, "*e*_{src} = 0 at init", 19, anchor="start", color="muted")
text(1664, 1200, "*w* = 2 at 1/8", 19, anchor="start", color="muted")
text(1664, 1230, "*w* = 1 at 1/16", 19, anchor="start", color="muted")

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="{FONT}">\n<defs>{"".join(markers)}</defs>\n'
       f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>\n' + "\n".join(out) + "\n</svg>\n")
(OUT / "mergepos_main.svg").write_text(svg, encoding="utf-8")
print(f"wrote {OUT / 'mergepos_main.svg'} ({len(svg)} bytes)")
