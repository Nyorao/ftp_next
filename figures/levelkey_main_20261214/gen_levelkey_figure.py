"""Editable SVG main figure for LevelKey (arm ID JOINT-pos-TA), 2026-12-14 survey.

JOINT-pos-TA = JOINT-pos (`reference_sources: case_neighbors`) + F1 tissue
anchor (`pseudo_anchor: tissue`). Two independent reference branches (case
slice r; the target's neighbours i-1/i+1), each with its own mask encoder,
attention and gate, both residuals added to the same CRF output. Keys are SI
positions only. The anchor only changes the unlabeled loss.

Started from ../levelkey_main_20261209/gen_levelkey_figure.py after the
2026-12-14 code survey: panel (d) adds the data path (frozen-A cache in
training; frozen A + LevelKey + V7 upsampling at deployment; optional edge
refiner), panel (a) marks the frozen A as cached and adds the pseudo-label
thresholds, (b)/(c) use paper names instead of the arm ID and (c) states
that keys are equal along AP. Every block is drawn from the code paths listed
in README.md. Run with any Python 3 (no third-party packages); render.js
exports PNG/PDF with Chromium.
"""
from pathlib import Path
import math
import re

OUT = Path(__file__).resolve().parent
W, H = 2000, 1730
FONT = "Helvetica, Arial, 'Liberation Sans', sans-serif"

C = {
    "ink": "#344557", "muted": "#5F7183", "line": "#7F90A0", "panel": "#D8E1E9",
    "blue": "#EAF1F9", "blue2": "#D6E5F3", "blue_e": "#96B1CA",
    "green": "#E7F2EC", "green_e": "#A1B9AC",
    "lav": "#EEEAF7", "lav_e": "#B2A5CD",
    "rose": "#FBE9EC", "rose_e": "#D9A7B0",
    # case branch (slice r) = apricot, neighbour branch (slices i-1, i+1) = gold
    "apr": "#FDEDE1", "apr2": "#FBDCC6", "apr_e": "#E0A982", "apr_l": "#D39A70",
    "gold": "#FBF2DA", "gold2": "#F8E8BE", "gold_e": "#D8BA72", "gold_l": "#C29F50",
    # F1 tissue anchor (frozen A on the target slice x_i, keep mask k) = teal
    "teal": "#E3F3F1", "teal2": "#C8E9E4", "teal_e": "#6DB2A8", "teal_l": "#3E9488",
    "grey": "#F2F4F7", "grey_e": "#AEB9C4", "frost": "#8EA9C2",
    "white": "#FFFFFF",
}
EDGE = {"blue": "blue_e", "blue2": "blue_e", "green": "green_e", "lav": "lav_e",
        "rose": "rose_e", "apr": "apr_e", "apr2": "apr_e", "gold": "gold_e", "gold2": "gold_e",
        "teal": "teal_e", "teal2": "teal_e", "grey": "grey_e", "white": "panel"}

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


def split_box(x, y, w, h, left=("apr2", "apr_e"), right=("gold2", "gold_e"), r=9, lw=1.4, divider=False):
    """Box whose left half is the case branch and right half the neighbour branch."""
    m = x + w / 2
    for (fill, edge), side in ((left, 0), (right, 1)):
        xo, sx = (x, 1) if side == 0 else (x + w, -1)
        d = (f"M{m:.1f},{y:.1f} H{xo + sx*r:.1f} Q{xo:.1f},{y:.1f} {xo:.1f},{y + r:.1f} "
             f"V{y + h - r:.1f} Q{xo:.1f},{y + h:.1f} {xo + sx*r:.1f},{y + h:.1f} H{m:.1f}")
        out.append(f'<path d="{d} Z" fill="{C[fill]}" stroke="none"/>')
        out.append(f'<path d="{d}" fill="none" stroke="{C[edge]}" stroke-width="{lw}" stroke-linejoin="round"/>')
    if divider:
        out.append(f'<path d="M{m:.1f},{y:.1f} V{y + h:.1f}" stroke="{C[right[1]]}" stroke-width="{lw}"/>')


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


def badge(x, y, w, label, fill="blue", h=30, size=19):
    rect(x, y, w, h, fill, r=7, lw=1.2)
    text(x + w / 2, y + h / 2, label, size, color="muted")


def panel(x, y, w, h, title, tag=None):
    rect(x, y, w, h, "white", "panel", r=16, lw=1.6)
    text(x + 28, y + 44, title, 30, "bold", anchor="start")
    if tag:
        text(x + w - 26, y + 44, tag, 21, anchor="end", color="muted")


markers = []
for name in ("line", "apr_l", "gold_l", "teal_l", "frost", "ink"):
    markers.append(f'<marker id="ah-{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7.5" '
                   f'markerHeight="7.5" orient="auto-start-reverse"><path d="M0,1 L10,5 L0,9 z" '
                   f'fill="{C[name]}"/></marker>')

CASE = ("apr2", "apr_e")
NEIGH = ("gold", "gold_e")
ANCHOR = ("teal2", "teal_e")

# ================================================================ panel (a)
panel(20, 20, 1960, 700, "(a)  Semi-supervised training with a frozen reference source and a tissue anchor",
      "Inference: EMA teacher + frozen A")
yT, yS = 195, 585
BUS_C, BUS_N = 938, 1002     # case / neighbour buses into the two halves of JOINT-pos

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
    split_box(905, yc - 29, 130, 58)
    text(970, yc, "Ref. attn", 20, "bold")
    module(1055, yc - 29, 109, 58, ["Decoder", "+ head"], "lav", size=20)
    for a, b in ((785, 805), (885, 905), (1035, 1055)):
        path([(a, yc), (b, yc)])
    return yc


network(92, "EMA teacher  *f*_{θ′}", "Stop gradient", "grey", True)
network(482, "Student  *f*_{θ}", "Trainable", "blue", False)
path([(520, yT), (620, yT)])
path([(520, 523), (560, 523), (560, yS), (620, yS)])
path([(520, 612), (560, 612), (560, yS)], arrow=False)

# frozen-A inputs, all in the same case and in the target affine: case slice r and the
# target's neighbours i-1 / i+1 (reference branches), and the target slice x_i (tissue anchor)
rect(330, 276, 222, 178, "white", "grey_e", r=10)
text(441, 300, "Same-case slices", 21, "bold")
cards = [(342, CASE, "*r*"), (400, NEIGH, "*x*_{i−1}"), (450, ANCHOR, "*x*_{i}"), (500, NEIGH, "*x*_{i+1}")]
for cx, (fill, edge), label in cards:
    spine(cx, 318, 42, 56, fill=fill, edge=edge)
    text(cx + 21, 394, label, 19, color="muted")
text(441, 428, "aligned to *x*_{i}", 19, color="muted")
module(596, 324, 222, 82, [("Frozen A", 23, "bold"), ("cached *P*, see (d)", 19, "normal")], "grey", gap=28)
snowflake(617, 344, 11)
path([(552, 365), (596, 365)])
# two reference inputs, one per branch (no shared bank)
split_box(870, 337, 200, 56, left=("apr", "apr_e"), right=("gold", "gold_e"), divider=True)
text(920, 365, "*r*, *P*_{r}", 20)
text(1020, 365, "*x*_{i±1}, *P*_{i±1}", 19)
path([(818, 365), (870, 365)], "apr_l")
text(844, 346, "*P*", 21, color="apr_l")
path([(441, 454), (441, 470), (904, 470), (904, 393)], "apr_l")
text(680, 456, "images", 19, color="apr_l")
path([(BUS_C, 337), (BUS_C, 224)], "apr_l")
path([(BUS_C, 393), (BUS_C, 556)], "apr_l")
path([(BUS_N, 337), (BUS_N, 224)], "gold_l")
path([(BUS_N, 393), (BUS_N, 556)], "gold_l")

# EMA
path([(1105, 482), (1105, 250)], "frost", lw=1.8, dash="6 5")
text(1120, 365, "EMA update (0.99)", 21, anchor="start", color="muted")

# F1 tissue anchor: frozen-A probabilities of the target slice itself (P_i) run over the
# two buses and the EMA line; a white halo breaks the lines it crosses.
yA = 289                     # anchor row: P_i -> tissue anchor -> keep mask k
AX0, AX1 = 1200, 1366        # tissue anchor box
CX0, CX1 = 1396, 1546        # target CutMix box (routes p^t and k with the same M)
out.append(f'<path d="M790,{yA} H{AX0 - 6}" stroke="#FFFFFF" stroke-width="9" fill="none"/>')
path([(790, 324), (790, yA), (AX0, yA)], "teal_l")
text(866, yA - 17, "*P*_{i}", 21, color="teal_l")

# teacher outputs
module(1232, yT - 26, 104, 52, "*p*^{t}_{u}", "white", size=24, edge="blue_e")
path([(1180, yT), (1232, yT)])
module(AX0, yA - 31, AX1 - AX0, 62, [("Tissue anchor", 19, "bold"), ("*τ*(*p*^{t}) = *τ*(*P*_{i})", 18, "normal")],
       "teal", gap=25)
path([(1284, yT + 26), (1284, yA - 31)])
module(CX0, yT - 32, CX1 - CX0, yA + 31 - (yT - 32), ["Target", "CutMix *M*"], "blue", size=21)
path([(1336, yT), (CX0, yT)])
path([(AX1, yA), (CX0, yA)], "teal_l")
module(1604, yT - 32, 230, 64, [("Confidence filter ∩ *k*", 20, "normal"), ("fg ≥ 0.8, bg ≥ 0.95", 18, "normal")],
       "blue", gap=25)
path([(CX1, yT), (1604, yT)])
path([(CX1, yA), (1640, yA), (1640, yT + 32)], "teal_l")
text(1628, yA - 30, "*k*", 22, anchor="end", color="teal_l")

# student outputs
module(1232, 494, 104, 52, "*p*^{s}_{u}", "white", size=24, edge="blue_e")
module(1232, 576, 104, 52, "*p*^{s}_{l}", "white", size=24, edge="blue_e")
dot(1206, yS)
path([(1180, yS), (1206, yS), (1206, 520), (1232, 520)])
path([(1206, yS), (1206, 602), (1232, 602)])

# losses
module(1604, 334, 230, 64, [("Unsupervised loss", 21, "normal"), ("Masked CE, bg × 0.25", 19, "normal")],
       "rose", gap=25)
module(1604, 570, 230, 64, ["Supervised loss", "0.5 CE + 0.5 Dice"], "rose", size=21)
path([(1719, yT + 32), (1719, 334)])
text(1740, 280, "*ŷ*_{u}", 23, anchor="start")
path([(1336, 520), (1566, 520), (1566, 366), (1604, 366)])
path([(1336, 602), (1604, 602)])
module(1862, 579, 96, 46, "*y*_{l}", "grey", size=23)
path([(1862, 602), (1834, 602)])

# footer
rect(48, 672, 260, 36, "white", "panel", r=8)
text(178, 690, "*M*: shared CutMix mask", 20, color="muted")
rect(322, 672, 404, 36, "white", "panel", r=8)
text(524, 690, "*τ*: tissue (bg / vertebra / canal / disc)", 20, color="muted")
text(890, 690, "*L* = *L*_{sup} + *λ*(*t*) *L*_{u}", 26)
for x0, fill, edge, label in ((1150, "apr2", "apr_e", "case branch  (*r*)"),
                              (1372, "gold2", "gold_e", "neighbor branch  (*x*_{i±1})"),
                              (1676, "teal2", "teal_e", "tissue anchor  (*x*_{i})")):
    rect(x0, 682, 18, 18, fill, edge, r=4, lw=1.2)
    text(x0 + 28, 691, label, 20, anchor="start", color="muted")

# ================================================================ panel (b)
panel(20, 740, 1160, 540, "(b)  Reference-conditioned ContextUNet", "Student & teacher")
rows = [870, 928, 986, 1044, 1190]
bh = 42
lane = (rows[3] + rows[4]) / 2
for x, label in ((390, "Shared encoder"), (610, "Fusion"), (780, "Ref. attention"), (950, "Decoder")):
    text(x, 822, label, 21, "bold")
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
    split_box(708, y - bh / 2, 144, bh)
    text(780, y, "Ref. attention", 19, "bold")
    path([(680, y), (708, y)])
path([(852, rows[3]), (900, rows[3])])
path([(852, rows[4]), (950, rows[4]), (950, rows[3] + bh / 2)])
# two mask encoders, one per branch; each feeds V to both levels
VC, VN = 744, 816
mh = 58
module(596, lane - mh / 2, 176, mh, [("Mask encoder", 18, "normal"), ("*r*, *P*_{r}", 18, "normal")], "apr", gap=23)
module(788, lane - mh / 2, 144, mh, [("Mask encoder", 18, "normal"), ("*x*_{i±1}, *P*_{i±1}", 18, "normal")],
       "gold", gap=23)
for x, col, anchor, dx in ((VC, "apr_l", "end", -8), (VN, "gold_l", "start", 8)):
    path([(x, lane - mh / 2), (x, rows[3] + bh / 2)], col)
    path([(x, lane + mh / 2), (x, rows[4] - bh / 2)], col)
    text(x + dx, (rows[3] + bh / 2 + lane - mh / 2) / 2, "*V*", 18, anchor=anchor, color=col)
    text(x + dx, (lane + mh / 2 + rows[4] - bh / 2) / 2, "*V*", 18, anchor=anchor, color=col)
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
text(390, 1250, "Five feature scales", 20, color="muted")
text(680, 1250, "CRF: center-residual fusion", 20, color="muted")

# ================================================================ panel (c)
panel(1196, 740, 784, 540, "(c)  Position-keyed reference attention", "at 1/8 and 1/16")
X0, X1 = 1216, 1306          # input chips
J = 1326                     # query fan-out
B0, B1 = 1350, 1484          # encoder / query projection boxes
A0, A1 = 1516, 1716          # attention blocks
O0, O1 = 1740, 1846          # output conv + gate
XS = 1888                    # residual sum
yM = 974                     # F_l row
# (branch name, colours, chip lines, V row, Q row, gate label, top/bottom of attention box)
branches = [
    ("Case attention", "apr", "apr_e", "apr_l", ("*r*", "*P*_{r}"), 852, 914, "*g*_{1}", 822, 942),
    ("Neighbor attention", "gold", "gold_e", "gold_l", ("*x*_{i±1}", "*P*_{i±1}"), 1096, 1034, "*g*_{2}", 1006, 1126),
]
module(X0, yM - 24, X1 - X0, 48, "*F*_{ℓ}", "green", size=23)
dot(J, yM)
for name, fill, edge, col, chip, yV, yQ, g, t0, t1 in branches:
    yc = (t0 + t1) / 2
    module(X0, yV - 27, X1 - X0, 54, [(chip[0], 19, "normal"), (chip[1], 19, "normal")], fill, gap=22)
    module(B0, yV - 27, B1 - B0, 54, [("Mask encoder", 18, "normal"), ("+ Linear", 18, "normal")], fill, gap=22)
    module(B0, yQ - 24, B1 - B0, 48, [("LN + Linear", 18, "normal"), ("+ PE", 18, "normal")], "blue", gap=20)
    path([(X1, yV), (B0, yV)], col)
    path([(J, yM), (J, yQ), (B0, yQ)])
    path([(B1, yV), (A0, yV)], col)
    path([(B1, yQ), (A0, yQ)])
    text((B1 + A0) / 2, yV - 14, "*V*", 17, color=col)
    text((B1 + A0) / 2, yQ - 14, "*Q*", 17, color="muted")
    rect(A0, t0, A1 - A0, t1 - t0, fill, edge, r=10)
    ac = (A0 + A1) / 2
    text(ac, yc - 36, name, 19, "bold")
    text(ac, yc - 9, "*K*: SI position", 18)
    text(ac, yc + 15, "|Δ*s*| ≤ *w*", 18)
    text(ac, yc + 39, "4 heads + row bias", 17, color="muted")
    module(O0, yc - 30, O1 - O0, 60, [("1 × 1 conv", 18, "normal"), (f"× tanh({g})", 18, "normal")], fill, gap=24)
    path([(A1, yc), (O0, yc)])
    path([(O1, yc), (XS, yc), (XS, yM + (-12 if yc < yM else 12))], col)
path([(X1, yM), (XS - 12, yM)])
plus(XS, yM)
path([(XS + 12, yM), (1960, yM)])
text(1928, yM - 24, "*F*^{′}_{ℓ}", 24)

# illustration: one query reads the case slice and the two neighbours in two softmaxes
gy, cell = 1152, 11
text(1228, 1140, "SI", 18, "bold", color="muted")
path([(1228, 1236), (1228, 1156)], "line", lw=1.5)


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


r0, qx0, n0, n1 = 1250, 1340, 1430, 1496
grid(r0, "apr_e", "apr_e")
grid(qx0, query=True)
grid(n0, "gold_e", "gold_e")
grid(n1, "gold_e", "gold_e")


def outline(x0, x1, color):
    out.append(f'<rect x="{x0 - 4}" y="{gy + cell - 4}" width="{x1 - x0 + 8}" height="{5*cell + 8}" '
               f'rx="5" fill="none" stroke="{C[color]}" stroke-width="1.3" stroke-dasharray="4 3"/>')


outline(r0, r0 + 5 * cell, "apr_l")              # softmax 1: case slice
outline(n0, n1 + 5 * cell, "gold_l")             # softmax 2: both neighbours
qx, qy = qx0 + 2.5 * cell, gy + 3.5 * cell
for i in range(1, 6):
    yy = gy + (i + .5) * cell
    out.append(f'<path d="M{qx - 6:.1f},{qy:.1f} L{r0 + 5*cell + 6:.1f},{yy:.1f}" '
               f'stroke="{C["apr_l"]}" stroke-width="1.1" fill="none"/>')
    out.append(f'<path d="M{qx + 6:.1f},{qy:.1f} L{n0 - 6:.1f},{yy:.1f}" '
               f'stroke="{C["gold_l"]}" stroke-width="1.1" fill="none"/>')
ly = gy + 7 * cell + 20
text(r0 + 2.5 * cell, ly, "*r*", 19, color="muted")
text(qx0 + 2.5 * cell, ly, "query", 19, color="muted")
text(n0 + 2.5 * cell, ly, "*x*_{i−1}", 19, color="muted")
text(n1 + 2.5 * cell, ly, "*x*_{i+1}", 19, color="muted")
bx = n1 + 5 * cell + 9
out.append(f'<path d="M{bx},{gy + cell} h6 V{gy + 6*cell} h-6" fill="none" stroke="{C["muted"]}" stroke-width="1.4"/>')
text(bx + 13, gy + 3.5 * cell, "± *w*", 18, anchor="start", color="muted")
for k, s in enumerate(("Two separate softmaxes", "Keys: SI position only",
                       "→ equal weight along AP", "*w* = 2 at 1/8, 1 at 1/16",
                       "*g*_{1}, *g*_{2} = 0 at init")):
    text(1640, 1150 + 25 * k, s, 19, anchor="start", color="muted")

# ================================================================ panel (d)
panel(20, 1300, 1960, 410, "(d)  Data path in training and at deployment",
      "Training: cached frozen-A *P*   ·   Test: A runs once per volume")


def step(x, y, w, h, title, lines, fill, dash=None, edge=None):
    items = [(title, 20, "bold")] + [(s, 18, "normal") for s in lines]
    module(x, y, w, h, items, fill, edge=edge, dash=dash, gap=24)


# lane 1: training data and the frozen-A cache
y1, h1 = 1396, 84
c1 = y1 + h1 / 2
text(48, 1378, "Training: frozen-A probabilities are computed once, cached, and warped with each target",
     20, "bold", anchor="start", color="muted")
step(48, y1, 190, h1, "Slice PNGs", ["gray8, from MHA"], "grey")
step(272, y1, 214, h1, "Resize to 224²", ["image bilinear", "label nearest"], "blue")
step(520, y1, 228, h1, "Augment", ["rot ±10°, scale, shift", "p 0.7; then z-score"], "blue")
module(782, y1 + 12, 120, h1 - 24, [("*x*_{l}, *y*_{l}, *x*_{u}", 18, "normal"), ("to (a)", 18, "normal")],
       "white", edge="blue_e", gap=24)
step(940, y1, 200, h1, "Frozen A", ["same seed and split", "z-score, no augment"], "grey")
snowflake(958, y1 + 18, 10)
step(1174, y1, 200, h1, "Probability cache", ["20-class *P*, FP16", "train + valid"], "white", edge="grey_e")
# per-target reads from the cache: case slice r, neighbours i-1/i+1, target slice x_i
rect(1408, y1, 340, h1, "white", "grey_e", r=9)
for k, (fill, edge, s) in enumerate((("apr2", "apr_e", "*r*: random, fg ≥ 10% of case max"),
                                     ("gold2", "gold_e", "*x*_{i±1}: zero outside the volume"),
                                     ("teal2", "teal_e", "*x*_{i}: tissue *τ*(*P*_{i}) → anchor"))):
    yy = c1 - 24 + 24 * k
    rect(1420, yy - 7, 14, 14, fill, edge, r=3, lw=1.1)
    text(1444, yy, s, 18, anchor="start")
module(1782, y1 + 12, 176, h1 - 24, [("same affine as *x*_{i}", 18, "normal"), ("to (a)", 18, "normal")],
       "white", edge="blue_e", gap=24)
for a, b in ((238, 272), (486, 520), (748, 782), (1140, 1174), (1374, 1408), (1748, 1782)):
    path([(a, c1), (b, c1)])
path([(379, y1 + h1), (379, y1 + h1 + 20), (920, y1 + h1 + 20), (920, c1), (940, c1)])

out.append(f'<path d="M48,1518 H1958" stroke="{C["panel"]}" stroke-width="1.4" stroke-dasharray="6 5"/>')

# lane 2: deployment (one volume)
y2, h2 = 1556, 92
c2 = y2 + h2 / 2
text(48, 1538, "Deployment: frozen A runs once per volume, then LevelKey slice by slice; the edge refiner is optional",
     20, "bold", anchor="start", color="muted")
step(48, y2, 196, h2, "Native MHA", ["canonical", "(AP, SI) slices"], "grey")
step(284, y2, 184, h2, "Each slice", ["gray8 → 224²", "z-score"], "blue")
step(508, y2, 190, h2, "Frozen A", ["whole volume", "*P* rounded to FP16"], "grey")
snowflake(526, y2 + 18, 10)
split_box(738, y2, 226, h2, left=("apr", "apr_e"), right=("gold", "gold_e"))
for k, (s, sz, wt) in enumerate((("Reference banks", 20, "bold"), ("*r* = max A canal area", 18, "normal"),
                                 ("*P*_{r}, *P*_{i±1}", 18, "normal"))):
    text(851, c2 - 24 + 24 * k, s, sz, wt)
step(1004, y2, 186, h2, "LevelKey", ["EMA teacher", "per slice, 224²"], "blue2")
step(1230, y2, 236, h2, "To native grid (V7)", ["linear on softmax,", "then argmax"], "lav")
step(1506, y2, 172, h2, "Label map", ["20 classes,", "native MHA"], "white", edge="blue_e")
step(1718, y2, 240, h2, "Edge refiner", ["optional, post-hoc", "±2 mm band, tissue only"], "white",
     dash="7 5", edge="grey_e")
for a, b in ((244, 284), (468, 508), (698, 738), (964, 1004), (1190, 1230), (1466, 1506)):
    path([(a, c2), (b, c2)])
path([(1678, c2), (1718, c2)], dash="6 5")
# the target slice and its neighbours also go straight to LevelKey
path([(376, y2 + h2), (376, y2 + h2 + 22), (1097, y2 + h2 + 22), (1097, y2 + h2)])
text(736, y2 + h2 + 42, "*x*_{i−1}, *x*_{i}, *x*_{i+1}", 18, color="muted")

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="{FONT}">\n<defs>{"".join(markers)}</defs>\n'
       f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>\n' + "\n".join(out) + "\n</svg>\n")
(OUT / "levelkey_main.svg").write_text(svg, encoding="utf-8")
print(f"wrote {OUT / 'levelkey_main.svg'} ({len(svg)} bytes)")
