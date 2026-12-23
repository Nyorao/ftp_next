"""Editable SVG main figure for LevelKey-K2 (arm ID JOINT-pos-TA-K2), 2026-12-23.

K2 = K0 (JOINT-pos-TA with reference_sampling: fixed, i.e. the case slice r is
the frozen-A max-canal slice in training too) + a RowMixer in the case branch
at E3 (1/8). The position-key attention w0 of each head keeps its mass per SI
row; inside each row a gate g moves part of that mass to AP positions whose
frozen-BiomedCLIP tissue response matches the query (s = Q.K / 0.1). Query
fields come from the target slice (zero-shot name 48 mm + attribute 12 mm),
key fields from r (name 48/96 mm, attribute 12 mm, supervised-aligned
relation 96 mm). No loss acts on w or g. E4 and the neighbour branch are
unchanged.

Started from ../levelkey_main_20261214/gen_levelkey_figure.py: (a) adds the
frozen BiomedCLIP row fields and the fixed r, (b) marks the E3 case block,
(c) is the K2 mechanism, (d) adds BiomedCLIP to both lanes. Every block is
drawn from the code paths in README.md. Standard library only.
"""
from pathlib import Path
import math
import re

OUT = Path(__file__).resolve().parent
W, H = 2000, 1876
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
    # K2 row semantics (frozen BiomedCLIP fields, row mixer) = plum
    "sem": "#F7E9F3", "sem2": "#EFD3E7", "sem_e": "#C58BB6", "sem_l": "#A35E93",
    "grey": "#F2F4F7", "grey_e": "#AEB9C4", "frost": "#8EA9C2",
    "white": "#FFFFFF",
}
EDGE = {"blue": "blue_e", "blue2": "blue_e", "green": "green_e", "lav": "lav_e",
        "rose": "rose_e", "apr": "apr_e", "apr2": "apr_e", "gold": "gold_e", "gold2": "gold_e",
        "teal": "teal_e", "teal2": "teal_e", "sem": "sem_e", "sem2": "sem_e", "grey": "grey_e", "white": "panel"}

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
for name in ("line", "apr_l", "gold_l", "teal_l", "sem_l", "frost", "ink"):
    markers.append(f'<marker id="ah-{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7.5" '
                   f'markerHeight="7.5" orient="auto-start-reverse"><path d="M0,1 L10,5 L0,9 z" '
                   f'fill="{C[name]}"/></marker>')

CASE = ("apr2", "apr_e")
NEIGH = ("gold", "gold_e")
ANCHOR = ("teal2", "teal_e")

# ================================================================ panel (a)
panel(20, 20, 1960, 700, "(a)  Semi-supervised training with a frozen reference source and a tissue anchor",
      "Inference: EMA teacher + frozen A + frozen BiomedCLIP")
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
    if not dashed:
        text(970, yc + 44, "both nets: + K2 at E3", 16, color="sem_l")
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
text(441, 428, "*r* fixed · aligned to *x*_{i}", 19, color="muted")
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
text(862, 456, "images", 19, color="apr_l")
# K2: frozen BiomedCLIP row fields (query from x_i, key from r) into the case branch
rect(596, 412, 222, 40, "sem")
text(720, 432, "Frozen BiomedCLIP", 19, "bold")
snowflake(614, 432, 9)
path([(552, 432), (596, 432)])
path([(818, 432), (884, 432), (884, 393)], "sem_l")
text(851, 417, "*Q*, *K*", 17, color="sem_l")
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
panel(20, 740, 1160, 580, "(b)  Reference-conditioned ContextUNet", "Student & teacher")
out.append('<g transform="translate(0,20)">')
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
    k2 = y == rows[3]
    if k2:
        rect(703, y - bh / 2 - 5, 154, bh + 10, "white", "sem_l", r=12, lw=2.2, opacity=0)
    text(780, y, "Ref. attn + K2" if k2 else "Ref. attention", 18 if k2 else 19, "bold")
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
text(640, 1250, "CRF: center-residual fusion", 20, color="muted")
text(960, 1250, "K2: E3 case branch only, see (c)", 20, color="sem_l")

out.append("</g>")
# ================================================================ panel (c)
panel(1196, 740, 784, 580, "(c)  K2: row-semantic case attention", "E3 (1/8) only")
out.append('<g transform="translate(0,36)">')
C1, C2, C3, C4 = (1216, 1426), (1446, 1540), (1560, 1748), (1768, 1958)
# band A: frozen BiomedCLIP fields -> beta mix -> Q_i, K_j -> semantic match
module(C1[0], 782, C1[1] - C1[0], 56, [("Query fields, *x*_{i}", 17, "bold"), ("N48 + A12, zero-shot", 16, "normal")],
       "sem", gap=22)
module(C1[0], 850, C1[1] - C1[0], 72, [("Key fields, *r*", 17, "bold"), ("N48/96 + A12", 16, "normal"),
                                       ("+ R96 (supervised-aligned)", 16, "normal")], "sem", gap=21)
module(C2[0], 782, C2[1] - C2[0], 56, [("*β*-mix", 17, "normal"), ("→ *Q*_{i}", 17, "normal")], "sem2", gap=22)
module(C2[0], 850, C2[1] - C2[0], 72, [("*β*-mix", 17, "normal"), ("→ *K*_{j}", 17, "normal")], "sem2", gap=22)
path([(C1[1], 810), (C2[0], 810)], "sem_l")
path([(C1[1], 886), (C2[0], 886)], "sem_l")
module(C3[0], 782, C3[1] - C3[0], 140, [("Semantic match", 18, "bold"), ("*s*_{ij} = *Q*_{i} · *K*_{j} / 0.1", 17, "normal"),
                                        ("*P*^{s}: softmax over AP", 16, "normal"), ("inside each SI row", 16, "normal")],
       "sem", gap=27)
path([(C2[1], 810), (C3[0], 810)], "sem_l")
path([(C2[1], 886), (C3[0], 886)], "sem_l")
# row redistribution (tall, right column)
rect(C4[0], 782, C4[1] - C4[0], 274, "sem2", "sem_l", r=10, lw=2.0)
cx4 = (C4[0] + C4[1]) / 2
for k, (s, sz, wt) in enumerate((("Redistribute", 18, "bold"), ("within each row", 16, "normal"),
                                 ("*w*_{ij} = *m*_{ir} [ (1−*g*_{ir}) *P*^{0}_{ij}", 15.5, "normal"),
                                 ("+ *g*_{ir} *P*^{s}_{ij} ]", 15.5, "normal"))):
    text(cx4, 836 + 28 * k, s, sz, wt)
for k, s in enumerate(("row mass *m*_{ir} kept", "per head; *g* shared", "across the 4 heads")):
    text(cx4, 966 + 24 * k, s, 15.5, color="muted")
path([(C3[1], 851), (C4[0], 851)], "sem_l")
# band B: E3 CRF features -> position attention (w0, m) and row gate g
yB0, yB1 = 960, 1056
yBc = (yB0 + yB1) / 2
module(1216, yBc - 25, 74, 50, "*F*_{3}", "green", size=22)
module(1310, yB0, 210, yB1 - yB0, [("Position attention", 17, "bold"), ("*K*: SI only, |Δ*s*| ≤ 2", 16, "normal"),
                                   ("4 heads → *w*^{0}, *m*", 16, "normal")], "apr", gap=25)
module(C3[0], yB0, C3[1] - C3[0], yB1 - yB0, [("Row gate *g*_{ir}", 17, "bold"),
                                              ("σ(Lin[*F*, max *Q*]", 16, "normal"),
                                              ("+ *γ* · log evidence)", 16, "normal")], "sem", gap=25)
path([(1290, yBc), (1310, yBc)])
path([(1253, yBc - 25), (1253, 940), (1600, 940), (1600, yB0)])
path([(1700, 922), (1700, yB0)], "sem_l")
text(1708, 941, "evidence", 15, anchor="start", color="sem_l")
path([(C3[1], 1008), (C4[0], 1008)], "sem_l")
path([(1415, yB1), (1415, 1074), (1800, 1074), (1800, 1056)], "apr_l")
text(1520, 1090, "*w*^{0}, *m*", 16, color="apr_l")
# output: unchanged value path of the case branch
module(1838, 1096, 120, 52, [("Σ_{j} *w*_{ij} *V*_{j}", 17, "normal"), ("as in base", 14, "normal")], "white",
       edge="apr_e", gap=21)
path([(1898, 1056), (1898, 1096)])

# schematic: one SI row of r through a disc; the query is a disc pixel
cells = ["bg", "disc", "disc", "disc", "canal", "bg", "bg"]
fills = {"bg": "#FFFFFF", "disc": "#BFE1D2", "canal": "#9DBBE3"}
before = [1] * 7
after = [0.45, 2.2, 2.2, 2.2, 0.45, 0.45, 0.45]
cw, base_y = 20, 1232
for x0, heights, label, col in ((1232, before, "position only (K0)", "apr_e"),
                                (1424, after, "K2, query in disc", "sem_e")):
    text(x0 + 3.5 * cw, 1116, label, 16, color="muted")
    for i, (cell, hgt) in enumerate(zip(cells, heights)):
        x = x0 + i * cw
        out.append(f'<rect x="{x + 3}" y="{base_y - 8 - 22 * hgt:.1f}" width="{cw - 6}" height="{22 * hgt:.1f}" '
                   f'fill="{C[col]}" fill-opacity="0.75"/>')
        out.append(f'<rect x="{x}" y="{base_y}" width="{cw}" height="{cw - 6}" fill="{fills[cell]}" '
                   f'stroke="{C["grey_e"]}" stroke-width="0.9"/>')
    text(x0 + 3.5 * cw, base_y + 32, "AP →  (same row mass)", 14, color="muted")
for k, s in enumerate(("No loss on *w* or *g*", "*g* = σ(−1) ≈ 0.27 at init",
                       "Gate tanh(*g*_{1}) = 0 at init", "E4 and neighbor branch unchanged",
                       "*r* fixed in training and test")):
    text(1612, 1122 + 26 * k, s, 17, anchor="start", color="muted")

out.append("</g>")
# ================================================================ panel (d)
out.append('<g transform="translate(0,40)">')
panel(20, 1300, 1960, 516, "(d)  Data path in training and at deployment",
      "Training: cached frozen-A *P* and row fields   ·   Test: A and BiomedCLIP run once per volume")


def step(x, y, w, h, title, lines, fill, dash=None, edge=None):
    items = [(title, 20, "bold")] + [(s, 18, "normal") for s in lines]
    module(x, y, w, h, items, fill, edge=edge, dash=dash, gap=24)


# lane 1: training data, the frozen-A cache and the row-field cache
y1, h1 = 1396, 108
c1 = y1 + h1 / 2
text(48, 1378, "Training: frozen-A probabilities and BiomedCLIP row fields are cached, then warped with each target",
     20, "bold", anchor="start", color="muted")
step(48, y1, 190, h1, "Slice PNGs", ["gray8, from MHA"], "grey")
step(272, y1, 214, h1, "Resize to 224²", ["image bilinear", "label nearest"], "blue")
step(520, y1, 228, h1, "Augment", ["rot ±10°, scale, shift", "p 0.7; then z-score"], "blue")
module(782, y1 + 24, 120, h1 - 48, [("*x*_{l}, *y*_{l}, *x*_{u}", 18, "normal"), ("to (a)", 18, "normal")],
       "white", edge="blue_e", gap=24)
step(940, y1, 200, h1, "Frozen A", ["same seed and split", "z-score, no augment"], "grey")
snowflake(958, y1 + 18, 10)
step(1174, y1, 200, h1, "Probability cache", ["20-class *P*, FP16", "train + valid"], "white", edge="grey_e")
rect(1408, y1, 372, h1, "white", "grey_e", r=9)
for k, (fill, edge, s) in enumerate((("apr2", "apr_e", "*r*: fixed, max A canal area"),
                                     ("gold2", "gold_e", "*x*_{i±1}: zero outside the volume"),
                                     ("teal2", "teal_e", "*x*_{i}: tissue *τ*(*P*_{i}) → anchor"),
                                     ("sem2", "sem_e", "*Q* of *x*_{i}, *K* of *r*: BiomedCLIP cache"))):
    yy = c1 - 36 + 24 * k
    rect(1420, yy - 7, 14, 14, fill, edge, r=3, lw=1.1)
    text(1444, yy, s, 18, anchor="start")
module(1812, y1 + 24, 146, h1 - 48, [("same affine", 18, "normal"), ("as *x*_{i} → (a)", 18, "normal")],
       "white", edge="blue_e", gap=24)
for a, b in ((238, 272), (486, 520), (748, 782), (1140, 1174), (1374, 1408), (1780, 1812)):
    path([(a, c1), (b, c1)])
path([(379, y1 + h1), (379, y1 + h1 + 20), (920, y1 + h1 + 20), (920, c1), (940, c1)])

out.append(f'<path d="M48,1542 H1958" stroke="{C["panel"]}" stroke-width="1.4" stroke-dasharray="6 5"/>')

# lane 2: deployment (one volume)
y2, h2 = 1580, 92
c2 = y2 + h2 / 2
text(48, 1562, "Deployment: frozen A and BiomedCLIP run once per volume, then LevelKey-K2 slice by slice; "
     "the edge refiner is optional", 20, "bold", anchor="start", color="muted")
step(48, y2, 196, h2, "Native MHA", ["canonical", "(AP, SI) slices"], "grey")
step(284, y2, 184, h2, "Each slice", ["gray8 → 224²", "z-score"], "blue")
step(508, y2, 190, h2, "Frozen A", ["whole volume", "*P* rounded to FP16"], "grey")
snowflake(526, y2 + 18, 10)
split_box(738, y2, 226, h2, left=("apr", "apr_e"), right=("gold", "gold_e"))
for k, (s, sz, wt) in enumerate((("Reference banks", 20, "bold"), ("*r* = max A canal area", 18, "normal"),
                                 ("*P*_{r}, *P*_{i±1}", 18, "normal"))):
    text(851, c2 - 24 + 24 * k, s, sz, wt)
step(1004, y2, 186, h2, "LevelKey-K2", ["EMA teacher", "per slice, 224²"], "blue2")
step(1230, y2, 236, h2, "To native grid (V7)", ["linear on softmax,", "then argmax"], "lav")
step(1506, y2, 172, h2, "Label map", ["20 classes,", "native MHA"], "white", edge="blue_e")
step(1718, y2, 240, h2, "Edge refiner", ["optional, post-hoc", "±2 mm band, tissue only"], "white",
     dash="7 5", edge="grey_e")
for a, b in ((244, 284), (468, 508), (698, 738), (964, 1004), (1190, 1230), (1466, 1506)):
    path([(a, c2), (b, c2)])
path([(1678, c2), (1718, c2)], dash="6 5")
path([(376, y2 + h2), (376, y2 + h2 + 22), (1060, y2 + h2 + 22), (1060, y2 + h2)])
text(736, y2 + h2 + 42, "*x*_{i−1}, *x*_{i}, *x*_{i+1}", 18, color="muted")
# BiomedCLIP reads the native canonical plane (physical crops), not the 224 grid
step(508, 1740, 456, 60, "Frozen BiomedCLIP", [], "sem")
snowflake(526, 1758, 10)
path([(146, y2 + h2), (146, 1770), (508, 1770)], "sem_l")
path([(964, 1770), (1130, 1770), (1130, y2 + h2)], "sem_l")
text(1140, 1736, "28² fields: *Q* of each *x*_{i}, *K* of *r*", 17, anchor="start", color="sem_l")
text(327, 1754, "native plane, 12/48/96 mm crops", 16, color="sem_l")

out.append('</g>')
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="{FONT}">\n<defs>{"".join(markers)}</defs>\n'
       f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>\n' + "\n".join(out) + "\n</svg>\n")
(OUT / "levelkey_k2_main.svg").write_text(svg, encoding="utf-8")
print(f"wrote {OUT / 'levelkey_k2_main.svg'} ({len(svg)} bytes)")
