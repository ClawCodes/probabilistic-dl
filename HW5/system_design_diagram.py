"""Render the prior-auth system diagram as PNG (matplotlib) and editable .drawio XML.

Usage: uv run --with matplotlib python system_design_diagram.py system_design.png system_design.drawio
Coordinates are draw.io-style pixels: origin top-left, y downward.
"""
import sys
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

OUT_PNG, OUT_DRAWIO = sys.argv[1], sys.argv[2]

FONT = "Helvetica"
BOX_FS, EDGE_FS = 12, 10
W, H = 700, 680

# id: (label, x, y, w, h, shape)
NODES = {
    "pr":   ("Patient\nrecords",                10,  20, 90, 60, "rect"),
    "ic":   ("Insurer\ncriteria",               10, 110, 90, 60, "rect"),
    "pa":   ("Peer\nreviewed\narticles",        10, 200, 90, 60, "rect"),
    "db":   ("Vector\ndatabase",               170, 100, 100, 80, "rect"),
    "ret":  ("Retriever",                      340, 100, 100, 80, "rect"),
    "gen":  ("RAG\ngenerator\n(LLM)",          590, 100, 100, 80, "rect"),
    "enc":  ("Embedding\nmodel",               590, 340, 100, 80, "rect"),
    "ens":  ("Deep\nensemble\nclassifiers",    370, 340, 100, 80, "rect"),
    "gate": ("Thresholds\non p̄ and MI",       170, 335, 120, 90, "rhombus"),
    "auto": ("Auto-\napprove",                  10, 500, 100, 60, "rect"),
    "hum":  ("Human\nreviewer",                200, 500, 100, 70, "rect"),
    "dec":  ("Final\ndecision\n(approve/deny)", 365, 500, 110, 70, "rect"),
    "app":  ("Appeal",                         365, 615, 110, 50, "rect"),
}

# (src, dst, both_ends, style); src/dst are a node id or (node id, (x, y)) to pin the endpoint
EDGES = [
    ("pr", ("db", (170, 120)), False, "solid"),
    ("ic", ("db", (170, 140)), False, "solid"),
    ("pa", ("db", (170, 160)), False, "solid"),
    ("db", "ret", True, "solid"),
    ("ret", "gen", False, "solid"),
    ("gen", "enc", False, "solid"),
    ("enc", "ens", False, "solid"),
    ("ens", "gate", False, "solid"),
    ("gate", "auto", False, "solid"),
    ("gate", "hum", False, "solid"),
    ("hum", "dec", False, "solid"),
    ("dec", "app", False, "solid"),
    ("app", "hum", False, "solid"),
    (("dec", (420, 500)), ("ens", (420, 420)), False, "dashed"),
]

# free-standing edge labels: (text, x, y, ha)
LABELS = [
    ("relevant patient\nrecords, articles,\ncriteria", 515, 112, "center"),
    ("answer to criteria with\ncited evidence from\npatient records\nand articles", 632, 260, "right"),
    ("embedding of\n(criterion, evidence,\nanswer)", 530, 352, "center"),
    ("p̄, MI per\ncriterion", 330, 360, "center"),
    ("confident\n& met", 108, 440, "center"),
    ("uncertain\nor not met", 262, 455, "left"),
    ("decisions become\ntraining labels", 428, 460, "left"),
]


def png_text(s):
    return s.replace("p̄", r"$\bar{p}$")


def center(n):
    _, x, y, w, h, _ = NODES[n]
    return x + w / 2, y + h / 2


def clip(n, toward):
    """Point on node n's border along the line from its center toward `toward`."""
    _, x, y, w, h, shape = NODES[n]
    cx, cy = center(n)
    dx, dy = toward[0] - cx, toward[1] - cy
    if shape == "rect":
        t = min((w / 2) / abs(dx) if dx else 1e9, (h / 2) / abs(dy) if dy else 1e9)
    else:
        t = 1 / (abs(dx) / (w / 2) + abs(dy) / (h / 2))
    return cx + t * dx, cy + t * dy


def node_id(end):
    return end[0] if isinstance(end, tuple) else end


def endpoints(src, dst):
    sp = src[1] if isinstance(src, tuple) else None
    dp = dst[1] if isinstance(dst, tuple) else None
    p0 = sp or clip(src, dp or center(dst))
    p1 = dp or clip(dst, sp or center(src))
    return p0, p1


# ---------- PNG ----------
fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")

for n, (label, x, y, w, h, shape) in NODES.items():
    if shape == "rect":
        patch = Rectangle((x, y), w, h, fc="white", ec="black", lw=1)
    else:
        patch = Polygon([(x + w / 2, y), (x + w, y + h / 2), (x + w / 2, y + h), (x, y + h / 2)],
                        closed=True, fc="white", ec="black", lw=1)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, png_text(label), ha="center", va="center",
            fontsize=BOX_FS, family=FONT, linespacing=1.15)

arrow_kw = dict(mutation_scale=11, lw=1, color="black", shrinkA=0, shrinkB=0)
for src, dst, both, style in EDGES:
    p0, p1 = endpoints(src, dst)
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="<|-|>" if both else "-|>",
                                 linestyle=(0, (4, 3)) if style == "dashed" else "-", **arrow_kw))

for text, x, y, ha in LABELS:
    ax.text(x, y, png_text(text), ha=ha, va="center", fontsize=EDGE_FS, family=FONT,
            linespacing=1.25, multialignment=ha)

fig.savefig(OUT_PNG, dpi=300, facecolor="white")

# ---------- draw.io ----------
def html(s):
    return escape(s).replace("\n", "&lt;br&gt;")


cells = []
for n, (label, x, y, w, h, shape) in NODES.items():
    style = ("rhombus;" if shape == "rhombus" else "rounded=0;") + "whiteSpace=wrap;html=1;"
    cells.append(f'<mxCell id="{n}" value="{html(label)}" style="{style}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')


def anchor(end, prefix):
    """draw.io exitX/entryX style for a pinned endpoint."""
    if not isinstance(end, tuple):
        return ""
    n, (px, py) = end
    _, x, y, w, h, _ = NODES[n]
    return f"{prefix}X={(px - x) / w:g};{prefix}Y={(py - y) / h:g};"


for i, (src, dst, both, style) in enumerate(EDGES):
    s = ("endArrow=classic;html=1;rounded=0;" + ("startArrow=classic;" if both else "")
         + ("dashed=1;" if style == "dashed" else "") + anchor(src, "exit") + anchor(dst, "entry"))
    cells.append(f'<mxCell id="e{i}" value="" style="{s}" edge="1" parent="1" '
                 f'source="{node_id(src)}" target="{node_id(dst)}">'
                 f'<mxGeometry relative="1" as="geometry"/></mxCell>')

for i, (text, x, y, ha) in enumerate(LABELS):
    lw, lh = 150, 16 * (text.count("\n") + 1)
    lx = {"center": x - lw / 2, "left": x, "right": x - lw}[ha]
    cells.append(f'<mxCell id="l{i}" value="{html(text)}" style="text;html=1;align={ha};'
                 f'verticalAlign=middle;fontSize={EDGE_FS};" vertex="1" parent="1">'
                 f'<mxGeometry x="{lx:g}" y="{y - lh / 2:g}" width="{lw}" height="{lh}" '
                 f'as="geometry"/></mxCell>')

xml = ('<mxfile host="app.diagrams.net"><diagram name="Page-1"><mxGraphModel grid="1" gridSize="10">'
       '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
       "</root></mxGraphModel></diagram></mxfile>")
with open(OUT_DRAWIO, "w") as f:
    f.write(xml)
