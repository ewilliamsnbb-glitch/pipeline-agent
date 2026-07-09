"""Generate docs/architecture.png — the Self-Healing Data Pipeline diagram.

Reproducible source for the architecture image in the README. Edit the node
definitions or arrows below and re-run to regenerate the PNG:

    uv run python docs/make_architecture.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MPath

# ---------------------------------------------------------------- canvas
W, H = 15.6, 10.8
fig, ax = plt.subplots(figsize=(W, H), dpi=120)
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
fig.patch.set_facecolor("#f8fafc")
ax.set_facecolor("#f8fafc")

BOX_W, BOX_H = 2.62, 1.16

# ---------------------------------------------------------------- palette
# key: (edge, fill, title-text)
COL = {
    "api":      ("#37474f", "#ffffff", "#1f2933"),
    "bronze":   ("#b45309", "#fef3c7", "#7c2d12"),
    "silver":   ("#475569", "#e2e8f0", "#1e293b"),
    "gate":     ("#2563eb", "#dbeafe", "#1e3a8a"),
    "gold":     ("#ca8a04", "#fef9c3", "#713f12"),
    "dlq":      ("#dc2626", "#fee2e2", "#7f1d1d"),
    "agent":    ("#7c3aed", "#ede9fe", "#4c1d95"),
    "incident": ("#d97706", "#ffedd5", "#7c2d12"),
    "qreport":  ("#0891b2", "#cffafe", "#164e63"),
    "rag":      ("#4f46e5", "#e0e7ff", "#312e81"),
    "dash":     ("#db2777", "#fce7f3", "#831843"),
    "api2":     ("#059669", "#d1fae5", "#064e3b"),
}


# ---------------------------------------------------------------- tiers (bg bands)
def band(y0, y1, label):
    ax.add_patch(FancyBboxPatch((0.35, y0), W - 0.7, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=0.18",
                                linewidth=0, facecolor="#eef2f7", zorder=0))
    ax.text(0.62, y1 - 0.16, label, fontsize=10.5, style="italic",
            color="#64748b", ha="left", va="top", zorder=1)


band(7.55, 10.05, "  Medallion pipeline")
band(4.95, 7.35, "  Self-healing  ·  triggered when the quality gate fails")
band(1.05, 4.75, "  Serving & intelligence layer")

# ---------------------------------------------------------------- nodes
Y1, Y2, Y3 = 8.55, 5.95, 2.75
nodes = {
    # tier 1 — medallion
    "api":    (1.85,  Y1, "External API", "client data source\n(weather · earthquakes)", "api"),
    "bronze": (4.65,  Y1, "Bronze Layer", "raw Parquet · immutable\ntimestamped audit trail", "bronze"),
    "silver": (7.45,  Y1, "Silver Layer", "type-cast · null-handled\nprovenance tracked", "silver"),
    "gate":   (10.25, Y1, "Quality Gate", "row + dataset validation\nthreshold policy", "gate"),
    "gold":   (13.05, Y1, "Gold Layer", "trusted · promoted\npromoted_at stamped", "gold"),
    # tier 2 — self-healing
    "qreport":  (4.65, Y2, "Quality Report", "written every run\nEDA profile JSON", "qreport"),
    "dlq":      (7.45, Y2, "Dead-Letter Queue", "bad rows quarantined\nreasons preserved", "dlq"),
    "agent":    (10.25, Y2, "LLM Triage Agent", "run_agent() insights\ndiagnose_anomaly() per row", "agent"),
    "incident": (12.9, Y2, "Incident Report", "JSON audit record\nseverity-ranked", "incident"),
    # tier 3 — serving & intelligence
    "rag":  (6.15,  Y3, "RAG Knowledge Base", "ChromaDB + BGE embeddings\nchunked · dataset-tagged", "rag"),
    "dash": (9.35,  Y3, "Streamlit Dashboard", "dataset-scoped chat\ngrounded, cited answers", "dash"),
    "api2": (12.55, Y3, "FastAPI Serving", "GET /data · GET /health\nfreshness contract", "api2"),
}


def draw_box(cx, cy, title, sub, key):
    ec, fc, tc = COL[key]
    ax.add_patch(FancyBboxPatch((cx - BOX_W / 2, cy - BOX_H / 2), BOX_W, BOX_H,
                                boxstyle="round,pad=0.02,rounding_size=0.13",
                                linewidth=2.0, edgecolor=ec, facecolor=fc, zorder=3))
    ax.text(cx, cy + 0.245, title, fontsize=12, fontweight="bold",
            color=tc, ha="center", va="center", zorder=4)
    ax.text(cx, cy - 0.235, sub, fontsize=8.6, color="#475569",
            ha="center", va="center", zorder=4, linespacing=1.25)


for cx, cy, t, s, k in nodes.values():
    draw_box(cx, cy, t, s, k)


def C(name):
    return nodes[name][0], nodes[name][1]


# ---------------------------------------------------------------- arrows
def straight(a, b, color="#475569", lw=2.0, style="-|>", ls="-", label=None,
             lpos=0.5, ldx=0.0, ldy=0.18, lcolor=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=16,
                                 lw=lw, color=color, linestyle=ls,
                                 shrinkA=0, shrinkB=0, zorder=2))
    if label:
        mx = a[0] + (b[0] - a[0]) * lpos + ldx
        my = a[1] + (b[1] - a[1]) * lpos + ldy
        ax.text(mx, my, label, fontsize=9, fontweight="bold",
                color=lcolor or color, ha="center", va="center", zorder=5)


def elbow(pts, color="#475569", lw=2.0, label=None, lxy=None, lcolor=None):
    verts = list(pts)
    codes = [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 1)
    ax.add_patch(PathPatch(MPath(verts, codes), fill=False, lw=lw, edgecolor=color,
                           zorder=2, joinstyle="round", capstyle="round"))
    ax.add_patch(FancyArrowPatch(verts[-2], verts[-1], arrowstyle="-|>",
                                 mutation_scale=16, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, zorder=2))
    if label and lxy:
        ax.text(lxy[0], lxy[1], label, fontsize=9, fontweight="bold",
                color=lcolor or color, ha="center", va="center", zorder=5)


hw, hh = BOX_W / 2, BOX_H / 2

# tier 1 medallion flow
for a, b in [("api", "bronze"), ("bronze", "silver"), ("silver", "gate")]:
    straight((C(a)[0] + hw, C(a)[1]), (C(b)[0] - hw, C(b)[1]))
# gate -> gold (pass)
straight((C("gate")[0] + hw, Y1), (C("gold")[0] - hw, Y1),
         color="#16a34a", label="pass", ldy=0.2)

# gate -> agent (fail)
straight((C("gate")[0], Y1 - hh), (C("agent")[0], Y2 + hh),
         color="#dc2626", ls=(0, (4, 3)), label="fail", ldx=0.34, ldy=0)

# agent -> dlq (quarantine) and agent -> incident (write)
straight((C("agent")[0] - hw, Y2), (C("dlq")[0] + hw, Y2),
         color="#7c3aed", label="quarantine", ldy=0.2)
straight((C("agent")[0] + hw, Y2), (C("incident")[0] - hw, Y2),
         color="#7c3aed", label="write", ldy=0.2)

# gate -> quality report (every run), routed left through a clear channel
gx = C("gate")[0] - 0.55
elbow([(gx, Y1 - hh), (gx, 7.62), (C("qreport")[0], 7.62), (C("qreport")[0], Y2 + hh)],
      color="#0891b2", lw=1.8, label="every run", lxy=(7.9, 7.83), lcolor="#0e7490")

# reports -> RAG knowledge base
CH = 4.5
elbow([(C("qreport")[0], Y2 - hh), (C("qreport")[0], CH),
       (C("rag")[0] - 0.5, CH), (C("rag")[0] - 0.5, Y3 + hh)],
      color="#4f46e5", lw=1.9)
elbow([(C("incident")[0], Y2 - hh), (C("incident")[0], CH),
       (C("rag")[0] + 0.5, CH), (C("rag")[0] + 0.5, Y3 + hh)],
      color="#4f46e5", lw=1.9, label="index reports", lxy=(9.5, 4.72), lcolor="#4338ca")

# gold -> fastapi, routed down the far-right channel
RX = 14.55
elbow([(C("gold")[0] + hw, Y1), (RX, Y1), (RX, Y3), (C("api2")[0] + hw, Y3)],
      color="#059669", lw=1.9)
ax.text(RX - 0.16, 5.7, "serve gold", fontsize=9, fontweight="bold",
        color="#047857", ha="right", va="center", zorder=5)

# rag -> dashboard, fastapi -> dashboard
straight((C("rag")[0] + hw, Y3), (C("dash")[0] - hw, Y3),
         color="#db2777", label="retrieve", ldy=0.2)
straight((C("api2")[0] - hw, Y3), (C("dash")[0] + hw, Y3),
         color="#059669", label="gold view", ldy=0.2)

# ---------------------------------------------------------------- titles
ax.text(W / 2, 10.42, "Self-Healing Data Pipeline — Architecture",
        fontsize=21, fontweight="bold", color="#0f172a", ha="center", va="center")
ax.text(W / 2, 10.02,
        "Medallion layers  ·  automated quality gates  ·  LLM failure diagnosis  "
        "·  freshness-aware serving  ·  RAG over the pipeline's own history",
        fontsize=10.5, color="#64748b", ha="center", va="center")

fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
out = Path(__file__).with_name("architecture.png")
fig.savefig(out, dpi=120, facecolor="#f8fafc", bbox_inches="tight", pad_inches=0.15)
print("wrote", out)
