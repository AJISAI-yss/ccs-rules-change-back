"""论文图 1–2（示意图，与图 3–6 同一套样式与配色）。
python tools/fig_schematic.py → docs/figures/fig1_world.{png,pdf}、fig2_agent.{png,pdf}

图 1：(a) 环境 1 的方框世界与一条规则；(b) 一个 tick；(c) 一生的规则日程（取 results/g3/CCS 种子 0 的真实日程）。
图 2：智能体结构与一个 tick 的流程（§4.1–4.3）。
配色：dataviz 参考调色板槽位 1、2、3（重力倍数三类）与 7；所有色块都直接写字，颜色不单独承载信息。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "figure.facecolor": "white"})
os.makedirs("docs/figures", exist_ok=True)

# 规则（ccs/life4.py RULES）：(机关球方向编号 d，角度 d·45°，重力倍数)
RULES = [(2, -1.0), (6, 0.0), (0, 2.0), (4, -1.0), (1, 0.0), (5, 2.0)]
ARROW = {0: "→", 1: "↗", 2: "↑", 3: "↖", 4: "←", 5: "↙", 6: "↓", 7: "↘"}
MCOL = {-1.0: BLUE, 0.0: ORANGE, 2.0: AQUA}
MTXT = {-1.0: "×−1", 0.0: "×0", 2.0: "×2"}


def box(ax, x, y, w, h, text, fc=SURF, ec=AXIS, color=INK, fs=8, bold=False, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.02", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=fs, fontweight="bold" if bold else "normal",
            linespacing=1.35)


def arrow(ax, p, q, color=INK2, lw=1.0, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def schedule(seed=0):
    seq = {}
    for line in open("results/g3/CCS/events.jsonl", encoding="utf-8"):
        e = json.loads(line)
        if e.get("kind") == "metric":
            seq.setdefault((e["tick"] - 1) // 150, e["rule"][seed])
    return [seq[k] for k in range(20)]


# ---------------- 图 1 ----------------
fig = plt.figure(figsize=(7.2, 4.6))
axA = fig.add_axes([0.03, 0.40, 0.30, 0.55]); axB = fig.add_axes([0.37, 0.40, 0.61, 0.55]); axC = fig.add_axes([0.06, 0.11, 0.92, 0.17])
for ax in (axA, axB):
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1); ax.axis("off")

# (a) 世界
axA.add_patch(Rectangle((0.08, 0.22), 0.84, 0.66, fc=SURF, ec=INK2, lw=1.2))
balls = [((0.33, 0.62), "1", VIOLET, "trigger ball"), ((0.70, 0.52), "2", MUTED, None), ((0.55, 0.38), "3", MUTED, None),
         ((0.24, 0.36), "4", MUTED, "noise ball")]
for (x, y), lab, c, name in balls:
    axA.add_patch(Circle((x, y), 0.055, fc=c if lab == "1" else "white", ec=c if lab != "4" else INK2, lw=1.2,
                         ls="--" if lab == "4" else "-"))
    axA.text(x, y, lab, ha="center", va="center", color="white" if lab == "1" else INK2, fontsize=8, fontweight="bold")
    if name:
        axA.text(x + (0.11 if lab == "1" else 0.075), y + (0.15 if lab == "1" else -0.07), name, color=INK2, fontsize=7.5,
                 ha="left", va="center")
for d in range(8):
    import math
    a = d * math.pi / 4
    x0, y0 = 0.33 + 0.07 * math.cos(a), 0.62 + 0.07 * math.sin(a)
    arrow(axA, (x0, y0), (x0 + 0.06 * math.cos(a), y0 + 0.06 * math.sin(a)), color=VIOLET if d == 2 else AXIS, lw=1.3 if d == 2 else 0.8)
arrow(axA, (0.86, 0.80), (0.86, 0.66), color=MUTED, lw=0.9); axA.text(0.84, 0.73, "g", color=MUTED, fontsize=8, ha="right", va="center")
axA.text(0.5, 0.10, "rule example: push trigger ball ↑\n→ gravity ×−1 for the next 10 frames", ha="center", va="center",
         color=INK, fontsize=7.6, linespacing=1.4)
axA.text(0.5, 0.95, "33 actions = 4 balls × 8 directions + no-op", ha="center", va="center", color=INK2, fontsize=7.0)
axA.text(0.0, 1.03, "(a)", transform=axA.transAxes, fontweight="bold", color=INK, fontsize=9)

# (b) 一个 tick
ys = 0.60; h = 0.27
steps = [(0.00, "64 random\nstates", None), (0.207, "learner picks\n1 of 33\nactions per\nstate", BLUE), (0.414, "simulator\nrolls out\n10 frames", None),
         (0.621, "64\nexperiences\n(state, action,\n10 frames)", None), (0.828, "train the\nworld model", BLUE)]
w = 0.172
for x, t, c in steps:
    box(axB, x, ys, w, h, t, ec=c or AXIS, color=INK, fs=7.2, lw=1.2 if c else 1.0)
for i in range(len(steps) - 1):
    arrow(axB, (steps[i][0] + w + 0.005, ys + h / 2), (steps[i + 1][0] - 0.005, ys + h / 2))
axB.text(0.5, 0.97, "one tick (environment 1)", ha="center", color=INK2, fontsize=8)
axB.text(0.0, 0.45, "• The learner sees ball states directly (no pixels); it controls only the action.\n"
                    "• Target: predict the 10 frames (positions and velocities of every ball).\n"
                    "• Environment 2: 64 persistent rooms; the end of one tick is the start of the next,\n"
                    "   so actions change the states seen later. 18 rules (6 directions × 3 multipliers).",
         ha="left", va="top", color=INK2, fontsize=7.4, linespacing=1.55)
axB.text(-0.02, 1.03, "(b)", transform=axB.transAxes, fontweight="bold", color=INK, fontsize=9)

# (c) 规则日程
seq = schedule(0)
seen = set()
for k, r in enumerate(seq):
    d, m = RULES[r]
    new = r not in seen; seen.add(r)
    axC.add_patch(Rectangle((k * 150, 0), 150, 1, fc=MCOL[m], ec="white", lw=2, alpha=1.0 if new else 0.38))
    axC.text(k * 150 + 75, 0.62, ARROW[d], ha="center", va="center", color="white" if new else INK, fontsize=10)
    axC.text(k * 150 + 75, 0.26, MTXT[m], ha="center", va="center", color="white" if new else INK, fontsize=7)
    if new:
        axC.text(k * 150 + 75, 1.12, "new", ha="center", va="bottom", color=INK2, fontsize=7)
axC.set_xlim(0, 3000); axC.set_ylim(0, 1.5); axC.set_yticks([])
axC.set_xticks(range(0, 3001, 300)); axC.tick_params(axis="x", colors=MUTED, labelsize=7.5, length=2)
for s in ("left", "right", "top"):
    axC.spines[s].set_visible(False)
axC.spines["bottom"].set_color(AXIS)
axC.set_xlabel("tick (one life = 20 segments × 150 ticks; seed 0 of environment 1)", color=INK2, fontsize=7.8, labelpad=2)
axC.text(-0.055, 1.55, "(c)", transform=axC.transAxes, fontweight="bold", color=INK, fontsize=9)
axC.text(0.0, 1.55, "solid = rule seen for the first time (new); faded = returning rule (old).  "
                    "Arrow = push direction; × = gravity multiplier.", transform=axC.transAxes, ha="left", va="bottom",
         color=MUTED, fontsize=7)
for ext in ("png", "pdf"):
    fig.savefig(f"docs/figures/fig1_world.{ext}", dpi=200)
plt.close(fig)

# ---------------- 图 2 ----------------
fig = plt.figure(figsize=(7.2, 3.9))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
box(ax, 0.02, 0.70, 0.13, 0.13, "64 states\n(this tick)")
box(ax, 0.20, 0.66, 0.25, 0.21, "curiosity (DEUP)\nerror predictor − noise estimate\npick max; ε = 0.5 random\n4 states × 2 repeats", ec=VIOLET, lw=1.3, fs=7.2)
box(ax, 0.50, 0.70, 0.13, 0.13, "simulator\n10 frames")
box(ax, 0.69, 0.70, 0.15, 0.13, "64 new\nexperiences")
arrow(ax, (0.155, 0.765), (0.195, 0.765)); arrow(ax, (0.455, 0.765), (0.495, 0.765)); arrow(ax, (0.635, 0.765), (0.685, 0.765))

box(ax, 0.44, 0.36, 0.20, 0.18, "fast memory\n5-net ensemble\ntrains on new only\n20 steps / tick", ec=ORANGE, lw=1.3, fs=7.2)
box(ax, 0.70, 0.36, 0.20, 0.19, "slow memory\n5-net ensemble\nbatch: ½ new + ½ replay\n20 steps / tick", ec=BLUE, lw=1.3, fs=7.2)
box(ax, 0.73, 0.08, 0.15, 0.15, "reservoir replay\n4,000; each experience\nkept with equal\nprobability", fs=6.6)
arrow(ax, (0.72, 0.695), (0.60, 0.545))
arrow(ax, (0.765, 0.695), (0.79, 0.555))
arrow(ax, (0.845, 0.765), (0.885, 0.155), rad=-0.45)
arrow(ax, (0.805, 0.235), (0.805, 0.355))

box(ax, 0.36, 0.08, 0.25, 0.19, "gate\nper action: EMA of recent error\n(α = 0.3) for each memory;\npredict with the lower one", ec=AQUA, lw=1.3, fs=7.2)
arrow(ax, (0.54, 0.355), (0.52, 0.275)); arrow(ax, (0.695, 0.42), (0.615, 0.20), rad=0.2)
box(ax, 0.08, 0.10, 0.19, 0.14, "prediction\n(10 frames,\nmean + variance)")
arrow(ax, (0.355, 0.175), (0.275, 0.17))
arrow(ax, (0.17, 0.245), (0.28, 0.655), rad=-0.2, ls="--", color=MUTED)
ax.text(0.085, 0.47, "true errors of the\nlast 20 ticks train\nthe error predictor", color=MUTED, fontsize=6.8, ha="center", va="center")

ax.text(0.02, 0.965, "Each memory network: Transformer encoder, one token per ball (no positional encoding), d = 64, 3 layers, 4 heads, ~170k params.",
        color=INK2, fontsize=7.4, va="top")
ax.text(0.02, 0.915, "Ball token (9 inputs): position 2, velocity 2, gravity 1, impulse applied this step 2, is-noise 1, is-trigger 1.  Loss: β-NLL (β = 0.5).",
        color=INK2, fontsize=7.4, va="top")
ax.text(0.02, 0.02, "CCS = fast/slow memory + curiosity; 40 gradient steps per tick in total, the same as a single memory.", color=MUTED, fontsize=7.2)
for ext in ("png", "pdf"):
    fig.savefig(f"docs/figures/fig2_agent.{ext}", dpi=200)
plt.close(fig)
print("ok")
