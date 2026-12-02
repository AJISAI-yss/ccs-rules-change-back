"""论文图 7–8（§7.1、§7.2 的恢复曲线；与图 3–6 同一套样式）。
python tools/fig_mech.py → docs/figures/fig7_single_mem.{png,pdf}、fig8_three_mem.{png,pdf}

数据：results/life1（L_stream、L_replay）与 results/life3（L3_cls = 双记忆），三段式一生（规则 A → B → A，每段 150 tick），
纵轴为当前规则误差（trig_cur），种子平均，阴影 ±1 标准误。图 7 用种子 0–7（§7.1 的 8 个种子）；图 8 用种子 0–15（§7.2 合并 16 个）。
配色：dataviz 参考调色板槽位 2、3、1（与图 3–6 一致：在线回放 = 橙）。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
COL = {"L_stream": "#1baf7a", "L_replay": "#eb6834", "L3_cls": "#2a78d6"}
NAME = {"L_stream": "Online only (no replay)", "L_replay": "Replay (single memory)", "L3_cls": "Fast + slow memory"}
SRC = {"L_stream": "results/life1", "L_replay": "results/life1", "L3_cls": "results/life3"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": SURF, "figure.facecolor": "white"})


def curves(cond, seeds):
    out, ticks = [], None
    for s in seeds:
        d = json.load(open(os.path.join(SRC[cond], f"{cond}_s{s}.json")))
        ticks = [r["tick"] for r in d["curve"]]
        out.append([r["trig_cur"] for r in d["curve"]])
    a = np.array(out)
    return np.array(ticks), a.mean(0), a.std(0, ddof=1) / np.sqrt(len(a))


def panel(ax, conds, seeds, title):
    ymax = 0
    for c in conds:
        t, m, se = curves(c, seeds)
        ax.fill_between(t, m - se, m + se, color=COL[c], alpha=0.18, lw=0)
        ax.plot(t, m, color=COL[c], lw=2, label=NAME[c])
        ymax = max(ymax, np.percentile(m, 97))
    for b in (150, 300):
        ax.axvline(b, color=AXIS, lw=1, ls="--")
    for x, lab in ((75, "rule A"), (225, "rule B"), (375, "rule A again")):
        ax.text(x, 1.02, lab, transform=ax.get_xaxis_transform(), ha="center", color=MUTED, fontsize=8)
    ax.set_ylim(0, ymax * 1.15); ax.set_xlim(0, 450)
    ax.set_xlabel("tick"); ax.set_ylabel("current-rule error (lower is better)")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(title, color=INK2, fontsize=9, loc="left", pad=16)
    ax.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=INK2)


os.makedirs("docs/figures", exist_ok=True)
fig, ax = plt.subplots(figsize=(7.2, 3.2)); fig.subplots_adjust(left=0.09, right=0.98, bottom=0.15, top=0.85)
panel(ax, ["L_stream", "L_replay"], range(8), "Single memory: online-only recovers fast, replay recovers slowly (8 seeds)")
for ext in ("png", "pdf"):
    fig.savefig(f"docs/figures/fig7_single_mem.{ext}", dpi=200)
plt.close(fig)
fig, ax = plt.subplots(figsize=(7.2, 3.2)); fig.subplots_adjust(left=0.09, right=0.98, bottom=0.15, top=0.85)
panel(ax, ["L_stream", "L_replay", "L3_cls"], range(16), "Fast + slow memory recovers almost as fast as online-only (16 seeds)")
for ext in ("png", "pdf"):
    fig.savefig(f"docs/figures/fig8_three_mem.{ext}", dpi=200)
plt.close(fig)
print("ok")
