"""论文图 3：一生中的当前规则误差与一般动力学误差（G3，种子 0–7 平均）。
python tools/fig3_life_curve.py  → docs/figures/fig3_life_curve.{png,pdf}

两个面板共用横轴（不用双纵轴）：(a) 当前规则的机关误差；(b) 一般动力学误差。
配色按 dataviz 参考调色板的前三个类别色（三条线时任意两两都通过色觉检查），线旁直接标名字，另有图例。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = "results/g3"
CONDS = [("CCS", "CCS (curiosity + dual memory)", "#2a78d6"),
         ("T_online", "Online replay", "#eb6834"),
         ("T_periodic", "Periodic retraining", "#1baf7a")]
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
E = 150


def load(cond):
    tk, trig, gt, gen = [], [], [], []
    seen = {}
    for line in open(os.path.join(BASE, cond, "events.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        if e["kind"] == "metric":
            seen[e["tick"]] = e                                   # 续跑后的重复 tick 以后写的为准
    tse, gse = [], []
    for t in sorted(seen):
        e = seen[t]; tk.append(t); trig.append(np.mean(e["trig"])); tse.append(np.std(e["trig"], ddof=1) / np.sqrt(len(e["trig"])))
        if "gen" in e:
            gt.append(t); gen.append(np.mean(e["gen"])); gse.append(np.std(e["gen"], ddof=1) / np.sqrt(len(e["gen"])))
    return np.array(tk), np.array(trig), np.array(gt), np.array(gen), np.array(tse), np.array(gse)


def smooth(y, k):
    if k <= 1:
        return y
    pad = np.pad(y, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": SURF, "figure.facecolor": "white"})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.12})
data = {c: load(c) for c, _, _ in CONDS}
total = max(d[0][-1] for d in data.values())
for ax in (ax1, ax2):
    for b in range(E, total, E):
        ax.axvline(b, color=GRID, lw=0.6, zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
def end_labels(ax, items, lo, hi, gap):
    """线末端的直接标签：按末端值排序，保证相邻标签至少相隔 gap（数据单位），不重叠。"""
    items = sorted(items, key=lambda x: x[1])
    ys = [min(max(v, lo), hi) for _, v, _ in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (name, v, x), y in zip(items, ys):
        ax.annotate(name, (x, v), xytext=(x + 40, y), textcoords="data", color=INK2, fontsize=8, va="center")


lab1, lab2 = [], []
for c, name, col in CONDS:
    tk, trig, gt, gen = data[c][:4]
    s1, s2 = smooth(trig, 3), smooth(gen, 3)
    ax1.plot(tk, s1, color=col, lw=1.4, label=name, solid_capstyle="round")
    ax2.plot(gt, s2, color=col, lw=1.4, label=name, solid_capstyle="round")
    ax1.fill_between(tk, s1 - smooth(data[c][4], 3), s1 + smooth(data[c][4], 3), color=col, alpha=0.15, lw=0)
    ax2.fill_between(gt, s2 - smooth(data[c][5], 3), s2 + smooth(data[c][5], 3), color=col, alpha=0.15, lw=0)
    short = name.split(" (")[0]
    lab1.append((short, s1[-1], tk[-1])); lab2.append((short, s2[-1], gt[-1]))
Y2 = (0.05, 0.17)
end_labels(ax1, lab1, 0, 10, 0.09)
end_labels(ax2, lab2, Y2[0], Y2[1], 0.011)
ax2.set_ylim(*Y2)
ax2.text(0.97, 0.93, "early values above the axis are off scale", transform=ax2.transAxes, color=MUTED, fontsize=7.5, va="top", ha="right")
ax2.set_xticks(range(0, total + 1, 500))
ax1.set_ylabel("Current-rule error")
ax2.set_ylabel("General-dynamics error")
ax2.set_xlabel("Tick (rule changes every 150 ticks; faint vertical lines)")
ax1.set_ylim(0, np.percentile(np.concatenate([smooth(d[1], 3) for d in data.values()]), 99.5) * 1.05)
ax1.text(-0.085, 1.0, "(a)", transform=ax1.transAxes, color=INK, fontsize=9, fontweight="bold")
ax2.text(-0.085, 1.0, "(b)", transform=ax2.transAxes, color=INK, fontsize=9, fontweight="bold")
ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.06), ncol=3, frameon=False, fontsize=8, labelcolor=INK2, handlelength=1.6, borderaxespad=0)
ax1.set_xlim(0, total * 1.17)
os.makedirs("docs/figures", exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"docs/figures/fig3_life_curve.{ext}", dpi=200, bbox_inches="tight")
print("saved docs/figures/fig3_life_curve.{png,pdf}")
