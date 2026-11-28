"""论文图 4–6（与图 3 同一套样式与配色）。
python tools/fig_w2_g3s_cb.py → docs/figures/fig4_w2_life.{png,pdf}、fig5_g3s_gen.{png,pdf}、fig6_cb_tradeoff.{png,pdf}

图 4：W2 一生中的误差（同图 3 的版式；results/w2，8 个种子）。
图 5：G3S 两个环境的一般动力学误差曲线（C_sleep 追上定期重训；results/g3s_g3、g3s_w2）。
图 6：CB 的两难图：横轴学新规则所需 tick、纵轴后半生一般动力学误差，越靠左下越好（results/cb_g3、cb_w2 的 summary.md，种子 600–607）。
配色：dataviz 参考调色板槽位 1、2、3、7、4（五色已用 validate_palette.js 检查：色觉分离通过；两个颜色对表面对比度 < 3:1，
所以每条线 / 每个点都直接标名字）。不用双纵轴。
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"CCS": "#2a78d6", "T_online": "#eb6834", "T_periodic": "#1baf7a", "C_sleep": "#6250d6", "CLS_ER": "#eda100"}
NAME = {"CCS": "CCS", "T_online": "Online replay", "T_periodic": "Periodic retraining", "C_sleep": "CCS + offline consolidation",
        "CLS_ER": "CLS-ER"}
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
E = 150
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": SURF, "figure.facecolor": "white"})
os.makedirs("docs/figures", exist_ok=True)


def load(base, cond):
    seen = {}
    for line in open(os.path.join(base, cond, "events.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        if e["kind"] == "metric":
            seen[e["tick"]] = e                                   # 续跑后的重复 tick 以后写的为准
    tk, trig, gt, gen = [], [], [], []
    tse, gse = [], []
    for t in sorted(seen):
        e = seen[t]; tk.append(t); trig.append(np.mean(e["trig"])); tse.append(np.std(e["trig"], ddof=1) / np.sqrt(len(e["trig"])))
        if "gen" in e:
            gt.append(t); gen.append(np.mean(e["gen"])); gse.append(np.std(e["gen"], ddof=1) / np.sqrt(len(e["gen"])))
    return np.array(tk), np.array(trig), np.array(gt), np.array(gen), np.array(tse), np.array(gse)


def smooth(y, k=3):
    pad = np.pad(y, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def style(ax, total, rules=True):
    if rules:
        for b in range(E, total, E):
            ax.axvline(b, color=GRID, lw=0.6, zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def end_labels(ax, items, lo, hi, gap, dx=40):
    items = sorted(items, key=lambda x: x[1])
    ys = [min(max(v, lo), hi) for _, v, _ in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (name, v, x), y in zip(items, ys):
        ax.annotate(name, (x, v), xytext=(x + dx, y), textcoords="data", color=INK2, fontsize=8, va="center")


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"docs/figures/{name}.{ext}", dpi=200, bbox_inches="tight")
    print("saved", name)


# ---------- 图 4：W2 一生 ----------
conds = ["CCS", "T_online", "T_periodic"]
data = {c: load("results/w2", c) for c in conds}
total = max(d[0][-1] for d in data.values())
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.12})
for ax in (ax1, ax2):
    style(ax, total)
lab1, lab2 = [], []
for c in conds:
    tk, trig, gt, gen = data[c][:4]
    s1, s2 = smooth(trig), smooth(gen)
    ax1.plot(tk, s1, color=COL[c], lw=1.4, label=NAME[c]); ax2.plot(gt, s2, color=COL[c], lw=1.4, label=NAME[c])
    ax1.fill_between(tk, s1 - smooth(data[c][4]), s1 + smooth(data[c][4]), color=COL[c], alpha=0.15, lw=0)
    ax2.fill_between(gt, s2 - smooth(data[c][5]), s2 + smooth(data[c][5]), color=COL[c], alpha=0.15, lw=0)
    lab1.append((NAME[c], s1[-1], tk[-1])); lab2.append((NAME[c], s2[-1], gt[-1]))
late = np.concatenate([smooth(data[c][3])[len(data[c][3]) // 4:] for c in conds])
Y2 = (late.min() * 0.9, late.max() * 1.1)
end_labels(ax1, lab1, 0, 10, 0.09)
end_labels(ax2, lab2, *Y2, (Y2[1] - Y2[0]) * 0.09)
ax2.set_ylim(*Y2)
ax2.text(0.97, 0.93, "early values above the axis are off scale", transform=ax2.transAxes, color=MUTED, fontsize=7.5, va="top", ha="right")
ax1.set_ylim(0, np.percentile(np.concatenate([smooth(d[1]) for d in data.values()]), 99.5) * 1.05)
ax2.set_xticks(range(0, total + 1, 500))
ax1.set_ylabel("Current-rule error"); ax2.set_ylabel("General-dynamics error")
ax2.set_xlabel("Tick (rule changes every 150 ticks; faint vertical lines)")
ax1.text(-0.085, 1.0, "(a)", transform=ax1.transAxes, color=INK, fontsize=9, fontweight="bold")
ax2.text(-0.085, 1.0, "(b)", transform=ax2.transAxes, color=INK, fontsize=9, fontweight="bold")
ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.06), ncol=3, frameon=False, fontsize=8, labelcolor=INK2, handlelength=1.6, borderaxespad=0)
ax1.set_xlim(0, total * 1.22)
save(fig, "fig4_w2_life")
plt.close(fig)

# ---------- 图 5：G3S 一般动力学误差 ----------
conds = ["CCS", "T_online", "C_sleep", "T_periodic"]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"wspace": 0.42})
for ax, base, title, tag in zip(axes, ("results/g3s_g3", "results/g3s_w2"), ("Environment 1 (trigger world)", "Environment 2 (W2)"), ("(a)", "(b)")):
    d = {c: load(base, c) for c in conds}
    total = max(v[2][-1] for v in d.values())
    style(ax, total, rules=False)
    labs = []
    for c in conds:
        gt, gen = d[c][2], smooth(d[c][3])
        ax.plot(gt, gen, color=COL[c], lw=1.4)
        ax.fill_between(gt, gen - smooth(d[c][5]), gen + smooth(d[c][5]), color=COL[c], alpha=0.15, lw=0)
        labs.append((NAME[c].replace("CCS + offline consolidation", "CCS + offline\nconsolidation"), gen[-1], gt[-1]))
    late = np.concatenate([smooth(v[3])[len(v[3]) // 4:] for v in d.values()])
    lo, hi = late.min() * 0.9, late.max() * 1.12
    ax.set_ylim(lo, hi); ax.set_xlim(0, total * 1.42)
    end_labels(ax, labs, lo, hi, (hi - lo) * 0.11, dx=60)
    ax.set_xticks(range(0, total + 1, 1000))
    ax.set_title(title, color=INK2, fontsize=9, loc="left")
    ax.set_xlabel("Tick"); ax.set_ylabel("General-dynamics error")
    ax.text(-0.2, 1.06, tag, transform=ax.transAxes, color=INK, fontsize=9, fontweight="bold")
save(fig, "fig5_g3s_gen")
plt.close(fig)


# ---------- 图 6：CB 两难图 ----------
def table(path, section):
    """读 summary.md 里某一节表格的"条件 → 均值"。"""
    txt = open(path, encoding="utf-8").read()
    blk = txt.split(section, 1)[1].split("\n## ", 1)[0]
    return {m.group(1): float(m.group(2)) for m in re.finditer(r"^\| (\w+) \| ([0-9.]+) \|", blk, re.M)}


pts = ["CCS", "CLS_ER", "T_online", "T_periodic", "C_sleep", "C_sleep_32k", "C_sleep_4k"]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={"wspace": 0.38})
for ax, env, title, tag in zip(axes, ("cb_g3", "cb_w2"), ("Environment 1 (trigger world)", "Environment 2 (W2)"), ("(a)", "(b)")):
    p = f"results/{env}/summary.md"
    xa, xc = table(p, "## xa "), table(p, "## xc ")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    sl = ["C_sleep", "C_sleep_32k", "C_sleep_4k"]                    # 同一做法、存储逐步减少：用细线连起来
    ax.plot([xa[c] for c in sl], [xc[c] for c in sl], color=COL["C_sleep"], lw=0.9, ls=(0, (2, 2)), zorder=1)
    lbl = {"C_sleep": "CCS + offline consol.\n(stores all, 192k)", "C_sleep_32k": "32k", "C_sleep_4k": "4k (= CCS storage)"}
    for c in pts:
        key = "C_sleep" if c.startswith("C_sleep") else c
        ax.scatter(xa[c], xc[c], s=46, color=COL[key], edgecolor=SURF, linewidth=1.5, zorder=3)
        off, ha, va = {"C_sleep": ((8, -2), "left", "top"), "T_periodic": ((0, 7), "right", "bottom")}.get(c, ((6, 4), "left", "bottom"))
        ax.annotate(lbl[c] if c in lbl else NAME[c], (xa[c], xc[c]), xytext=off, textcoords="offset points", color=INK2, fontsize=7.5, ha=ha, va=va)
    ax.set_xlim(0, 150); ax.set_title(title, color=INK2, fontsize=9, loc="left")
    ax.set_xlabel("Ticks to learn a new rule (lower is better)")
    ax.set_ylabel("General error, 2nd half (lower is better)")
    ax.text(-0.2, 1.06, tag, transform=ax.transAxes, color=INK, fontsize=9, fontweight="bold")
    ys = [xc[c] for c in pts]; pad = (max(ys) - min(ys)) * 0.12
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
save(fig, "fig6_cb_tradeoff")
