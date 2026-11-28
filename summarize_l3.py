"""L3 判定（预注册 §2.16 L3，开跑前写定）。参照：L1 的 L_stream、L_replay。"""
import glob
import json
import os

import numpy as np

R = {}
for d in ("results/life1", "results/life3"):
    for f in glob.glob(f"{d}/*.json"):
        r = json.load(open(f)); R[(r["cond"], r["seed"])] = r
SEEDS = S = list(range(int(os.environ.get("SEEDS", "0-7").split("-")[0]), int(os.environ.get("SEEDS", "0-7").split("-")[1]) + 1))
SUFFIX = os.environ.get("SUFFIX", "")
C = ("L_stream", "L_replay", "L3_replay2x", "L3_cls")


def at(r, t, k):
    return next(x[k] for x in r["curve"] if x["tick"] == t)


def adapt(r, ch):
    a1, a2 = at(r, 149, "trig_cur"), at(r, 149, "other_cur")
    for x in r["curve"]:
        if ch <= x["tick"] < ch + 150 and x["trig_cur"] <= 1.5 * a1 and x["other_cur"] <= 1.5 * a2:
            return x["tick"] - ch + 1
    return 150


L = ["# L3 汇总：快慢双记忆\n", "## 规则改变后恢复所需 tick（未恢复记 150）\n", "| 改变 | " + " | ".join(C) + " |", "|---|" + "---|" * len(C)]
ad = {ch: {c: [adapt(R[(c, s)], ch) for s in S] for c in C} for ch in (150, 300)}
for ch in (150, 300):
    L.append(f"| tick {ch} | " + " | ".join(f"{np.mean(ad[ch][c]):.1f}" for c in C) + " |")
    L.append(f"| 各种子 | " + " | ".join(str(ad[ch][c]) for c in C) + " |")
m = {c: np.mean(ad[150][c]) for c in C}
a_ok = m["L3_cls"] <= 1.5 * m["L_stream"] and m["L3_cls"] <= 0.5 * m["L_replay"]
L.append(f"\n**L3a：** L3_cls {m['L3_cls']:.1f}；1.5 × L_stream = {1.5 * m['L_stream']:.1f}；0.5 × L_replay = {0.5 * m['L_replay']:.1f} → **{'支持' if a_ok else '未支持'}**")
L.append("\n## 一般动力学（gen）\n\n| tick | " + " | ".join(C) + " | L3_cls vs L_replay |\n|---|" + "---|" * (len(C) + 1))
b_ok = True
for t in (149, 299, 449):
    v = {c: np.mean([at(R[(c, s)], t, "gen") for s in S]) for c in C}
    rel = (v["L3_cls"] - v["L_replay"]) / v["L_replay"]
    if t in (299, 449):
        b_ok &= rel <= 0.05
    L.append(f"| {t} | " + " | ".join(f"{v[c]:.3f}" for c in C) + f" | {rel:+.1%} |")
L.append(f"\n**L3b：** → **{'支持' if b_ok else '未支持'}**")
d = np.array(ad[150]["L3_cls"]) - np.array(ad[150]["L3_replay2x"])
rel = d.mean() / np.mean(ad[150]["L3_replay2x"]); se = d.std(ddof=1) / np.sqrt(len(SEEDS))
c_ok = rel <= -0.10 and abs(d.mean()) > 2 * se
L.append(f"\n**L3c：** L3_cls − L3_replay2x = {d.mean():+.1f} tick（{rel:+.0%}，SE {se:.1f}）→ **{'支持' if c_ok else '未支持'}**")
L.append("\n## 门控（L3_cls 选快记忆）\n")
for c in ("L3_cls",):
    uf = [R[(c, s)]["use_fast"] for s in S]
    for lo, hi, name in ((100, 150, "阶段 A 后段"), (150, 165, "改规则后 15 tick"), (250, 300, "阶段 B 后段"), (300, 315, "改回后 15 tick"), (400, 450, "阶段 C 后段")):
        ta = np.mean([[u[t]["TA"] for t in range(lo, hi)] for u in uf]); tb = np.mean([[u[t]["TB"] for t in range(lo, hi)] for u in uf])
        al = np.mean([[u[t]["all"] for t in range(lo, hi)] for u in uf])
        L.append(f"- {name}：TA 用快记忆 {ta:.0%}，TB {tb:.0%}，所有动作平均 {al:.0%}")
L.append("\n各阶段末 trig_cur / other_cur：")
for c in C:
    L.append(f"- {c}: " + "; ".join(f"t{t} {np.mean([at(R[(c, s)], t, 'trig_cur') for s in S]):.3f}/{np.mean([at(R[(c, s)], t, 'other_cur') for s in S]):.3f}" for t in (149, 299, 449)))
open(f"results/life3_summary{SUFFIX}.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
