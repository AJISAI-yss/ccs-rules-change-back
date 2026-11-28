"""恢复阈值口径的事后分析（描述，不改变任何预注册判定）。

预注册的恢复阈值是"各条件自己 tick 149 的水平 × 1.5"，阶段 A 学得更好的条件阈值更严。
第一部分 L3a：双记忆阶段 A 与回放一样好，阈值比只学眼前严约 40%；改用共同阈值（每个种子都用 L_stream 的水平）
重算，并报告门控在改规则后多久把机关动作交给快记忆。
第二部分 L2e②：ε = 0.5 的 DEUP 阶段 A 末机关误差比 HD 高，自己的阈值更松；改用共同阈值重算。种子 0–15。
"""
import json

import numpy as np


def at(r, t, k):
    return next(x[k] for x in r["curve"] if x["tick"] == t)


def rec(r, a1, a2, ch):
    for x in r["curve"]:
        if ch <= x["tick"] < ch + 150 and x["trig_cur"] <= 1.5 * a1 and x["other_cur"] <= 1.5 * a2:
            return x["tick"] - ch + 1
    return 150


S = range(16)
SRC = {"L_stream": "life1", "L_replay": "life1", "L3_cls": "life3", "L3_replay2x": "life3"}
R = {(c, s): json.load(open(f"results/{d}/{c}_s{s}.json")) for c, d in SRC.items() for s in S}

L = ["# 恢复阈值口径的事后分析（描述，不改判定）\n",
     "\"自己的阈值\" = 预注册口径（各条件自己 tick 149 的水平 × 1.5）；\"共同阈值\" = 同一种子的各条件用同一个水平 × 1.5。\n",
     "# 第一部分：L3a（种子 0–15）\n", "## tick 149 水平（种子均值）\n", "| 条件 | trig_cur | other_cur |", "|---|---|---|"]
for c in SRC:
    L.append(f"| {c} | {np.mean([at(R[(c, s)], 149, 'trig_cur') for s in S]):.4f} | {np.mean([at(R[(c, s)], 149, 'other_cur') for s in S]):.4f} |")
for ch in (150, 300):
    L += [f"\n## 第 {1 if ch == 150 else 2} 次改规则（tick {ch}）后恢复所需 tick（未恢复记 150；共同阈值 = L_stream 的水平）\n",
          "| 条件 | 自己的阈值 | 共同阈值 |", "|---|---|---|"]
    for c in SRC:
        own = [rec(R[(c, s)], at(R[(c, s)], 149, "trig_cur"), at(R[(c, s)], 149, "other_cur"), ch) for s in S]
        com = [rec(R[(c, s)], at(R[("L_stream", s)], 149, "trig_cur"), at(R[("L_stream", s)], 149, "other_cur"), ch) for s in S]
        L.append(f"| {c} | {np.mean(own):.1f} | {np.mean(com):.1f} |")
L.append("\n## 门控：改规则后第几个 tick 起把当前机关动作交给快记忆\n")
for ch, key in ((150, "TB"), (300, "TA")):
    lag = [next((t - ch for t in range(ch, ch + 150) if R[("L3_cls", s)]["use_fast"][t][key]), 150) for s in S]
    L.append(f"- tick {ch}（机关 {key}）：{lag}，均值 {np.mean(lag):.1f}")
fa = [np.mean([R[("L3_cls", s)]["use_fast"][t]["TA"] for t in range(150, 200)]) for s in S]
L.append(f"- tick 150–199 旧机关 TA 交给快记忆的比例：均值 {np.mean(fa):.2f}（最低 {min(fa):.2f}）")

C2 = ("L2_HD", "L2_DEUP_e50")
Q = {(c, s): json.load(open(f"results/life2/{c}_s{s}.json")) for c in C2 for s in S}
L += ["\n# 第二部分：L2e②（DEUP ε = 0.5 vs HD，种子 0–15）\n",
      f"tick 149 机关误差：HD {np.mean([at(Q[('L2_HD', s)], 149, 'trig_cur') for s in S]):.4f}，"
      f"DEUP ε=0.5 {np.mean([at(Q[('L2_DEUP_e50', s)], 149, 'trig_cur') for s in S]):.4f}\n",
      "| 改规则 | 口径 | HD | DEUP ε=0.5 | 相对差 | 2·SE（tick） | > 2·SE |", "|---|---|---|---|---|---|---|"]
for ch in (150, 300):
    for lab, f in (("自己的阈值（预注册）", lambda c, s, k: at(Q[(c, s)], 149, k)),
                   ("共同阈值：HD 的水平", lambda c, s, k: at(Q[("L2_HD", s)], 149, k)),
                   ("共同阈值：两者较低者", lambda c, s, k: min(at(Q[(c2, s)], 149, k) for c2 in C2))):
        v = {c: np.array([rec(Q[(c, s)], f(c, s, "trig_cur"), f(c, s, "other_cur"), ch) for s in S]) for c in C2}
        d = v["L2_DEUP_e50"] - v["L2_HD"]
        se2 = 2 * d.std(ddof=1) / np.sqrt(len(d))
        L.append(f"| tick {ch} | {lab} | {v['L2_HD'].mean():.1f} | {v['L2_DEUP_e50'].mean():.1f} | "
                 f"{d.mean() / v['L2_HD'].mean():+.1%} | {se2:.1f} | {'是' if abs(d.mean()) > se2 else '否'} |")
open("results/threshold_posthoc.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
