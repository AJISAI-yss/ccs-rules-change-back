"""G3 判定（预注册 §2.18，开跑前写定）。读 results/g3/<条件>/events.jsonl。

  python summarize_g3.py           完整判定（只在四个条件都到 3000 tick 后用）
  python summarize_g3.py --check   只检查日志能否解析、各条件到了第几 tick，不输出任何结果数字
"""
import json
import os
import sys

import numpy as np

BASE = os.environ.get("G3_DIR", "results/g3")              # 测试时可指向合成数据
LABEL = os.environ.get("G3_LABEL", "G3")                    # W2（预注册 §2.18b）用同一份判定代码：G3_DIR=results/w2 G3_LABEL=W2
CONDS = os.environ.get("G3_CONDS", "CCS,T_online,T_periodic,T_online_deup").split(",")   # G3S（预注册 §2.18c）：C_sleep,CCS,T_online,T_periodic
TESTED = os.environ.get("G3_TESTED", "CCS")                 # 被检验条件（G3 / W2 是 CCS；G3S 是 C_sleep）
E, TOTAL = 150, 3000


def load(c):
    ev = [json.loads(l) for l in open(f"{BASE}/{c}/events.jsonl", encoding="utf-8")]
    m = {}
    for e in ev:
        if e["kind"] == "metric":
            m[e["tick"]] = e                                            # 中断继续后若有重复 tick，以后写的为准（逐位相同）
    return ev, m


D = {c: load(c) for c in CONDS}
if "--check" in sys.argv:
    for c in CONDS:
        ev, m = D[c]
        ks = sorted(m)
        print(c, "最后 tick", ks[-1] if ks else None, "指标点", len(ks), "间隔 5 无缺",
              ks == list(range(5, ks[-1] + 1, 5)) if ks else None, "事件种类", sorted({e["kind"] for e in ev}))
    sys.exit()

for c in CONDS:
    assert max(D[c][1]) == TOTAL, f"{c} 还没跑完"
REF = "CCS" if "CCS" in CONDS else CONDS[0]                      # 没有 CCS 时用第一个条件取种子与规则日程（各条件已断言相同）
seeds = D[REF][0][0]["seeds"]
n = len(seeds)
M = {c: D[c][1] for c in CONDS}
ticks = list(range(5, TOTAL + 1, 5))
trig = {c: np.array([M[c][t]["trig"] for t in ticks]) for c in CONDS}                   # [时间, 种子]
rule = np.array([M[REF][t]["rule"] for t in ticks])
for c in CONDS:
    assert (np.array([M[c][t]["rule"] for t in ticks]) == rule).all(), "规则日程不一致"
epoch = (np.array(ticks) - 1) // E
n_ep = TOTAL // E

# 阈值：该种子所有条件在该规则上到达过的最低误差 × 2
thr = {}
for i in range(n):
    for r in set(rule[:, i]):
        sel = rule[:, i] == r
        thr[(i, r)] = 2 * min(trig[c][sel, i].min() for c in CONDS)


def ticks_to_thr(c, i, k):
    sel = epoch == k
    r = rule[sel, i][0]
    hit = np.where(trig[c][sel, i] <= thr[(i, r)])[0]
    return (hit[0] + 1) * 5 if len(hit) else 150


kinds = {}                                                                         # (种子, 段) → 新 / 旧
for i in range(n):
    seen = set()
    for k in range(n_ep):
        r = rule[epoch == k, i][0]
        kinds[(i, k)] = "old" if r in seen else "new"; seen.add(r)

T = {c: {(i, k): ticks_to_thr(c, i, k) for i in range(n) for k in range(n_ep)} for c in CONDS}


def per_seed(c, kind, skip_birth=False):
    return np.array([np.mean([T[c][(i, k)] for k in range(n_ep) if kinds[(i, k)] == kind and not (skip_birth and k == 0)]) for i in range(n)])


def judge(name, kind, skip_birth=False):
    L = [f"\n## {name}\n", "| 条件 | 均值 tick | 各种子 |", "|---|---|---|"]
    v = {c: per_seed(c, kind, skip_birth) for c in CONDS}
    for c in CONDS:
        L.append(f"| {c} | {v[c].mean():.1f} | {np.round(v[c], 1).tolist()} |")
    wins = []
    for b in [x for x in ("T_online", "T_periodic") if x in CONDS]:
        d = v[TESTED] - v[b]; rel = d.mean() / v[b].mean(); se = d.std(ddof=1) / np.sqrt(n)
        w = rel <= -0.20 and abs(d.mean()) > 2 * se; wins.append(w)
        L.append(f"\n{TESTED} vs {b}：差 {d.mean():+.1f} tick（{rel:+.1%}），2·SE {2 * se:.1f} → {'胜' if w else '未胜'}")
    verdict = ("支持" if all(wins) else ("部分支持" if any(wins) else "未支持")) if wins else "无标准对照"
    return L, verdict, v


L = [f"# {LABEL} 汇总：{TESTED if TESTED != 'CCS' else 'CCS 个体'} vs 同等算力的标准 Transformer 学习\n",
     f"种子 {seeds}；每种子新规则段数 {[sum(kinds[(i, k)] == 'new' for k in range(n_ep)) for i in range(n)]}、旧规则段数 {[sum(kinds[(i, k)] == 'old' for k in range(n_ep)) for i in range(n)]}"]
La, va, _ = judge(f"{LABEL}a 新规则：首次到达阈值所需 tick（未到记 150）", "new")
Lb, vb, _ = judge(f"{LABEL}b 旧规则恢复：到达阈值所需 tick", "old")
L += La + [f"\n**{LABEL}a：{va}**"] + Lb + [f"\n**{LABEL}b：{vb}**"]

gen_t = [t for t in range(25, TOTAL + 1, 25) if t > 1500]
g = {c: np.array([np.mean([M[c][t]["gen"][i] for t in gen_t]) for i in range(n)]) for c in CONDS}
L.append(f"\n## {LABEL}c 一般本领（tick 1501–3000 一般动力学误差均值）\n")
L.append("| 条件 | 均值 | 各种子 |"); L.append("|---|---|---|")
for c in CONDS:
    L.append(f"| {c} | {g[c].mean():.4f} | {np.round(g[c], 4).tolist()} |")
bases = [x for x in os.environ.get("G3_BASES", "T_online,T_periodic").split(",") if x in CONDS]   # 11-29：论文补基线（预注册 §2.18e）可指定对照
best = min(bases, key=lambda b: g[b].mean()) if bases else TESTED
relc = (g[TESTED].mean() - g[best].mean()) / g[best].mean()
vc = ("支持" if relc <= 0.05 else "未支持") if bases else "无标准对照"
L.append(f"\n{TESTED} vs 较好的标准对照 {best}：{relc:+.1%} → **{LABEL}c：{vc}**")
gate = va == "支持" and vb == "支持" and vc == "支持"
if LABEL == "G3":
    L.append(f"\n**§2.14 第 3 关（给定状态版）：{'通过' if gate else '未通过 → 论文主张改为机制分析'}**")

L.append("\n## 描述\n")
Lx, _, _ = judge("新规则（不含出生时的第 0 段）", "new", skip_birth=True)
L += Lx

def auc(c, kind):                                                                  # 2026-11-24 补的描述（结果出来前）：首次到达阈值不惩罚学会后又忘
    return np.array([np.mean([trig[c][epoch == k, i].mean() for k in range(1, n_ep) if kinds[(i, k)] == kind]) for i in range(n)])


L.append("\n**当前规则误差 AUC（第 1 段起每段平均，同时反映学得快与记得住；新规则 / 旧规则）：** " + "；".join(
    f"{c} {auc(c, 'new').mean():.4f} / {auc(c, 'old').mean():.4f}" for c in CONDS))
L.append("\n**算力（成员梯度步，批 128；一生总计）：** " + "，".join(f"{c} {M[c][TOTAL]['member_steps']}" for c in CONDS))
if "T_online_deup" in CONDS:
    L.append("\n**好奇心与双记忆的分摊（新规则 / 旧规则均值 tick）：** " + "；".join(
        f"{c} {per_seed(c, 'new').mean():.1f} / {per_seed(c, 'old').mean():.1f}" for c in ("T_online", "T_online_deup", "CCS")))
open("results/g3_summary.md" if BASE == "results/g3" else f"{BASE}/summary.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
