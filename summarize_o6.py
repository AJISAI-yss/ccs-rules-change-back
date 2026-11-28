"""O6a 判定（预注册 §2.21 O6a，开跑前写定）。读 results/o6/<条件>_s<种子>.json。
  环境变量 O6_DIR、O6_TOTAL 可指向冒烟数据测试脚本（冒烟结果不进入判定）。
"""
import glob
import json
import os
from collections import Counter

import numpy as np

BASE = os.environ.get("O6_DIR", "results/o6")
TOTAL = int(os.environ.get("O6_TOTAL", "3150"))
E = 150
CONDS = ("O6_replay", "O6_nv", "O6_rand", "O6_drep", "O6_dnv")
R = {}
for f in glob.glob(f"{BASE}/*.json"):
    r = json.load(open(f)); R[(r["cond"], r["seed"])] = r
S = sorted({s for c, s in R if all((c2, s) in R for c2 in CONDS)})
assert S, "没有齐全的种子"
if BASE == "results/o6":                                               # 正式判定：事先写定的种子一个都不能少（不许悄悄丢掉没跑完的种子）
    assert S == list(range(300, 316)), f"种子不齐：{S}"
n, n_ep = len(S), TOTAL // E
ticks = np.array(R[(CONDS[0], S[0])]["ticks"]); assert ticks[-1] == TOTAL, f"没跑完：{ticks[-1]}"
epoch = (ticks - 1) // E
trig = {c: np.array([R[(c, s)]["trig"] for s in S]) for c in CONDS}
rule = np.array([R[(CONDS[0], s)]["rule"] for s in S])
HELD_EP = n_ep - 1
kinds = {}
for i in range(n):
    seen = set()
    for k in range(n_ep):
        r = rule[i, epoch == k][0]
        kinds[(i, k)] = "held" if k == HELD_EP else ("old" if r in seen else "new"); seen.add(r)


def auc(c, kind):
    return np.array([np.mean([trig[c][i, epoch == k].mean() for k in range(1, n_ep) if kinds[(i, k)] == kind] or [np.nan]) for i in range(n)])


gt = np.array(R[(CONDS[0], S[0])]["gen_ticks"]); gsel = (gt > TOTAL * 1500 // 3150) & (gt <= TOTAL * 3000 // 3150)
G = {c: np.array([np.mean(np.array(R[(c, s)]["gen"])[gsel]) for s in S]) for c in CONDS}
AO, AN, AH = ({c: auc(c, k) for c in CONDS} for k in ("old", "new", "held"))


def cmp(a, b, thr):
    d = a - b; rel = d.mean() / b.mean(); se2 = 2 * d.std(ddof=1) / np.sqrt(len(d))
    return bool(rel <= -thr and abs(d.mean()) > se2), rel, se2


def rel_ci(a, b, B=4000, seed=0):
    """配对相对差（均值差 ÷ b 的均值）的 bootstrap 95% 区间（按种子重抽）。"""
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(a), (B, len(a)))
    v = (a[idx] - b[idx]).mean(1) / b[idx].mean(1)
    return np.percentile(v, [2.5, 97.5])


L = ["# O6a 汇总：观点机制叠在双记忆上；认对 vs 标签隔离\n",
     f"种子 {S}（{n} 个）\n",
     "| 条件 | 旧规则 AUC | 新规则 AUC | 留出类型 AUC | 一般本领（tick 1501–3000） | 算力（成员步） | 最终观点数 |", "|---|---|---|---|---|---|---|"]
for c in CONDS:
    L.append(f"| {c} | {AO[c].mean():.4f} | {AN[c].mean():.4f} | {AH[c].mean():.4f} | {G[c].mean():.4f} | "
             f"{np.mean([R[(c, s)]['member_steps'] for s in S]):.0f} | {np.mean([R[(c, s)]['n_ctx'] for s in S]):.1f} |")
L.append("\n## 判据\n")
o0, r0, s0 = cmp(AO["O6_nv"], AO["O6_replay"], 0.20)
L.append(f"**O6-⓪（L7 效果在新种子上复现）：** 旧规则 AUC nv vs replay {r0:+.1%}（2·SE {s0:.4f}）→ **{'复现' if o0 else '未复现'}**")
o1, r1, s1 = cmp(AO["O6_dnv"], AO["O6_drep"], 0.05)
g1 = (G["O6_dnv"].mean() - G["O6_drep"].mean()) / G["O6_drep"].mean()
v1 = o1 and g1 <= 0.05
L.append(f"**O6-①（主判据：叠在双记忆上的增益）：** 旧规则 AUC dnv vs drep {r1:+.1%}（2·SE {s1:.4f}）；一般本领 {g1:+.1%}（门槛 +5%）→ **{'支持' if v1 else '未支持'}**")
o2, r2, s2 = cmp(AO["O6_nv"], AO["O6_rand"], 0.05)
ci2 = rel_ci(AO["O6_nv"], AO["O6_rand"])
v2 = "支持（认对有用）" if o2 else ("未支持；区间在 ±5% 内 → 实际等价（隔离本身就够）" if ci2[0] > -0.05 and ci2[1] < 0.05 else "未支持；不确定")
L.append(f"**O6-②（认对的价值）：** 旧规则 AUC nv vs rand {r2:+.1%}（2·SE {s2:.4f}；配对相对差 95% 区间 [{ci2[0]:+.1%}, {ci2[1]:+.1%}]）→ **{v2}**")
L.append("\n## 描述\n")
for a, b in [("O6_nv", "O6_replay"), ("O6_dnv", "O6_drep"), ("O6_nv", "O6_rand"), ("O6_rand", "O6_replay"), ("O6_drep", "O6_replay"), ("O6_dnv", "O6_nv")]:
    parts = []
    for nm, M in (("旧", AO), ("新", AN), ("留出", AH), ("一般", G)):
        _, r, s2_ = cmp(M[a], M[b], 0); d = M[a] - M[b]
        parts.append(f"{nm} {r:+.1%}{'*' if abs(d.mean()) > s2_ else ''}")
    L.append(f"- {a} vs {b}：" + "，".join(parts) + "（* = 过 2·SE）")
for c in ("O6_nv", "O6_rand", "O6_dnv"):
    nk = Counter(e["what"] for s in S for e in R[(c, s)]["events"] if e["kind"] == "adopt")
    nd = np.mean([sum(e["kind"] == "doubt" for e in R[(c, s)]["events"]) for s in S])
    L.append(f"- {c}：每生质疑 {nd:.1f} 次；采用 新情形 {nk['new'] / n:.1f} / 回到旧观点 {nk['recall'] / n:.1f} / 维持 {nk['stay'] / n:.1f}")
for c in ("O6_drep", "O6_dnv"):
    uf = np.mean([np.mean(R[(c, s)]["use_fast"]) for s in S])
    L.append(f"- {c}：门控用快记忆的动作比例（全程平均）{uf:.3f}")
L.append("- 逐种子 旧规则 AUC：")
for c in CONDS:
    L.append(f"  - {c}: {np.round(AO[c], 3).tolist()}")
L.append(f"- 墙钟（秒/run）：" + "，".join(f"{c} {np.mean([R[(c, s)]['wall_s'] for s in S]):.0f}" for c in CONDS))
outp = "results/o6_summary.md" if BASE == "results/o6" else f"{BASE}/summary.md"
open(outp, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
