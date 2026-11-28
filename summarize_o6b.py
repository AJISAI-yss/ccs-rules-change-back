"""O6b 判定（预注册 §2.21 O6b，2026-11-26 晚写定，开跑前）。读 results/o6b/<条件>_s<种子>.json。
  O6b-①（重复减少）：一生末的活观点数，O6b_merge 比 O6_nv 少 ≥ 50%（配对相对差）且 > 2·SE。
  O6b-②（不伤旧规则）：旧规则 AUC，O6b_merge 不比 O6_nv 差超过 5%（点估计；同时报配对相对差 95% bootstrap 区间）。
  ① ② 都满足 → 支持；只 ① → 部分支持（合并减少了重复但伤了旧规则）；① 不满足 → 未支持。
  描述：新规则 / 留出类型 AUC、一般本领、回到旧规则时用回上次观点的比例、观点与规则的 NMI、合并次数、
        "错合并"比例（被合并的两个观点各自最常对应的规则不同）。环境变量 O6B_DIR、O6B_TOTAL 只用于测代码。
"""
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BASE = os.environ.get("O6B_DIR", "results/o6b")
TOTAL = int(os.environ.get("O6B_TOTAL", "3150"))
E, CONDS = 150, ("O6_nv", "O6b_merge")
R = {}
for f in glob.glob(f"{BASE}/*.json"):
    r = json.load(open(f)); R[(r["cond"], r["seed"])] = r
S = sorted({s for c, s in R if all((c2, s) in R for c2 in CONDS)})
if BASE == "results/o6b":
    assert S == list(range(320, 336)), f"种子不齐：{S}"
n, n_ep = len(S), TOTAL // E
ticks = np.array(R[(CONDS[0], S[0])]["ticks"]); assert ticks[-1] == TOTAL
epoch = (ticks - 1) // E
rule = np.array([R[(CONDS[0], s)]["rule"] for s in S])
kinds = {}
for i in range(n):
    seen = set()
    for k in range(n_ep):
        r = rule[i, epoch == k][0]
        kinds[(i, k)] = "held" if k == n_ep - 1 else ("old" if r in seen else "new"); seen.add(r)


def auc(c, kind):
    tr = np.array([R[(c, s)]["trig"] for s in S])
    return np.array([np.nanmean([tr[i, epoch == k].mean() for k in range(1, n_ep) if kinds[(i, k)] == kind] or [np.nan]) for i in range(n)])


def nmi(a, b):
    a, b = np.asarray(a), np.asarray(b); m = len(a)
    pa, pb, pab = Counter(a), Counter(b), Counter(zip(a, b))
    I = sum(v / m * np.log(v * m / (pa[x] * pb[y])) for (x, y), v in pab.items())
    H = lambda p: -sum(v / m * np.log(v / m) for v in p.values())
    return 2 * I / (H(pa) + H(pb)) if H(pa) + H(pb) > 0 else 0.0


def recall_rate(c, i):
    cur = np.array(R[(c, S[i])]["cur"]); last, hit = {}, []
    for k in range(1, n_ep):
        m = epoch == k; r = rule[i, m][0]; ce = cur[m]
        if r in last:
            ch = ce[ce != ce[0]]
            hit.append((ch[0] if len(ch) else ce[0]) == last[r] or ce[-1] == last[r])
        last[r] = ce[-1]
    return np.mean(hit) if hit else np.nan


def boot(a, b, B=4000):
    rng = np.random.default_rng(0); ix = rng.integers(0, len(a), (B, len(a)))
    v = (a[ix] - b[ix]).mean(1) / b[ix].mean(1); return np.percentile(v, [2.5, 97.5])


L = [f"# O6b 汇总：合并重复的观点\n", f"种子 {S}（{n} 个）\n",
     "| 条件 | 旧规则 AUC | 新规则 AUC | 留出 AUC | 一般本领 | 一生末活观点 | 用回上次观点 | NMI |", "|---|---|---|---|---|---|---|---|"]
AO = {c: auc(c, "old") for c in CONDS}
NA = {c: np.array([R[(c, s)]["n_alive"][-1] for s in S], float) for c in CONDS}
G = {c: np.array([np.mean([g for t, g in zip(R[(c, s)]["gen_ticks"], R[(c, s)]["gen"]) if TOTAL * 1500 // 3150 < t <= TOTAL * 3000 // 3150]) for s in S]) for c in CONDS}
for c in CONDS:
    rr = [recall_rate(c, i) for i in range(n)]
    nm = [nmi(rule[i, epoch >= 1], np.array(R[(c, S[i])]["cur"])[epoch >= 1]) for i in range(n)]
    L.append(f"| {c} | {AO[c].mean():.4f} | {auc(c, 'new').mean():.4f} | {auc(c, 'held').mean():.4f} | {G[c].mean():.4f} | {NA[c].mean():.1f} | {np.nanmean(rr):.0%} | {np.mean(nm):.2f} |")
d = NA["O6b_merge"] - NA["O6_nv"]; rel1 = d.mean() / NA["O6_nv"].mean(); se1 = 2 * d.std(ddof=1) / np.sqrt(n)
v1 = rel1 <= -0.5 and abs(d.mean()) > se1
d2 = AO["O6b_merge"] - AO["O6_nv"]; rel2 = d2.mean() / AO["O6_nv"].mean(); ci2 = boot(AO["O6b_merge"], AO["O6_nv"])
v2 = rel2 <= 0.05
L.append(f"\n**O6b-①（重复减少）：** 活观点 {rel1:+.1%}（差 {d.mean():+.1f}，2·SE {se1:.1f}）→ **{'满足' if v1 else '不满足'}**")
L.append(f"**O6b-②（不伤旧规则）：** 旧规则 AUC {rel2:+.1%}（95% 区间 [{ci2[0]:+.1%}, {ci2[1]:+.1%}]，门槛 +5%）→ **{'满足' if v2 else '不满足'}**")
L.append(f"\n**O6b：{'支持' if v1 and v2 else ('部分支持（合并减少了重复但伤了旧规则）' if v1 else '未支持')}**")
mg = [m for s in S for m in R[("O6b_merge", s)]["merges"]]
wrong = 0; tot = 0
for s in S:
    r_ = R[("O6b_merge", s)]; cur = np.array(r_["cur"]); rl = np.array(r_["rule"])
    major = {j: Counter(rl[cur == j]).most_common(1)[0][0] for j in set(cur)}
    for m in r_["merges"]:
        if m["into"] in major and m["from"] in major:
            tot += 1; wrong += major[m["into"]] != major[m["from"]]
L.append(f"\n- 描述：每生合并 {len(mg) / n:.1f} 次；可判断的合并里\"错合并\" {wrong}/{tot}；旧规则 AUC 逐种子差 {np.round(d2, 3).tolist()}")
open(f"{BASE}/../o6b_summary.md" if BASE == "results/o6b" else f"{BASE}/summary.md", "w", encoding="utf-8", newline="").write("\n".join(L) + "\n")
print("\n".join(L))
