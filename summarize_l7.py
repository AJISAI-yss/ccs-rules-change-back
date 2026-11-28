"""L7 判定（预注册 §2.16 L7，开跑前写定）。读 results/life7/<条件>_s<种子>.json。
  环境变量 L7_DIR、L7_TOTAL 可指向冒烟数据测试脚本（冒烟结果不进入判定）。
"""
import glob
import json
import os
from collections import Counter

import numpy as np

BASE = os.environ.get("L7_DIR", "results/life7")
TOTAL = int(os.environ.get("L7_TOTAL", "3150"))
E = 150
CONDS = ("L7_replay", "L7_hyp", "L7_passive", "L7_noverify", "L7_dual")
R = {}
for f in glob.glob(f"{BASE}/*.json"):
    r = json.load(open(f)); R[(r["cond"], r["seed"])] = r
S = sorted({s for c, s in R if all((c2, s) in R for c2 in CONDS)})
assert S, "没有齐全的种子"
n, n_ep = len(S), TOTAL // E
ticks = np.array(R[(CONDS[0], S[0])]["ticks"]); assert ticks[-1] == TOTAL, f"没跑完：{ticks[-1]}"
epoch = (ticks - 1) // E
trig = {c: np.array([R[(c, s)]["trig"] for s in S]) for c in CONDS}
rule = np.array([R[(CONDS[0], s)]["rule"] for s in S])
HELD_EP = n_ep - 1                                                     # 最后一段是留出的规则类型
kinds = {}
for i in range(n):
    seen = set()
    for k in range(n_ep):
        r = rule[i, epoch == k][0]
        kinds[(i, k)] = "held" if k == HELD_EP else ("old" if r in seen else "new"); seen.add(r)


def auc(c, kind):
    return np.array([np.mean([trig[c][i, epoch == k].mean() for k in range(1, n_ep) if kinds[(i, k)] == kind]) for i in range(n)])


gt = np.array(R[(CONDS[0], S[0])]["gen_ticks"]); gsel = (gt > 1500) & (gt <= 3000)
G = {c: np.array([np.mean(np.array(R[(c, s)]["gen"])[gsel]) for s in S]) for c in CONDS}
AO, AN, AH = ({c: auc(c, k) for c in CONDS} for k in ("old", "new", "held"))


def cmp(a, b, thr):
    d = a - b; rel = d.mean() / b.mean(); se2 = 2 * d.std(ddof=1) / np.sqrt(len(d))
    return bool(rel <= -thr and abs(d.mean()) > se2), rel, se2


def adopt_stats(c, s):
    ev = R[(c, s)]["events"]
    ad = [e for e in ev if e["kind"] == "adopt"]
    doubts = [e for e in ev if e["kind"] == "doubt"]
    near = lambda t: (t % E) < 10 and t >= E                          # 换规则后 10 tick 内
    dur = [e["n_ver"] for e in ad if near(e["tick"] - e["n_ver"])]
    false_d = [e for e in doubts if not ((e["tick"] % E) < 30 and e["tick"] >= E)]
    return ad, doubts, dur, false_d


def purity(c, s):
    """每段结束时采用的观点：同一规则是否总落在同一个观点上、不同规则是否分开。"""
    r_ = R[(c, s)]
    cur = np.array(r_["cur"]); end = [cur[(epoch == k)][-1] for k in range(1, HELD_EP)]
    rs = [rule[S.index(s), epoch == k][0] for k in range(1, HELD_EP)]
    by_rule = {}
    for r0, c0 in zip(rs, end):
        by_rule.setdefault(r0, []).append(c0)
    pur = np.mean([Counter(v).most_common(1)[0][1] / len(v) for v in by_rule.values()])
    major = {r0: Counter(v).most_common(1)[0][0] for r0, v in by_rule.items()}
    shared = len(major) - len(set(major.values()))                    # 主观点被几条规则共用
    return pur, shared


L = ["# L7 汇总：内循环——质疑、假设、验证、改观点\n",
     f"种子 {S}；第 1–{HELD_EP - 1} 段新规则 {[sum(kinds[(i, k)] == 'new' for k in range(1, n_ep)) for i in range(n)]}、"
     f"旧规则 {[sum(kinds[(i, k)] == 'old' for k in range(1, n_ep)) for i in range(n)]}；第 {HELD_EP} 段为留出的规则类型\n",
     "| 条件 | 旧规则 AUC | 新规则 AUC | 留出类型 AUC | 一般本领（tick 1501–3000） | 算力（成员步） |", "|---|---|---|---|---|---|"]
for c in CONDS:
    L.append(f"| {c} | {AO[c].mean():.4f} | {AN[c].mean():.4f} | {AH[c].mean():.4f} | {G[c].mean():.4f} | {R[(c, S[0])]['member_steps']} |")

L.append("\n## 判据\n")
o, r1, s1 = cmp(AO["L7_hyp"], AO["L7_replay"], 0.20)
L.append(f"**L7a（回到旧规则，主判据）：** hyp vs replay {r1:+.1%}（2·SE {s1:.4f}）→ **{'支持' if o else '未支持'}**")
o, r1, s1 = cmp(AN["L7_hyp"], AN["L7_replay"], 0.20)
L.append(f"**L7b（新规则）：** hyp vs replay {r1:+.1%}（2·SE {s1:.4f}）→ **{'支持' if o else '未支持'}**")
d = G["L7_hyp"] - G["L7_replay"]; rel = d.mean() / G["L7_replay"].mean()
L.append(f"**L7c（一般本领不掉）：** hyp vs replay {rel:+.1%} → **{'支持' if rel <= 0.05 else '未支持'}**（门槛 +5%）")
o, r1, s1 = cmp(AH["L7_hyp"], AH["L7_replay"], 0.20)
L.append(f"**L7d（留出的变化类型，H4）：** hyp vs replay {r1:+.1%}（2·SE {s1:.4f}）→ **{'支持' if o else '未支持'}**")
o, r1, s1 = cmp(AO["L7_hyp"], AO["L7_noverify"], 0.10)
L.append(f"**L7e（验证的价值）：** 旧规则 AUC hyp vs noverify {r1:+.1%}（2·SE {s1:.4f}）→ **{'支持' if o else '未支持'}**")
dh = np.array([np.mean(adopt_stats("L7_hyp", s)[2] or [np.nan]) for s in S])
dp = np.array([np.mean(adopt_stats("L7_passive", s)[2] or [np.nan]) for s in S])
ok = ~np.isnan(dh) & ~np.isnan(dp)
L.append(f"**L7f（主动验证的价值）：** 开跑前校准得出的门槛（LR_THR = 1874.7）高于实际出现过的正确领先幅度，几乎每次质疑都验证满 20 tick，"
         f"验证时长无法区分 hyp 与 passive → **无法判定**（开跑前已改为描述）。验证 tick 数：hyp {np.nanmean(dh):.1f}，passive {np.nanmean(dp):.1f}")


def accuracy(c, s):
    """采用是否正确（与校准同一口径）：换规则后 10 tick 内开始的质疑，旧规则 → 上次这条规则那段结束时的观点、新规则 → new；其余 → 维持现状。"""
    r_ = R[(c, s)]; i = S.index(s)
    cur = np.array(r_["cur"]); endc = {k: int(cur[epoch == k][-1]) for k in range(n_ep)}
    ok_, tot = 0, 0
    ev = r_["events"]
    for e in ev:
        if e["kind"] != "doubt":
            continue
        t0, ep = e["tick"], e["tick"] // E
        if t0 % E < 10 and ep >= 1:
            rr = rule[i, epoch == ep][0]; prev = [k for k in range(ep) if rule[i, epoch == k][0] == rr]
            ans = ("recall", endc[prev[-1]]) if prev else ("new", None)
        else:
            ans = ("stay", None)
        ad = next((a for a in ev if a["kind"] == "adopt" and a["tick"] >= t0), None)
        if ad is None:
            continue
        tot += 1
        if ans[0] == "new":
            ok_ += ad["what"] == "new"
        elif ans[0] == "recall":
            ok_ += (ad["what"] == "recall" and ad["ctx"] == ans[1]) or (ad["what"] == "stay" and ad["prev"] == ans[1])
        else:
            ok_ += ad["what"] == "stay"
    return ok_ / tot if tot else np.nan

L.append("\n## 描述\n")
for c in ("L7_hyp", "L7_passive", "L7_noverify"):
    st = [adopt_stats(c, s) for s in S]
    nk = Counter(e["what"] for a in st for e in a[0])
    pu = [purity(c, s) for s in S]
    L.append(f"- {c}：每生质疑 {np.mean([len(a[1]) for a in st]):.1f} 次（不在换规则后 30 tick 内的 {np.mean([len(a[3]) for a in st]):.1f} 次）；"
             f"采用结果 新情形 {nk['new'] / n:.1f} / 回到旧观点 {nk['recall'] / n:.1f} / 维持 {nk['stay'] / n:.1f}（每生）；"
             f"最终观点数 {np.mean([R[(c, s)]['n_ctx'] for s in S]):.1f}（真实规则 ≤ 7）；同一规则落在同一观点的比例 {np.mean([p[0] for p in pu]):.2f}，"
             f"主观点被不同规则共用 {np.mean([p[1] for p in pu]):.1f} 处")
for c in ("L7_hyp",):
    for b in ("L7_dual",):
        _, a1, b1 = cmp(AO[c], AO[b], 0); _, a2, b2 = cmp(AN[c], AN[b], 0); _, a3, b3 = cmp(G[c], G[b], 0)
        L.append(f"- {c} vs {b}（2 倍算力）：旧规则 {a1:+.1%}（2·SE {b1:.4f}），新规则 {a2:+.1%}（2·SE {b2:.4f}），一般本领 {a3:+.1%}（2·SE {b3:.4f}）")
for c in ("L7_hyp", "L7_passive", "L7_noverify"):
    acc = np.array([accuracy(c, s) for s in S])
    L.append(f"- {c} 采用正确的比例（描述，口径同校准）：{np.nanmean(acc):.2f} {np.round(acc, 2).tolist()}")
L.append(f"- 墙钟（秒/run）：" + "，".join(f"{c} {np.mean([R[(c, s)]['wall_s'] for s in S]):.0f}" for c in CONDS))
outp = "results/life7_summary.md" if BASE == "results/life7" else f"{BASE}/summary.md"
open(outp, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
