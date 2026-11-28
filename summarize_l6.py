"""L6 判定（预注册 §2.16 L6）。读 results/life6/<条件>_s<种子>.json。

主判据为"开跑后、结果出来前的修订"（当前规则误差 AUC + 中点判据 + L6d 时机对照）；原判据（首次到达阈值）照算并列。
  python summarize_l6.py            完整判定
  环境变量 L6_DIR、L6_TOTAL 可指向冒烟数据测试脚本（冒烟结果不进入判定）。
"""
import glob
import json
import os

import numpy as np

BASE = os.environ.get("L6_DIR", "results/life6")
TOTAL = int(os.environ.get("L6_TOTAL", "3000"))
E = 150
CONDS = ("L6_fast", "L6_slow", "L6_rule", "L6_strat", "L6_dual")
R = {}
for f in glob.glob(f"{BASE}/*.json"):
    r = json.load(open(f)); R[(r["cond"], r["seed"])] = r
S = sorted({s for c, s in R if all((c2, s) in R for c2 in CONDS)})
assert S, "没有齐全的种子"
HAVE_SHIFT = all(("L6_shift", s) in R for s in S)
ALL = CONDS + (("L6_shift",) if HAVE_SHIFT else ())
n, n_ep = len(S), TOTAL // E
ticks = np.array(R[(CONDS[0], S[0])]["ticks"])
assert ticks[-1] == TOTAL, f"没跑完：{ticks[-1]}"
epoch = (ticks - 1) // E
trig = {c: np.array([R[(c, s)]["trig"] for s in S]) for c in ALL}                  # [种子, 时间]
rule = np.array([R[(CONDS[0], s)]["rule"] for s in S])
for c in ALL:
    assert (np.array([R[(c, s)]["rule"] for s in S]) == rule).all(), "规则日程不一致"

kinds = {}
for i in range(n):
    seen = set()
    for k in range(n_ep):
        r = rule[i, epoch == k][0]
        kinds[(i, k)] = "old" if r in seen else "new"; seen.add(r)


def cmp(a, b, thr_rel):
    """a 比 b 低（好）至少 thr_rel，且差 > 2·SE。"""
    d = a - b; rel = d.mean() / b.mean(); se2 = 2 * d.std(ddof=1) / np.sqrt(len(d))
    return bool(rel <= -thr_rel and abs(d.mean()) > se2), rel, se2


def below_mid(x, a, b):
    """x 低于 a、b 的逐种子中点，且差 > 2·SE；返回（是否、补上的差距比例）。"""
    mid = (a + b) / 2; d = x - mid; se2 = 2 * d.std(ddof=1) / np.sqrt(len(d))
    frac = (np.maximum(a, b).mean() - x.mean()) / abs(a.mean() - b.mean())
    return bool(d.mean() < 0 and abs(d.mean()) > se2), frac


# —— 指标 ——
def auc(c, kind=None):
    return np.array([np.mean([trig[c][i, epoch == k].mean() for k in range(1, n_ep) if kind is None or kinds[(i, k)] == kind]) for i in range(n)])


def end_err(c):
    late = ((ticks - 1) % E) >= E - 25
    return np.array([np.mean([trig[c][i, (epoch == k) & late].mean() for k in range(1, n_ep)]) for i in range(n)])


gsel = ticks > TOTAL // 2
G = {c: np.array([np.mean(np.array(R[(c, s)]["gen"])[gsel]) for s in S]) for c in ALL}
A = {c: auc(c) for c in ALL}

L = ["# L6 汇总：因材施教——按情境自己选学法\n",
     f"种子 {S}；每种子新规则段 {[sum(kinds[(i, k)] == 'new' for k in range(1, n_ep)) for i in range(n)]}、"
     f"旧规则段 {[sum(kinds[(i, k)] == 'old' for k in range(1, n_ep)) for i in range(n)]}（第 1–{n_ep - 1} 段）\n",
     "| 条件 | 当前规则误差 AUC | 新规则段 | 旧规则段 | 段末 25 tick | 一般本领（后半生） | 算力（成员步） |", "|---|---|---|---|---|---|---|"]
for c in ALL:
    L.append(f"| {c} | {A[c].mean():.4f} | {auc(c, 'new').mean():.4f} | {auc(c, 'old').mean():.4f} | {end_err(c).mean():.4f} | "
             f"{G[c].mean():.4f} | {R[(c, S[0])]['member_steps']} |")

# —— 主判据（修订） ——
L.append("\n## 主判据（开跑后、结果出来前修订）\n")
o1, r1, s1 = cmp(A["L6_fast"], A["L6_slow"], 0.10)
o2, r2, s2 = cmp(G["L6_slow"], G["L6_fast"], 0.10)
dil = o1 and o2
L.append(f"**两难核对：** fast 的 AUC 比 slow {r1:+.1%}（2·SE {s1:.4f}）{'✓' if o1 else '✗'}；slow 的一般本领比 fast {r2:+.1%}（2·SE {s2:.4f}）"
         f"{'✓' if o2 else '✗'} → {'两难存在' if dil else '没有需要调和的两难，L6a′、L6b′ 无法判定'}")
for name, c in (("L6a′（手写的因材施教）", "L6_rule"), ("L6b′（自己学会的因材施教，主判据）", "L6_strat")):
    oa, fa = below_mid(A[c], A["L6_fast"], A["L6_slow"])
    og, fg = below_mid(G[c], G["L6_fast"], G["L6_slow"])
    v = ("支持" if oa and og else "未支持") if dil else "无法判定"
    L.append(f"**{name}：** AUC 补上差距 {fa:.0%}（低于中点且 > 2·SE：{'✓' if oa else '✗'}）；一般本领补上差距 {fg:.0%}（{'✓' if og else '✗'}）→ **{v}**")


def choice_frac(s, ctx, start_min=TOTAL // 2):
    segs = [g for g in R[("L6_strat", s)]["segments"] if not g["birth"] and g["ctx"] == ctx and g["start"] >= start_min]
    return np.mean([g["arm"] == "fast" for g in segs]) if segs else np.nan


pS = np.array([choice_frac(s, "S") for s in S]); pC = np.array([choice_frac(s, "C") for s in S])


def off_half(p, ge):
    m, se2 = np.nanmean(p), 2 * np.nanstd(p, ddof=1) / np.sqrt(np.sum(~np.isnan(p)))
    return (m >= 0.7 if ge else m <= 0.3) and abs(m - 0.5) > se2


okc = off_half(pS, True) and off_half(pC, False)
L.append(f"**L6c（学到的对应关系，后半生）：** 意外段选 fast {np.nanmean(pS):.2f} {np.round(pS, 2).tolist()}；平时段选 fast {np.nanmean(pC):.2f} "
         f"{np.round(pC, 2).tolist()} → **{'支持' if okc else '未支持'}**")
if HAVE_SHIFT:
    od, rd, sd = cmp(A["L6_rule"], A["L6_shift"], 0.10)
    _, rg, sg = cmp(G["L6_rule"], G["L6_shift"], 0)
    fr = [np.mean(R[(c, s)]["mode"]) for c in ("L6_rule", "L6_shift") for s in S]
    L.append(f"**L6d（时机是关键）：** L6_rule 的 AUC 比 L6_shift {rd:+.1%}（2·SE {sd:.4f}）→ **{'支持' if od else '未支持'}**"
             f"（一般本领 {rg:+.1%}，2·SE {sg:.4f}；fast 占比 rule {np.mean(fr[:n]):.3f} / shift {np.mean(fr[n:]):.3f}）")
else:
    L.append("**L6d（时机是关键）：** L6_shift 还没跑完，暂不判定。")

# —— 原判据（照算并列） ——
thr = {}
for i in range(n):
    for r in set(rule[i]):
        sel = rule[i] == r
        thr[(i, r)] = 2 * min(trig[c][i, sel].min() for c in CONDS)


def ttt(c, i, k):
    sel = epoch == k
    hit = np.where(trig[c][i, sel] <= thr[(i, rule[i, sel][0])])[0]
    return (hit[0] + 1) * 5 if len(hit) else 150


T = {c: np.array([[ttt(c, i, k) for k in range(n_ep)] for i in range(n)]) for c in ALL}


def rec(c, kind=None, eps=range(1, 10 ** 9)):
    return np.array([np.mean([T[c][i, k] for k in range(1, n_ep) if k in eps and (kind is None or kinds[(i, k)] == kind)]) for i in range(n)])


REC = {c: rec(c) for c in ALL}
L.append("\n## 原判据（首次到达共同阈值的 tick 数；照算并列）\n")
L.append("| 条件 | 恢复 tick | 新规则段 | 旧规则段 |"); L.append("|---|---|---|---|")
for c in ALL:
    L.append(f"| {c} | {REC[c].mean():.1f} | {rec(c, 'new').mean():.1f} | {rec(c, 'old').mean():.1f} |")
okg1, relg1, seg1 = cmp(REC["L6_fast"], REC["L6_slow"], 0.60)
okg2, relg2, seg2 = cmp(G["L6_slow"], G["L6_fast"], 0.20)
gap_ok = okg1 and okg2
L.append(f"\n差距核对：fast 恢复比 slow {relg1:+.1%}（2·SE {seg1:.1f}，要求 ≤ −60%）{'✓' if okg1 else '✗'}；"
         f"slow 一般本领比 fast {relg2:+.1%}（要求 ≤ −20%）{'✓' if okg2 else '✗'} → {'差距足够' if gap_ok else '差距不够，原 L6a、L6b 无法判定'}")
for name, c in (("原 L6a", "L6_rule"), ("原 L6b", "L6_strat")):
    p1, q1, t1 = cmp(REC[c], REC["L6_slow"], 0.30)
    p2, q2, t2 = cmp(G[c], G["L6_fast"], 0.10)
    v = ("支持" if (p1 and p2) else "未支持") if gap_ok else "无法判定"
    L.append(f"- {name}：恢复 vs slow {q1:+.1%}（2·SE {t1:.1f}）{'✓' if p1 else '✗'}；一般本领 vs fast {q2:+.1%}{'✓' if p2 else '✗'} → {v}")

# —— 描述 ——
L.append("\n## 描述\n")
for c in ("L6_rule", "L6_strat"):
    _, a1, b1 = cmp(A[c], A["L6_dual"], 0); _, a2, b2 = cmp(G[c], G["L6_dual"], 0)
    L.append(f"- {c} vs 双记忆（2 倍算力）：AUC {a1:+.1%}（2·SE {b1:.4f}），一般本领 {a2:+.1%}（2·SE {b2:.4f}）")
_, a5, b5 = cmp(A["L6_strat"], A["L6_rule"], 0); _, a6, b6 = cmp(G["L6_strat"], G["L6_rule"], 0)
L.append(f"- L6_strat vs L6_rule：AUC {a5:+.1%}（2·SE {b5:.4f}），一般本领 {a6:+.1%}（2·SE {b6:.4f}）")
own = {c: np.array([np.mean(R[(c, s)]["e"][TOTAL // 2:]) for s in S]) for c in ALL if c != "L6_dual"}
L.append("- 学习者自己的目标（新经历上的误差 e，后半生平均）：" + "，".join(f"{c} {own[c].mean():.4f}" for c in own))
for lab, lo, hi in (("前 5 个意外段", 0, 5), ("第 6 个起的意外段", 5, 10 ** 9)):
    v = []
    for s in S:
        segs = [g for g in R[("L6_strat", s)]["segments"] if not g["birth"] and g["ctx"] == "S"][lo:hi]
        if segs:
            v.append(np.mean([g["arm"] == "fast" for g in segs]))
    L.append(f"- L6_strat {lab}选 fast 的比例：{np.mean(v):.2f}（{len(v)} 个种子）")
for c in ALL:
    if c == "L6_dual":
        continue
    hits, fa, nal = [], [], []
    for s in S:
        al = np.array(R[(c, s)]["alarms"]); nal.append(len(al))
        ch = [k * E for k in range(1, n_ep)]
        hits.append(np.mean([((al >= t) & (al < t + 10)).any() for t in ch]))
        fa.append(np.mean([not any(t <= x < t + 30 for t in ch) for x in al]) if len(al) else np.nan)
    frm = np.mean([np.mean(R[(c, s)]["mode"][TOTAL // 2:]) for s in S])
    L.append(f"- {c} 报警：每生 {np.mean(nal):.0f} 次；换规则后 10 tick 内报警的比例 {np.mean(hits):.2f}；"
             f"不在换规则后 30 tick 内的报警占 {np.nanmean(fa):.2f}；后半生 fast 学法占 {frm:.2f}")
L.append(f"- 墙钟（秒/run）：" + "，".join(f"{c} {np.mean([R[(c, s)]['wall_s'] for s in S]):.0f}" for c in ALL))
outp = "results/life6_summary.md" if BASE == "results/life6" else f"{BASE}/summary.md"
open(outp, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
