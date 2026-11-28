"""论文附录 D：首次到达阈值的定义换成几种不同口径后，主实验与环境 2 复现的规则优势是否稳健（只读已有日志）。
python tools/threshold_sensitivity.py → results/threshold_sensitivity.md

口径：
  common×k   ：共同阈值 = 该种子、该规则上所有条件一生中的最低误差 × k（k = 1.5 / 2（原登记）/ 3）；
  own×2      ：每个条件用自己在该规则上的最低误差 × 2（早期实验用过、会冤枉学得更好的条件的口径）；
  ref×2      ：只用两种标准做法（在线回放、定期重训）的最低误差 × 2，不含被检验的条件，消除"阈值依赖被检验条件"的循环；
  abs q      ：固定的绝对阈值 = 该环境全部条件、全部种子在全部规则上误差的 q 分位数（q = 10% / 25%）。
"""
import json

import numpy as np

E, TOTAL = 150, 3000
COND = ["CCS", "T_online", "T_online_deup", "T_periodic"]
NAME = {"CCS": "CCS", "T_online": "在线回放", "T_periodic": "定期重训"}


def load(base):
    trig, rule = {}, None
    for c in COND:
        m = {}
        for l in open(f"{base}/{c}/events.jsonl", encoding="utf-8"):
            e = json.loads(l)
            if e["kind"] == "metric":
                m[e["tick"]] = e
        ticks = list(range(5, TOTAL + 1, 5))
        trig[c] = np.array([m[t]["trig"] for t in ticks])
        r = np.array([m[t]["rule"] for t in ticks])
        assert rule is None or (r == rule).all(); rule = r
    return trig, rule


def first_reach(trig, rule, thr_of):
    ticks = np.arange(5, TOTAL + 1, 5); ep = (ticks - 1) // E; n = rule.shape[1]
    out = {c: {"new": [], "old": []} for c in COND}
    for i in range(n):
        per = {c: {"new": [], "old": []} for c in COND}
        seen = set()
        for k in range(TOTAL // E):
            sel = ep == k; r = rule[sel, i][0]; kind = "old" if r in seen else "new"; seen.add(r)
            for c in COND:
                hit = np.where(trig[c][sel, i] <= thr_of(c, i, r))[0]
                per[c][kind].append((hit[0] + 1) * 5 if len(hit) else 150)
        for c in COND:
            for kind in ("new", "old"):
                out[c][kind].append(np.mean(per[c][kind]))
    return {c: {k: np.array(v) for k, v in d.items()} for c, d in out.items()}


L = ["# 首次到达阈值的敏感性（论文附录 D）", "", __doc__.split("口径：", 1)[1].strip(), "",
     "数字为 CCS 相对对照的变化（配对，种子内先平均）：(CCS − 对照) / 对照；括号里是 2·SE 是否满足（✓ = 差值 > 2·SE 且 ≤ −20%）。", ""]
for env, base in (("环境 1（主实验）", "results/g3"), ("环境 2", "results/w2")):
    trig, rule = load(base); n = rule.shape[1]
    allv = np.concatenate([trig[c].ravel() for c in COND])
    mins = {(c, i, r): trig[c][rule[:, i] == r, i].min() for c in COND for i in range(n) for r in set(rule[:, i])}
    rules_of = {i: set(rule[:, i]) for i in range(n)}
    variants = {
        "common×1.5": lambda c, i, r: 1.5 * min(mins[(x, i, r)] for x in COND),
        "common×2（原登记）": lambda c, i, r: 2 * min(mins[(x, i, r)] for x in COND),
        "common×3": lambda c, i, r: 3 * min(mins[(x, i, r)] for x in COND),
        "own×2": lambda c, i, r: 2 * mins[(c, i, r)],
        "ref×2（不含被检验条件）": lambda c, i, r: 2 * min(mins[(x, i, r)] for x in ("T_online", "T_periodic")),
        "abs 10% 分位": (lambda q: (lambda c, i, r: q))(np.quantile(allv, 0.10)),
        "abs 25% 分位": (lambda q: (lambda c, i, r: q))(np.quantile(allv, 0.25)),
    }
    L += [f"## {env}（{n} 个种子）", "", "| 口径 | 学新规则：对在线回放 | 对定期重训 | 恢复旧规则：对在线回放 | 对定期重训 | CCS 新 / 旧（tick） |", "|---|---|---|---|---|---|"]
    for vname, f in variants.items():
        R = first_reach(trig, rule, f); cells = []
        for kind in ("new", "old"):
            for b in ("T_online", "T_periodic"):
                d = R["CCS"][kind] - R[b][kind]; rel = d.mean() / R[b][kind].mean(); se = d.std(ddof=1) / np.sqrt(n)
                cells.append(f"{rel:+.0%}（{'✓' if rel <= -0.2 and -d.mean() > 2 * se else '✗'}）")
        L.append(f"| {vname} | " + " | ".join(cells) + f" | {R['CCS']['new'].mean():.1f} / {R['CCS']['old'].mean():.1f} |")
    L.append("")
open("results/threshold_sensitivity.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
