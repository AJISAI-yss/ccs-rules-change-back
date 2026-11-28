"""论文 §7.6：接受检验的 2×2 表、放行率、精确率 / 召回率、期望收益的定义，以及 κ 的 bootstrap 区间（只读已有结果）。
python tools/gate_tables.py → results/gate_tables.md
"""
import glob
import json
import os
import sys
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import o1b_gate as B

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = ["# 接受检验的 2×2 表（论文 §7.6）", ""]

# ---------- 测量一（原检验，单遍 150 tick 真相） ----------
P = [p for f in sorted(glob.glob(os.path.join(ROOT, "results", "o1a", "snap_t*.json"))) for p in json.load(open(f))["pairs"]]
D = len(P[0]["probe"])
td = np.array([(p["truth_cand"] - p["truth_inc"]) / p["truth_inc"] for p in P])
dec = np.array([[p["probe"][d]["passed"] for p in P] for d in range(D)])          # (组, 对)


def kappa(a, b):
    po = np.mean(a == b); pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def mean_kappa(ix):
    return np.nanmean([kappa(dec[i][ix], dec[j][ix]) for i, j in combinations(range(D), 2)])


k0 = mean_kappa(np.arange(len(P)))
rng = np.random.default_rng(0)
kb = [mean_kappa(rng.integers(0, len(P), len(P))) for _ in range(4000)]
klo, khi = np.nanpercentile(kb, [2.5, 97.5])
g = dec[0]
L += [f"## 测量一：原检验（{len(P)} 对 = 4 个个体 × 5 个时刻 × 3 个候选；真相为单遍 150 tick）", "",
      f"- 放行率（{D} 组平均）：{dec.mean():.3f}；第 1 组（即原检验）放行 {g.sum()} 次",
      f"- 信度：{D} 组两两的 Cohen κ 平均 {k0:.3f}（按对重抽 4,000 次 bootstrap 95% 区间 {klo:.3f} – {khi:.3f}）", "",
      "| 第 1 组 | 真的更好（真分数差 < 0） | 真的好 ≥ 5% | 不更好 |", "|---|---|---|---|",
      f"| 放行 | {(g & (td < 0)).sum()} | {(g & (td <= -0.05)).sum()} | {(g & (td >= 0)).sum()} |",
      f"| 拒绝 | {(~g & (td < 0)).sum()} | {(~g & (td <= -0.05)).sum()} | {(~g & (td >= 0)).sum()} |", ""]

# ---------- 测量二：确认集，真相为 3 遍平均 ----------
P2 = B.load(os.path.join(ROOT, "results", "o1b"), B.CONF_TICKS); td2 = B.tdiff(P2); n = len(P2)
L += [f"## 测量二：确认集（{n} 对 = 4 个个体 × 5 个没用过的时刻 × 3 个候选；真相为 3 遍 150 tick 的平均）", "",
      "每种检验有若干组互相独立的探针世界（原检验 4 组、新检验 2 组）；下表是各组的平均。",
      "\"每次决定的期望真收益\" = 全部 60 次决定上（放行时取候选的真收益、拒绝时取 0）的平均，即放行率 × 放行者的平均真收益。", "",
      "| 检验 | 放行 / 60 | 放行且真的更好 | 放行但不更好 | 拒绝但真的更好 | 拒绝且不更好 | 精确率 | 召回率 | 每次决定的期望真收益 | 效度（Spearman） |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for name, design, rule in (("原检验（新规则 2 世界 × 20 tick + 原接受规则）", "D0", "orig"), ("新检验（当前规则 8 世界 × 5 tick + 2·SE 规则）", "D_cur", "se2")):
    nd = B.n_draws(design)
    dd = np.array([B.decisions(P2, design, d, rule) for d in range(nd)])
    good = td2 < 0
    tp = np.mean([(x & good).sum() for x in dd]); fp = np.mean([(x & ~good).sum() for x in dd])
    fn = np.mean([(~x & good).sum() for x in dd]); tn = np.mean([(~x & ~good).sum() for x in dd])
    prec = tp / (tp + fp) if tp + fp else np.nan; rec = tp / (tp + fn)
    gain = np.mean([(x * -td2).mean() for x in dd])
    L.append(f"| {name} | {dd.sum(1).mean():.1f} | {tp:.1f} | {fp:.1f} | {fn:.1f} | {tn:.1f} | {prec:.0%} | {rec:.0%} | {gain:+.2%} | {B.validity(P2, design, td2):.3f} |")
L += ["", f"确认集上真的更好的候选共 {int((td2 < 0).sum())} 个（共 {n} 个）。", "",
      "说明：论文中原检验的两个效度数字来自不同数据——0.20 是测量一（单遍真相，4 组平均），0.11 是测量二确认集（3 遍平均真相）；"
      "实际运行中的接受率（第一版 12/114、第二版 9/76）来自不同的个体与时刻（在迭代中的个体、每 150 tick 的边界），与测量一在不迭代个体存档上的约 5% 不是同一批决定。"]
open(os.path.join(ROOT, "results", "gate_tables.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
