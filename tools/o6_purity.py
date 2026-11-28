"""O6a 事后描述（不进判定）：观点标签与真实规则的对应程度。只用已存的日志（每 5 tick 记一次 cur 与 rule）。
  .venv/Scripts/python.exe tools/o6_purity.py
指标（每个种子算，再取均值）：
  - 纯度：每个观点取它最常对应的规则，被这样"猜对"的时刻比例（观点越多越容易高，只作参考）
  - 规则覆盖：每条规则取它最常用的观点，被这样"猜对"的时刻比例（一条规则被拆成很多观点时会低）
  - NMI：观点与规则的归一化互信息（0 = 无关，1 = 一一对应）
  - 每条规则平均用到几个观点（占该规则时刻 ≥ 5% 才算）
  - 回到旧规则时，第一个采用的观点是不是该规则上一次段末用的观点
第 0 段（出生）不算。
"""
import glob
import json
from collections import Counter, defaultdict

import numpy as np


def nmi(a, b):
    a, b = np.asarray(a), np.asarray(b); n = len(a)
    pa, pb = Counter(a), Counter(b); pab = Counter(zip(a, b))
    I = sum(c / n * np.log(c * n / (pa[x] * pb[y])) for (x, y), c in pab.items())
    H = lambda p: -sum(c / n * np.log(c / n) for c in p.values())
    return 2 * I / (H(pa) + H(pb)) if H(pa) + H(pb) > 0 else 0.0


for cond in ("O6_nv", "O6_rand"):
    rows = []
    for f in sorted(glob.glob(f"results/o6/{cond}_s*.json")):
        d = json.load(open(f, encoding="utf-8"))
        E = d["config"]["E"]; t = np.array(d["ticks"]); r = np.array(d["rule"]); c = np.array(d["cur"])
        ep = (t - 1) // E
        m = ep >= 1
        r, c, ep = r[m], c[m], ep[m]
        pur = sum(Counter(r[c == j]).most_common(1)[0][1] for j in set(c)) / len(c)
        cov = sum(Counter(c[r == k]).most_common(1)[0][1] for k in set(r)) / len(r)
        nper = np.mean([sum(v / (r == k).sum() >= 0.05 for v in Counter(c[r == k]).values()) for k in set(r)])
        # 回到旧规则：该段第一个时刻（段开始后 5 tick）之后第一次换观点前后
        last_end = {}; hit = []; seg_kind = []
        for e in sorted(set(ep)):
            k = r[ep == e][0]; ce = c[ep == e]
            if k in last_end:
                changed = ce[ce != ce[0]]
                first_new = changed[0] if len(changed) else ce[0]
                hit.append(first_new == last_end[k] or ce[-1] == last_end[k])
            last_end[k] = ce[-1]
        rows.append((pur, cov, nmi(r, c), nper, np.mean(hit) if hit else np.nan, len(set(c))))
    R = np.array(rows)
    print(f"{cond}（{len(R)} 种子）：纯度 {R[:,0].mean():.2f}，规则覆盖 {R[:,1].mean():.2f}，NMI {R[:,2].mean():.2f}"
          f"（种子间 {R[:,2].min():.2f}–{R[:,2].max():.2f}），每条规则用到 {R[:,3].mean():.1f} 个观点，"
          f"回到旧规则时用上上次那个观点 {np.nanmean(R[:,4]):.0%}，用过的观点 {R[:,5].mean():.1f} 个")
