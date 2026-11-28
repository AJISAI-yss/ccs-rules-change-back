"""汇总换标签测试（tools/o6_swap.py 的事先写定量 a/b/c）。事后描述，不进判定。
  .venv/Scripts/python.exe tools/o6_swap_sum.py [目录，默认 results/o6_swap]
段的种类：第 0 段不算；某规则第一次出现 = 新规则；再出现 = 旧规则；规则 6 = 留出类型。
"""
import glob
import json
import sys

import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "results/o6_swap"
E = 150
for cond in ("O6_nv", "O6_rand"):
    fs = sorted(glob.glob(f"{D}/{cond}_s*.json"))
    if not fs:
        continue
    A = {"old": [], "new": [], "held": []}; B = {"old": [], "new": [], "held": []}; Z = {"old": [], "new": [], "held": []}
    sharp, dup, diffs, spec = [], [], [], []
    for f in fs:
        d = json.load(open(f, encoding="utf-8")); diffs.append(d["max_abs_diff_vs_o6"])
        seen = set(); kind = {}
        for ep in range(21):
            k = d["mat"][ep]["rule"]
            kind[ep] = None if ep == 0 else ("held" if k == 6 else ("old" if k in seen else "new"))
            seen.add(k)
        per = {"old": [], "new": [], "held": []}
        for s in d["swap"]:
            ep = (s["tick"] - 1) // E; kd = kind[ep]
            if kd is None or s["n_ctx"] < 2:
                continue
            e = np.array(s["e"]); c = s["cur"]; others = np.delete(e, c)
            per[kd].append((np.median(others) / e[c], s["e_zero"] / e[c], e[c] - e.min(), e[c]))
        for kd in per:
            if per[kd]:
                p = np.array(per[kd])
                A[kd].append(np.median(p[:, 0])); Z[kd].append(np.median(p[:, 1])); B[kd].append(p[:, 2].mean() / p[:, 3].mean())
        m = np.array(d["mat"][-1]["e"])                     # 一生末的观点 × 规则矩阵（7 条规则）
        best = m.argmin(1)
        sharp.append(np.median([np.median(np.delete(m[j], best[j])) / m[j, best[j]] for j in range(len(m))]))
        dup.append(np.mean([np.sum(best == k) for k in set(best)]))
        spec.append(len(set(best)))
    print(f"\n## {cond}（{len(fs)} 种子；与 O6 原运行 trig 最大差 {max(diffs):.2g}）")
    for kd, nm in (("old", "回到旧规则"), ("new", "新规则"), ("held", "留出类型")):
        if A[kd]:
            print(f"- {nm}：其他观点 ÷ 当前观点（中位）{np.mean(A[kd]):.2f}；没有观点 ÷ 当前观点 {np.mean(Z[kd]):.2f}；"
                  f"认错的代价（当前 − 库里最好，占当前误差）{np.mean(B[kd]):.0%}")
    print(f"- 一生末：每个观点在别的规则上的误差 ÷ 在最擅长规则上的误差（尖锐度，中位）{np.mean(sharp):.2f}；"
          f"擅长同一条规则的观点平均 {np.mean(dup):.1f} 个；观点覆盖了 {np.mean(spec):.1f} / 7 条规则")
