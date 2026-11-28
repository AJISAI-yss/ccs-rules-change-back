"""O4a 确认的补充描述（不进判定）：规则 AUC 的配对 2·SE、一般本领随一生的变化。python tools/o4_describe.py"""
import json, os, sys
import numpy as np
sys.argv = ["x", "confirm", "o4"]
sys.path.insert(0, ".")
import summarize_o4 as S
conds = ["CCS", "C_sleep"]
seeds, per = S.measures(S.confirm_groups("C_sleep"), conds)
b, c = per["CCS"], per["C_sleep"]; n = len(seeds)
for k in ("auc_new", "auc_old", "t_new", "t_old", "gen"):
    d = c[k] - b[k]
    print(f"{k}: CCS {b[k].mean():.4f} C_sleep {c[k].mean():.4f} rel {d.mean() / b[k].mean():+.1%} 2SE/base {2 * d.std(ddof=1) / np.sqrt(n) / b[k].mean():.1%} better seeds {(d < 0).sum()}/{n}")
print("一般本领随一生（各 tick 段平均，16 种子）：")
for lo, hi in [(0, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 2500), (2500, 3000)]:
    row = []
    for cond in conds:
        vals = []
        for grp in S.confirm_groups("C_sleep"):
            sd, m = S.load(grp[cond], cond)
            ts = [t for t in range(25, S.TOTAL + 1, 25) if lo < t <= hi]
            vals += list(np.mean([m[t]["gen"] for t in ts], axis=0))
        row.append(np.mean(vals))
    print(f"  tick {lo}-{hi}: CCS {row[0]:.4f} C_sleep {row[1]:.4f} ({(row[1] - row[0]) / row[0]:+.1%})")
