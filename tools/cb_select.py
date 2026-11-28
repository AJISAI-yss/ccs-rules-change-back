"""CB 开发阶段的选法（预注册 §2.18d 定稿，开跑前写定）：四个 CLS-ER 网格点在种子 500–503（环境 1）各活一生；
新规则 AUC、旧规则 AUC、后半生一般本领三项各排名，名次和最小者当选；并列取一般本领更好的。结果写入 results/cb_dev/pick.txt。
AUC = 第 1 段起每段当前规则误差的平均（同 G3）；某规则第一次出现的段 = 新规则，再出现 = 旧规则。
  .venv/Scripts/python.exe tools/cb_select.py
"""
import json
import os

import numpy as np

D, E = "results/cb_dev", 150
GRID = ["CLS_ER_a", "CLS_ER_b", "CLS_ER_c", "CLS_ER_d"]
res = {}
for c in GRID:
    ev = [json.loads(l) for l in open(f"{D}/{c}/events.jsonl", encoding="utf-8") if '"metric"' in l]
    n = len(ev[0]["trig"])
    new, old, gen = [], [], []
    for i in range(n):
        seg = {}
        for e in ev:
            seg.setdefault((e["tick"] - 1) // E, (e["rule"][i], []))[1].append(e["trig"][i])
        seen, a_new, a_old = set(), [], []
        for k in sorted(seg):
            r, v = seg[k]
            if k >= 1:
                (a_old if r in seen else a_new).append(np.mean(v))
            seen.add(r)
        new.append(np.mean(a_new)); old.append(np.mean(a_old))
        gen.append(np.mean([e["gen"][i] for e in ev if "gen" in e and 1500 < e["tick"] <= 3000]))
    res[c] = (np.mean(new), np.mean(old), np.mean(gen))
rank = {c: 0 for c in GRID}
for j in range(3):
    for r, c in enumerate(sorted(GRID, key=lambda c: res[c][j])):
        rank[c] += r + 1
pick = min(GRID, key=lambda c: (rank[c], res[c][2]))
for c in GRID:
    print(f"{c}: 新规则 AUC {res[c][0]:.4f}  旧规则 AUC {res[c][1]:.4f}  一般本领 {res[c][2]:.4f}  名次和 {rank[c]}" + ("  ← 当选" if c == pick else ""))
open(f"{D}/pick.txt", "w", encoding="utf-8").write(pick)
