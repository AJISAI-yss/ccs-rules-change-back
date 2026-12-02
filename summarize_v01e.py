"""V01e 判定（预注册 §2.17e，开跑前写定）。读 results/v01d/g*（迭代版、不迭代版）与 results/v01e/g*（sched、none）。
指标同 V01d：后半生（tick 1501–3000）当前规则机关误差 trig_cur 与一般本领 gen 的均值；每组第 2k 个 / 第 2k+1 个是第 k 个种子的一对。
  python summarize_v01e.py      V01D_DIR、V01E_DIR 可改
"""
import glob
import json
import os
import sys

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
D1, D2 = os.environ.get("V01D_DIR", "results/v01d"), os.environ.get("V01E_DIR", "results/v01e")
TOTAL = 3000


def load(root):
    out = {}
    for p in sorted(glob.glob(os.path.join(root, "g*", "events.jsonl"))):
        ev = [json.loads(l) for l in open(p, encoding="utf-8")]
        head = next(e for e in ev if e["kind"] == "birth")
        met = {}
        for e in ev:
            if e["kind"] == "metric":
                met[(e["tick"], e["who"])] = e
        assert max(t for t, _ in met) == TOTAL, f"{p} 还没跑完"
        ticks = sorted({t for t, _ in met})
        seeds = head["seeds"]
        for k in range(len(seeds) // 2):
            a, b = 2 * k, 2 * k + 1
            ser = lambda w, key: np.array([met[(t, w)][key] for t in ticks if t >= 1501])
            out[seeds[a]] = dict(tr_a=ser(a, "trig_cur").mean(), tr_b=ser(b, "trig_cur").mean(), ge_a=ser(a, "gen").mean(), ge_b=ser(b, "gen").mean(),
                                 raw_b=[met[(t, b)]["trig_cur"] for t in ticks])
    return out


d, e = load(D1), load(D2)
seeds = sorted(d)
assert sorted(e) == seeds, "种子不一致"
n = len(seeds)
it = np.array([d[s]["tr_a"] for s in seeds]); no = np.array([d[s]["tr_b"] for s in seeds])
sc = np.array([e[s]["tr_a"] for s in seeds]); no2 = np.array([e[s]["tr_b"] for s in seeds])
g_it = np.array([d[s]["ge_a"] for s in seeds]); g_no = np.array([d[s]["ge_b"] for s in seeds]); g_sc = np.array([e[s]["ge_a"] for s in seeds])
same = sum(d[s]["raw_b"] == e[s]["raw_b"] for s in seeds)
diff = sc - it; se = diff.std(ddof=1) / np.sqrt(n); rel = -diff.mean() / sc.mean()
c1 = rel <= -0.02 and diff.mean() > 2 * se
R = (no.mean() - sc.mean()) / (no.mean() - it.mean())
L = [f"# V01e：固定退火日程对照（{n} 个种子 {seeds[0]}–{seeds[-1]}，G15 CPU）\n",
     "后半生（tick 1501–3000）当前规则机关误差（越低越好）\n",
     "| 条件 | 机关误差 | 对不迭代 | 一般本领 |", "|---|---|---|---|",
     f"| 不迭代（V01d） | {no.mean():.4f} | — | {g_no.mean():.4f} |",
     f"| 迭代（V01d） | {it.mean():.4f} | {it.mean() / no.mean() - 1:+.1%} | {g_it.mean():.4f} |",
     f"| 固定日程 sched（V01e） | {sc.mean():.4f} | {sc.mean() / no.mean() - 1:+.1%} | {g_sc.mean():.4f} |",
     f"\n**E-①：** 迭代版对 sched {rel:+.1%}（配对差 {diff.mean():+.4f}，2·SE {2 * se:.4f}，迭代更好的种子 {int((diff > 0).sum())}/{n}）→ "
     f"**{'满足：自我迭代的收益超出平均退火日程' if c1 else '不满足：V01d 的收益与固定退火日程无法区分'}**",
     f"\n- 复现比例 R = (不迭代 − sched) / (不迭代 − 迭代) = {R:.2f}",
     f"- sched 对不迭代：机关误差 {sc.mean() / no.mean() - 1:+.1%}（{int((sc < no).sum())}/{n} 种子更好），一般本领 {g_sc.mean() / g_no.mean() - 1:+.1%}",
     f"- 本次 none 与 V01d 不迭代个体逐位一致的种子：{same}/{n}（本次 none 的机关误差均值 {no2.mean():.4f}）",
     "\n各种子（不迭代 / 迭代 / sched）：" + "；".join(f"{s}: {d[s]['tr_b']:.4f} / {d[s]['tr_a']:.4f} / {e[s]['tr_a']:.4f}" for s in seeds)]
open("results/v01e_summary.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
