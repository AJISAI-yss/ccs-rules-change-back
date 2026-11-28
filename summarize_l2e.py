"""L2e 判定（预注册 §2.16 L2e，开跑前写定）。L2_R / L2_HD / L2_DEUP 沿用 L2 结果。"""
import glob
import json
import os

import numpy as np

R = {}
for f in glob.glob("results/life2/*.json"):
    r = json.load(open(f)); R[(r["cond"], r["seed"])] = r
SEEDS = seeds = list(range(int(os.environ.get("SEEDS", "0-7").split("-")[0]), int(os.environ.get("SEEDS", "0-7").split("-")[1]) + 1))
SUFFIX = os.environ.get("SUFFIX", "")
CONDS_E = os.environ.get("CONDS", "L2_DEUP,L2_DEUP_e30,L2_DEUP_e50").split(",")


def at(r, t, k):
    return next(x[k] for x in r["curve"] if x["tick"] == t)


def adapt(r, ch):
    a1, a2 = at(r, 149, "trig_cur"), at(r, 149, "other_cur")
    for x in r["curve"]:
        if ch <= x["tick"] < ch + 150 and x["trig_cur"] <= 1.5 * a1 and x["other_cur"] <= 1.5 * a2:
            return x["tick"] - ch + 1
    return 150


L = ["# L2e 汇总：DEUP 的随机覆盖比例 ε\n", "| 条件 | gen t149 / t299 / t449（vs R） | 恢复 tick（改变 1 / 改变 2） | vs HD | 噪声动作比例 | ① | ② |", "|---|---|---|---|---|---|---|"]
gR = {t: [at(R[("L2_R", s)], t, "gen") for s in seeds] for t in (149, 299, 449)}
hd = {ch: [adapt(R[("L2_HD", s)], ch) for s in seeds] for ch in (150, 300)}
best = None
for c in CONDS_E:
    rels, ok1 = [], True
    for t in (149, 299, 449):
        v = [at(R[(c, s)], t, "gen") for s in seeds]
        rel = (np.mean(v) - np.mean(gR[t])) / np.mean(gR[t]); rels.append(rel); ok1 &= rel <= 0.05
    ad = {ch: [adapt(R[(c, s)], ch) for s in seeds] for ch in (150, 300)}
    ok2, vs = True, []
    for ch in (150, 300):
        d = np.array(ad[ch]) - np.array(hd[ch]); rel = d.mean() / np.mean(hd[ch]); se = d.std(ddof=1) / np.sqrt(len(SEEDS))
        f = rel <= -0.10 and abs(d.mean()) > 2 * se; ok2 &= f; vs.append(f"{rel:+.0%}{'✓' if f else ''}")
    nz = np.mean([np.mean([a["noisy"] for a in R[(c, s)]["acts"][30:] if a["noisy"] is not None]) for s in seeds])
    L.append(f"| {c} | {' / '.join(f'{x:+.1%}' for x in rels)} | {np.mean(ad[150]):.1f} / {np.mean(ad[300]):.1f} | {' / '.join(vs)} | {nz:.3f} | {'通过' if ok1 else '否'} | {'通过' if ok2 else '否'} |")
    if c != "L2_DEUP" and ok1 and ok2 and best is None:
        best = c
L.append(f"\nHD 恢复 tick：{np.mean(hd[150]):.1f} / {np.mean(hd[300]):.1f}")
L.append(f"\n**判定：** 两项都通过的最小 ε → {best if best else '没有（覆盖问题改用别的机制，与 L3 一起设计）'}")
open(f"results/life2e_summary{SUFFIX}.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
