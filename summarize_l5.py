"""L5 判定（预注册 §2.16 L5，开跑前写定）。"""
import glob
import json

import numpy as np

R = {}
for f in glob.glob("results/life5/*.json"):
    r = json.load(open(f)); R[(r["cond"], r["seed"])] = r
S = list(range(8))


def at(r, t, k):
    return next(x[k] for x in r["curve"] if x["tick"] == t)


def adapt(r, ch):
    a1, a2 = at(r, 149, "trig_cur"), at(r, 149, "other_cur")
    for x in r["curve"]:
        if ch <= x["tick"] < ch + 150 and x["trig_cur"] <= 1.5 * a1 and x["other_cur"] <= 1.5 * a2:
            return x["tick"] - ch + 1
    return 150


L = ["# L5 汇总：按意外分配学习算力\n", "## L5a 规则改变后恢复所需 tick（未恢复记 150）\n",
     "| 改变 | L5_fixed | L5_adapt | 相对 | 2·SE | 满足 |", "|---|---|---|---|---|---|"]
ok = {}
for ch in (150, 300):
    f = np.array([adapt(R[("L5_fixed", s)], ch) for s in S]); a = np.array([adapt(R[("L5_adapt", s)], ch) for s in S])
    d = a - f; rel = d.mean() / f.mean(); se = d.std(ddof=1) / np.sqrt(len(S))
    ok[ch] = rel <= -0.10 and abs(d.mean()) > 2 * se
    L.append(f"| tick {ch} | {f.mean():.1f} | {a.mean():.1f} | {rel:+.1%} | {2 * se:.1f} | {ok[ch]} |")
    L.append(f"| 各种子 | {f.tolist()} | {a.tolist()} | | | |")
v = "支持" if ok[150] and ok[300] else ("部分支持" if ok[150] else "未支持")
L.append(f"\n**L5a：{v}**")

L.append("\n## L5b 平稳期不变差（配对均值，L5_adapt vs L5_fixed，不差超过 5%）\n")
L.append("| tick | gen 相对 | trig_cur 相对 |")
L.append("|---|---|---|")
b_ok = True
for t in (149, 299, 449):
    row = []
    for k in ("gen", "trig_cur"):
        f = np.mean([at(R[("L5_fixed", s)], t, k) for s in S]); a = np.mean([at(R[("L5_adapt", s)], t, k) for s in S])
        rel = (a - f) / f; b_ok &= rel <= 0.05; row.append(f"{rel:+.1%}")
    L.append(f"| {t} | {row[0]} | {row[1]} |")
L.append(f"\n**L5b：{'支持' if b_ok else '未支持'}**")

L.append("\n## L5c 算力\n")
tf = [R[("L5_fixed", s)]["total_steps"] for s in S]; ta = [R[("L5_adapt", s)]["total_steps"] for s in S]
L.append(f"总步数 L5_fixed {np.mean(tf):.0f}，L5_adapt {np.mean(ta):.0f}（{np.mean(ta) / np.mean(tf):.0%}），各种子 ≤ 固定：{all(a <= f for a, f in zip(ta, tf))}")
L.append(f"\n**L5c：{'成立' if all(a <= f for a, f in zip(ta, tf)) else '不成立'}**")

L.append("\n## 描述：报警时刻\n")
L.append("| 种子 | 报警 tick | 平稳期误报（不在改规则后 30 tick 内） | 改规则后 30 tick 内响了吗（150 / 300） |")
L.append("|---|---|---|---|")
fa_tot, hit150, hit300 = 0, 0, 0
for s in S:
    al = R[("L5_adapt", s)]["alarms"]
    fa = [x for x in al if not (150 <= x < 180 or 300 <= x < 330)]
    h1, h2 = any(150 <= x < 180 for x in al), any(300 <= x < 330 for x in al)
    fa_tot += len(fa); hit150 += h1; hit300 += h2
    L.append(f"| {s} | {al} | {len(fa)} | {h1} / {h2} |")
L.append(f"\n合计：平稳期误报 {fa_tot} 次（8 个种子）；改规则后 30 tick 内报警 {hit150}/8（tick 150）、{hit300}/8（tick 300，改回原规则）")
open("results/life5_summary.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
