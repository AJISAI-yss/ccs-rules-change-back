"""L2 判定（预注册 §2.16 L2，开跑前写定的规则）。"""
import glob
import json
import os

import numpy as np

D = "results/life2"
R = {}
for f in glob.glob(f"{D}/*.json"):
    r = json.load(open(f))
    R[(r["cond"], r["seed"])] = r
seeds = sorted({s for _, s in R})
C = ("L2_R", "L2_HD", "L2_DEUP")


def at(r, tick, key):
    return next(x[key] for x in r["curve"] if x["tick"] == tick)


def paired(a, b):
    d = np.array(a) - np.array(b)
    rel = d.mean() / np.mean(b)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return rel, d.mean(), se


def favorable(a, b, thr=0.05):           # a 更低为好
    rel, m, se = paired(a, b)
    return rel <= -thr and abs(m) > 2 * se, rel, se


def adapt_ticks(r, change):
    a_trig, a_oth = at(r, 149, "trig_cur"), at(r, 149, "other_cur")
    for x in r["curve"]:
        if change <= x["tick"] < change + 150 and x["trig_cur"] <= 1.5 * a_trig and x["other_cur"] <= 1.5 * a_oth:
            return x["tick"] - change + 1
    return 150


out = [f"# L2 汇总（{len(R)} 个 run，种子 {seeds}）\n"]
out.append("## L2a 找机关（TA_A 误差，阶段 A）\n\n| 时刻 | R | HD | DEUP | HD vs R | DEUP vs R |\n|---|---|---|---|---|---|")
verd = {}
for s_ in ("L2_HD", "L2_DEUP"):
    verd[s_] = True
rows = []
for t in (49, 149):
    v = {c: [at(R[(c, s)], t, "TA_A") for s in seeds] for c in C}
    cells = []
    for s_ in ("L2_HD", "L2_DEUP"):
        ok, rel, se = favorable(v[s_], v["L2_R"])
        verd[s_] &= ok
        cells.append(f"{rel:+.1%}{' ✓' if ok else ''}")
    out.append(f"| {t} | {np.mean(v['L2_R']):.3f} | {np.mean(v['L2_HD']):.3f} | {np.mean(v['L2_DEUP']):.3f} | {cells[0]} | {cells[1]} |")
out.append(f"\n判定：HD {'支持' if verd['L2_HD'] else '未支持'}；DEUP {'支持' if verd['L2_DEUP'] else '未支持'}\n")

out.append("## L2b 噪声动作比例（按分数选出的动作，tick 30–449；随机 ≈ 0.24）\n")
for c in ("L2_HD", "L2_DEUP"):
    per = [np.mean([a["noisy"] for a in R[(c, s)]["acts"][30:] if a["noisy"] is not None]) for s in seeds]
    out.append(f"- {c}: {np.mean(per):.3f}（各种子 {np.round(per, 2).tolist()}）")
deup_noisy = np.mean([np.mean([a["noisy"] for a in R[("L2_DEUP", s)]["acts"][30:] if a["noisy"] is not None]) for s in seeds])
out.append(f"\n判定：DEUP {'支持' if deup_noisy <= 0.30 else '未支持'}（≤ 0.30）\n")

out.append("## L2c 规则改变后恢复所需 tick（未恢复记 150）\n\n| 改变 | R | HD | DEUP | DEUP vs HD |\n|---|---|---|---|---|")
nsup = 0
for ch in (150, 300):
    v = {c: [adapt_ticks(R[(c, s)], ch) for s in seeds] for c in C}
    ok, rel, se = favorable(v["L2_DEUP"], v["L2_HD"], 0.10)
    nsup += ok
    out.append(f"| tick {ch} | {np.mean(v['L2_R']):.1f} | {np.mean(v['L2_HD']):.1f} | {np.mean(v['L2_DEUP']):.1f} | {rel:+.1%}{' ✓' if ok else ''} |")
    out.append(f"|  各种子 | {v['L2_R']} | {v['L2_HD']} | {v['L2_DEUP']} | |")
out.append(f"\n判定：{'支持' if nsup == 2 else ('部分支持' if nsup == 1 else '未支持')}\n")
out.append("改变后 10 个 tick 内选机关动作（TA+TB）的比例：")
for ch in (150, 300):
    s_ = " / ".join(f"{c} {np.mean([np.mean([R[(c, s)]['acts'][t]['TA'] + R[(c, s)]['acts'][t]['TB'] for t in range(ch, ch + 10)]) for s in seeds]):.3f}" for c in C)
    pre = " / ".join(f"{c} {np.mean([np.mean([R[(c, s)]['acts'][t]['TA'] + R[(c, s)]['acts'][t]['TB'] for t in range(ch - 10, ch)]) for s in seeds]):.3f}" for c in C)
    out.append(f"- tick {ch} 前 10：{pre}；后 10：{s_}")

out.append("\n## L2d 一般动力学（gen，越低越好）\n\n| tick | R | HD | DEUP | HD vs R | DEUP vs R |\n|---|---|---|---|---|---|")
okd = {"L2_HD": True, "L2_DEUP": True}
for t in (149, 299, 449):
    v = {c: [at(R[(c, s)], t, "gen") for s in seeds] for c in C}
    cells = []
    for s_ in ("L2_HD", "L2_DEUP"):
        rel, _, _ = paired(v[s_], v["L2_R"])
        okd[s_] &= rel <= 0.05
        cells.append(f"{rel:+.1%}")
    out.append(f"| {t} | {np.mean(v['L2_R']):.3f} | {np.mean(v['L2_HD']):.3f} | {np.mean(v['L2_DEUP']):.3f} | {cells[0]} | {cells[1]} |")
out.append(f"\n判定：HD {'支持' if okd['L2_HD'] else '未支持'}；DEUP {'支持' if okd['L2_DEUP'] else '未支持'}\n")

out.append("## 描述\n")
cal = [np.median(R[("L2_DEUP", s)]["calib"]) for s in seeds]
out.append(f"- DEUP 误差预测器与实际留出误差的 Spearman（中位数）：{np.mean(cal):.2f}（各种子 {np.round(cal, 2).tolist()}）")
al = np.array([R[("L2_DEUP", s)]["alea"] for s in seeds]).mean(0)
out.append(f"- 探针测得偶然噪声：噪声球动作 {al[25:].mean():.3f}，其他动作 {al[1:25].mean():.4f}")
out.append("- 各阶段末 trig_cur / other_cur（均值）：")
for c in C:
    out.append(f"  - {c}: " + "; ".join(f"t{t} {np.mean([at(R[(c, s)], t, 'trig_cur') for s in seeds]):.3f}/{np.mean([at(R[(c, s)], t, 'other_cur') for s in seeds]):.3f}" for t in (149, 299, 449)))
er = {c: np.array([[x["eff_rank"] for x in R[(c, s)]["curve"]] for s in seeds]).mean(0) for c in C}
ticks = [x["tick"] for x in R[("L2_R", seeds[0])]["curve"]]
out.append("- 世界模型有效秩（归一化，均值）：" + "; ".join(f"{c} t{ticks[0]} {er[c][0]:.3f} → t149 {er[c][ticks.index(149)]:.3f} → t449 {er[c][-1]:.3f}" for c in C))
open("results/life2_summary.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
