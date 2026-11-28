"""L1 判定（预注册 §2.16 L1，开跑前写定的规则）。"""
import glob
import json

import numpy as np

R = {}
for f in glob.glob("results/life1/*.json"):
    r = json.load(open(f))
    R[(r["cond"], r["seed"])] = r
seeds = sorted({s for _, s in R})
C = ("L_stream", "L_replay")
P = 150


def at(r, tick, key):
    return next(x[key] for x in r["curve"] if x["tick"] == tick)


def paired(a, b):
    d = np.array(a) - np.array(b)
    return d.mean() / np.mean(b), d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def adapt_ticks(r, change):
    a_trig, a_oth = at(r, 149, "trig_cur"), at(r, 149, "other_cur")
    for x in r["curve"]:
        if change <= x["tick"] < change + 150 and x["trig_cur"] <= 1.5 * a_trig and x["other_cur"] <= 1.5 * a_oth:
            return x["tick"] - change + 1
    return 150


def alarms_action(r):
    inc = r["incoming"]
    out = []
    for t in range(len(inc)):
        a_t, e_t = np.array(inc[t]["a"]), np.array(inc[t]["e"])
        hit = False
        for act in np.unique(a_t):
            H = [e for u in range(max(0, t - 40), t) for aa, e in zip(inc[u]["a"], inc[u]["e"]) if aa == act]
            if len(H) >= 5:
                mu, sd = np.mean(H), np.std(H)
                if sd > 0 and (e_t[a_t == act].mean() - mu) / sd > 4:
                    hit = True
                    break
        out.append(hit)
    return np.array(out)


def alarms_batch(r):
    s = np.array(r["surprise"])
    out = np.zeros(len(s), bool)
    for t in range(20, len(s)):
        h = s[t - 20:t]
        out[t] = h.std() > 0 and (s[t] - h.mean()) / h.std() > 3
    return out


L = ["# L1 汇总（%d 个 run，种子 %s）\n" % (len(R), seeds)]
L.append("## L1a 记得住（gen，越低越好）\n\n| tick | L_stream | L_replay | replay vs stream |\n|---|---|---|---|")
ok_a = True
for t in (149, 299, 449):
    v = {c: [at(R[(c, s)], t, "gen") for s in seeds] for c in C}
    rel, m, se = paired(v["L_replay"], v["L_stream"])
    fav = rel <= -0.05 and abs(m) > 2 * se
    if t in (299, 449):
        ok_a &= fav
    L.append(f"| {t} | {np.mean(v['L_stream']):.3f} | {np.mean(v['L_replay']):.3f} | {rel:+.1%}{' ✓' if fav else ''} |")
L.append(f"\n判定：{'支持' if ok_a else '未支持'}（tick 299 与 449 两点都有利）\n")

L.append("## L1b 察觉变化（按动作检测器：z > 4，前 40 tick）\n")
for c in C:
    det, fa = [], []
    for s in seeds:
        al = alarms_action(R[(c, s)])
        d1, d2 = al[P:P + 10].any(), al[2 * P:2 * P + 10].any()
        det.append(bool(d1 and d2))
        mask = np.ones(len(al), bool); mask[:30] = False; mask[P:P + 10] = False; mask[2 * P:2 * P + 10] = False
        fa.append(al[mask].mean())
    sup = sum(det) >= 6 and np.mean(fa) < 0.05
    L.append(f"- {c}: 两次都在 10 tick 内报警的种子 {sum(det)}/8；误报率 {np.mean(fa):.1%}（各种子 {np.round(fa, 3).tolist()}）→ **{'支持' if sup else '未支持'}**")
    first = []
    for s in seeds:
        al = alarms_action(R[(c, s)])
        first.append((int(al[P:P + 10].any()), int(al[2 * P:2 * P + 10].any())))
    L.append(f"  - 各种子（第一次, 第二次）是否检测到：{first}")
for c in C:
    det = []
    fa = []
    for s in seeds:
        al = alarms_batch(R[(c, s)])
        det.append((int(al[P:P + 10].any()), int(al[2 * P:2 * P + 10].any())))
        mask = np.ones(len(al), bool); mask[:30] = False; mask[P:P + 10] = False; mask[2 * P:2 * P + 10] = False
        fa.append(al[mask].mean())
    L.append(f"- 批级检测器（描述）{c}：检测 {det}；误报率 {np.mean(fa):.1%}")

L.append("\n## L1c 适应与旧记忆的冲突（恢复所需 tick，未恢复记 150；描述）\n\n| 改变 | L_stream | L_replay |\n|---|---|---|")
for ch in (150, 300):
    v = {c: [adapt_ticks(R[(c, s)], ch) for s in seeds] for c in C}
    L.append(f"| tick {ch} | {np.mean(v['L_stream']):.1f} {v['L_stream']} | {np.mean(v['L_replay']):.1f} {v['L_replay']} |")
L.append("\n各阶段末 trig_cur / other_cur（均值）：")
for c in C:
    L.append(f"- {c}: " + "; ".join(f"t{t} {np.mean([at(R[(c, s)], t, 'trig_cur') for s in seeds]):.3f}/{np.mean([at(R[(c, s)], t, 'other_cur') for s in seeds]):.3f}" for t in (149, 299, 449)))

L.append("\n## L1d 旧本领回来得更快（TA_A 到达 ≤ 1.5 × 阶段 A 最低值所需 tick）\n")
for c in C:
    rows, nsav = [], 0
    for s in seeds:
        cur = R[(c, s)]["curve"]
        A_ = [x for x in cur if x["tick"] < P]
        thr = 1.5 * min(x["TA_A"] for x in A_)
        tA = next((x["tick"] + 1 for x in A_ if x["TA_A"] <= thr), 150)
        tC = next((x["tick"] - 2 * P + 1 for x in cur if x["tick"] >= 2 * P and x["TA_A"] <= thr), 150)
        rows.append((tA, tC))
        nsav += tC <= 0.5 * tA
    L.append(f"- {c}: (阶段 A 学会, 阶段 C 恢复) = {rows}；恢复 ≤ 一半的种子 {nsav}/8 → **{'支持' if nsav >= 6 else '未支持'}**")

L.append("\n## L1e 自我估计（预测方差 vs 实际误差的 Spearman）\n")
for c in C:
    med = {ph: [] for ph in "ABC"}
    drop = []
    for s in seeds:
        cal = R[(c, s)]["calib"]
        for ph, lo, hi in (("A", 1, P), ("B", P, 2 * P), ("C", 2 * P, 3 * P)):
            med[ph].append(np.median([x["rho"] for x in cal if lo <= x["tick"] < hi]))
        pre = np.median([x["rho"] for x in cal if P - 20 <= x["tick"] < P])
        post = np.median([x["rho"] for x in cal if P <= x["tick"] < P + 10])
        drop.append(post - pre)
    m = {ph: np.mean(v) for ph, v in med.items()}
    sup = all(v >= 0.3 for v in m.values())
    L.append(f"- {c}: 阶段 A {m['A']:.2f} / B {m['B']:.2f} / C {m['C']:.2f} → **{'支持' if sup else '未支持'}**；第一次改规则后 10 tick 相关变化 {np.mean(drop):+.2f}")
open("results/life1_summary.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
