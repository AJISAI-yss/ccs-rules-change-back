"""v0 判定（预注册 §2.17，开跑前写定）。读 results/v0/*/events.jsonl。"""
import json

import numpy as np

seeds = list(range(6))


def load(c, s):
    return [json.loads(l) for l in open(f"results/v0/{c}_s{s}/events.jsonl", encoding="utf-8")]


E = {(c, s): load(c, s) for c in ("V0_iter", "V0_frozen") for s in seeds}


def metrics(ev):
    return [e for e in ev if e["kind"] == "metric"]


def half2(ev, k):
    return float(np.mean([e[k] for e in metrics(ev) if e["tick"] > 1500]))


L = ["# v0 汇总：永不重启、活着时自我迭代\n"]

# V0a 连续性
L.append("## V0a 连续性（种子 0，tick 1500 计划内中断 → 从存档继续）\n")
for c in ("V0_iter", "V0_frozen"):
    ev = E[(c, 0)]
    ticks = [e["tick"] for e in metrics(ev)]
    gaps_ok = ticks == list(range(25, 3001, 25))
    kinds = [e["kind"] for e in ev if e["kind"] in ("resume", "end")]
    g = np.array([e["gen"] for e in metrics(ev)])
    d = np.abs(np.diff(g))
    i = ticks.index(1525) - 1                                        # 1500 → 1525 这一步
    rk = (d < d[i]).mean()
    L.append(f"- {c}：指标 tick 连续无缺无重 = {gaps_ok}；事件序列 {kinds}；"
             f"跨中断一步的一般本领变化 |Δgen| = {d[i]:.4f}，在全程 119 步变化中的分位 {rk:.0%}（中位数 {np.median(d):.4f}）")

# 配对核对：第一次替换之前，迭代版与不迭代版应完全相同
L.append("\n**配对核对：** 第一次替换之前两条轨迹是否逐位相同：")
for s in seeds:
    fi, ff = E[("V0_iter", s)], E[("V0_frozen", s)]
    p = [e["tick"] for e in fi if e["kind"] == "promote"]
    t1 = p[0] if p else 3001
    mi = [(e["tick"], e["gen"], e["trig_cur"]) for e in metrics(fi) if e["tick"] <= t1]
    mf = [(e["tick"], e["gen"], e["trig_cur"]) for e in metrics(ff) if e["tick"] <= t1]
    L.append(f"  - s{s}：第一次替换 tick {t1 if p else '无'}，此前 {len(mi)} 个指标点相同 = {mi == mf}")

# V0b
L.append("\n## V0b 自我迭代是否有用（后半生 tick 1501–3000，6 个种子配对）\n")
L.append("| 种子 | 机关误差 iter | frozen | 相对 | 一般本领 iter | frozen | 相对 |")
L.append("|---|---|---|---|---|---|---|")
ti, tf, gi, gf = [], [], [], []
for s in seeds:
    a, b = half2(E[("V0_iter", s)], "trig_cur"), half2(E[("V0_frozen", s)], "trig_cur")
    c_, d_ = half2(E[("V0_iter", s)], "gen"), half2(E[("V0_frozen", s)], "gen")
    ti.append(a); tf.append(b); gi.append(c_); gf.append(d_)
    L.append(f"| {s} | {a:.4f} | {b:.4f} | {(a - b) / b:+.1%} | {c_:.4f} | {d_:.4f} | {(c_ - d_) / d_:+.1%} |")
ti, tf, gi, gf = map(np.array, (ti, tf, gi, gf))
d = ti - tf; rel = d.mean() / tf.mean(); se = d.std(ddof=1) / np.sqrt(6)
dg = gi - gf; relg = dg.mean() / gf.mean(); seg = dg.std(ddof=1) / np.sqrt(6)
ok_t = rel <= -0.05 and abs(d.mean()) > 2 * se
ok_g = relg <= 0.05
L.append(f"\n机关误差：均值差 {d.mean():+.4f}（相对 {rel:+.1%}），SE {se:.4f}，|差| > 2·SE = {abs(d.mean()) > 2 * se}")
L.append(f"一般本领：均值差 {dg.mean():+.4f}（相对 {relg:+.1%}），SE {seg:.4f}")
L.append(f"\n**V0b 判定：** {'支持' if ok_t and ok_g else '不支持'}（机关误差 ≥5% 且 >2SE：{ok_t}；一般本领不差超过 5%：{ok_g}）")

# V0c
L.append("\n## V0c 关口与回滚\n")
L.append("| 种子 | 提案 | 通过 | 替换 | 保留 | 回滚 | 保留时观察期一般本领 after/base 最大值 | 最终可调项 |")
L.append("|---|---|---|---|---|---|---|---|")
tot = dict(prop=0, pas=0, prom=0, kept=0, rb=0)
viol = 0
keys_prop, keys_prom = {}, {}
for s in seeds:
    ev = E[("V0_iter", s)]
    pr = [e for e in ev if e["kind"] == "proposal"]
    pm = [e for e in ev if e["kind"] == "promote"]
    kp = [e for e in ev if e["kind"] == "kept"]
    rb = [e for e in ev if e["kind"] == "rollback"]
    for e in pr:
        keys_prop[e["key"]] = keys_prop.get(e["key"], 0) + 1
        if e["passed"]:
            keys_prom[e["key"]] = keys_prom.get(e["key"], 0) + 1
    ratios = [e["after"] / e["base"] for e in kp]
    viol += sum(r > 1.10 for r in ratios)
    fin = metrics(ev)[-1]["tun"]
    tot["prop"] += len(pr); tot["pas"] += sum(e["passed"] for e in pr); tot["prom"] += len(pm); tot["kept"] += len(kp); tot["rb"] += len(rb)
    L.append(f"| {s} | {len(pr)} | {sum(e['passed'] for e in pr)} | {len(pm)} | {len(kp)} | {len(rb)} | "
             f"{max(ratios) if ratios else float('nan'):.3f} | eps {fin['eps']}, lr {fin['lr']:.2g}, burst {fin['burst']} |")
L.append(f"| 合计 | {tot['prop']} | {tot['pas']} | {tot['prom']} | {tot['kept']} | {tot['rb']} | | |")
L.append(f"\n各可调项被提出次数 {keys_prop}；通过次数 {keys_prom}")
L.append(f"\n**V0c 核对：** 保留的替换里观察期一般本领变差 > 10% 的次数 = {viol}（应为 0）")
L.append("\n## 描述：算力\n")
L.append("每个迭代个体：生活 3000 tick + 探针 1520 tick（探针 / 生活 = 51%）；不迭代个体探针 0。V0b 的比较**没有**算力对齐。")
open("results/v0_summary.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
