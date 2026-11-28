"""v0.1 判定（预注册 §2.17b，开跑前写定）。读 results/v01/pop/events.jsonl。

个体排列：SEEDS = [0, 0, 1, 1, 2, 2, 3, 3]，ITER = [True, False] * 4 → 第 2k 个是种子 k 的迭代版，第 2k+1 个是不迭代版。
"""
import json
import os

import numpy as np

PATH = os.environ.get("V01_EVENTS", "results/v01/pop/events.jsonl")
E, PT, N_PROBE_WORLDS, TOTAL, N = 150, 20, 2, 3000, 8
ev = [json.loads(l) for l in open(PATH, encoding="utf-8")]
met = {}
for e in ev:
    if e["kind"] == "metric":
        met[(e["tick"], e["who"])] = e                                    # 中断继续后的重复 tick 以后写的为准
ticks = sorted({t for t, _ in met})


def series(who, key, lo=1, hi=TOTAL):
    return np.array([met[(t, who)][key] for t in ticks if lo <= t <= hi and (t, who) in met])


L = ["# v0.1 判定（预注册 §2.17b）", "", f"指标点：{len(ticks)} 个 tick（最后 {ticks[-1] if ticks else None}），{N} 个个体", ""]
it = [2 * k for k in range(4)]; fr = [2 * k + 1 for k in range(4)]
tr_i = np.array([series(w, "trig_cur", 1501).mean() for w in it]); tr_f = np.array([series(w, "trig_cur", 1501).mean() for w in fr])
ge_i = np.array([series(w, "gen", 1501).mean() for w in it]); ge_f = np.array([series(w, "gen", 1501).mean() for w in fr])
d = tr_i - tr_f; rel = d.mean() / tr_f.mean(); se = d.std(ddof=1) / np.sqrt(len(d))
gen_rel = (ge_i - ge_f).mean() / ge_f.mean()
ok = rel <= -0.05 and -d.mean() > 2 * se and gen_rel <= 0.05
L += ["## V01b 自我迭代有用（后半生 tick 1501–3000）", "",
      "| 种子 | 迭代版机关误差 | 不迭代版 | 迭代版一般本领 | 不迭代版 |", "|---|---|---|---|---|"]
L += [f"| {k} | {tr_i[k]:.4f} | {tr_f[k]:.4f} | {ge_i[k]:.4f} | {ge_f[k]:.4f} |" for k in range(4)]
L += ["", f"机关误差 迭代 − 不迭代：{rel:+.1%}（配对差均值 {d.mean():+.4f}，2·SE {2 * se:.4f}）；一般本领 {gen_rel:+.1%} → **{'支持' if ok else '未支持'}**（只有 4 对，功效低）", ""]

props = [e for e in ev if e["kind"] == "proposal"]; prom = [e for e in ev if e["kind"] == "promote"]
rb = [e for e in ev if e["kind"] == "rollback"]; kept = [e for e in ev if e["kind"] == "kept"]
viol = [e for e in kept if e["after"] > 1.10 * e["base"]]
L += ["## V01c 关口可靠", "", f"提案 {len(props)}，通过 {sum(e['passed'] for e in props)}，替换 {len(prom)}，回滚 {len(rb)}，保留 {len(kept)}；"
      f"应回滚而未回滚：{len(viol)} → **{'成立' if not viol else '不成立'}**", ""]
L += ["## 描述", ""]
first = lambda w: np.array([met[(t, w)]["trig_cur"] for t in ticks if (t - 1) % E < 30 and t > E and (t, w) in met])
L += [f"- 规则改变后前 30 tick 的机关误差（每段一个点，tick ≡ 25 mod 150）：迭代版 {np.mean([first(w).mean() for w in it]):.4f}，不迭代版 {np.mean([first(w).mean() for w in fr]):.4f}"]
L += [f"- 门控转向快记忆的比例（全程平均）：迭代版 {np.mean([series(w, 'fast_share').mean() for w in it]):.3f}，不迭代版 {np.mean([series(w, 'fast_share').mean() for w in fr]):.3f}"]
pt = len(props) * PT * N_PROBE_WORLDS * 2
L += [f"- 算力开销：探针 {pt} 个体·tick / 迭代版生活 {4 * TOTAL} 个体·tick = {pt / (4 * TOTAL):.0%}"]
final = {}
for e in ev:
    if e["kind"] == "metric" and e["who"] in it:
        final[e["who"]] = e["tun"]
L += [f"- 迭代版最终可调项：" + "；".join(f"种子 {w // 2}：{final.get(w)}" for w in it)]
L += [f"- 各被采用的改动：" + "；".join(f"t={e['tick']} 个体{e['who']} {e['prev']}→{e['new']}" for e in prom)]
print("\n".join(L))
open("results/v01_summary.md" if PATH.startswith("results/") else os.path.join(os.path.dirname(PATH), "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
