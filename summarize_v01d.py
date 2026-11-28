"""V01d 判定（预注册 §2.17d，开跑前写定）。读 results/v01d/g*/events.jsonl。

每组的个体排列：birth 事件里的 seeds 是 [s0, s0, s1, s1, ...]，iterate 是 [True, False, ...]
→ 第 2k 个是第 k 个种子的迭代版，第 2k+1 个是不迭代版。
"""
import glob
import json
import os

import numpy as np

ROOT = os.environ.get("V01D_DIR", "results/v01d")
E, TOTAL = 150, 3000
rows = []                     # 每个种子一行
props, prom, rb, kept, probe = [], [], [], [], 0
for p in sorted(glob.glob(os.path.join(ROOT, "g*", "events.jsonl"))):
    ev = [json.loads(l) for l in open(p, encoding="utf-8")]
    head = next(e for e in ev if e["kind"] == "birth")
    seeds, it = head["seeds"], head["iterate"]
    met = {}
    for e in ev:
        if e["kind"] == "metric":
            met[(e["tick"], e["who"])] = e                                # 续跑后的重复 tick 以后写的为准
    assert max(t for t, _ in met) == TOTAL, f"{p} 还没跑完"
    ticks = sorted({t for t, _ in met})
    ser = lambda w, key, lo=1: np.array([met[(t, w)][key] for t in ticks if t >= lo])
    first = lambda w: np.array([met[(t, w)]["trig_cur"] for t in ticks if (t - 1) % E < 30 and t > E])
    for k in range(len(seeds) // 2):
        i, f = 2 * k, 2 * k + 1
        assert seeds[i] == seeds[f] and it[i] and not it[f]
        rows.append(dict(seed=seeds[i], tr_i=ser(i, "trig_cur", 1501).mean(), tr_f=ser(f, "trig_cur", 1501).mean(),
                         ge_i=ser(i, "gen", 1501).mean(), ge_f=ser(f, "gen", 1501).mean(),
                         first_i=first(i).mean(), first_f=first(f).mean(), tun=met[(TOTAL, i)]["tun"]))
    for e in ev:
        e["_g"] = os.path.basename(os.path.dirname(p))
    props += [e for e in ev if e["kind"] == "proposal"]; prom += [e for e in ev if e["kind"] == "promote"]
    rb += [e for e in ev if e["kind"] == "rollback"]; kept += [e for e in ev if e["kind"] == "kept"]

n = len(rows)
A = lambda key: np.array([r[key] for r in rows])
tr_i, tr_f, ge_i, ge_f = A("tr_i"), A("tr_f"), A("ge_i"), A("ge_f")
d = tr_i - tr_f; rel = d.mean() / tr_f.mean(); se = d.std(ddof=1) / np.sqrt(n)
gen_rel = ge_i.mean() / ge_f.mean() - 1
ok = rel <= -0.05 and -d.mean() > 2 * se and gen_rel <= 0.05
L = [f"# V01d 判定（预注册 §2.17d）：v0.1 + D_cur 关口，{n} 对", "",
     "## V01d-① 自我迭代有用（后半生 tick 1501–3000）", "",
     "| 种子 | 迭代版机关误差 | 不迭代版 | 迭代版一般本领 | 不迭代版 |", "|---|---|---|---|---|"]
L += [f"| {r['seed']} | {r['tr_i']:.4f} | {r['tr_f']:.4f} | {r['ge_i']:.4f} | {r['ge_f']:.4f} |" for r in rows]
L += ["", f"机关误差 迭代 − 不迭代：{rel:+.1%}（配对差均值 {d.mean():+.4f}，2·SE {2 * se:.4f}，迭代版更好的种子 {int((d < 0).sum())}/{n}）；"
      f"一般本领 {gen_rel:+.1%}（门槛 ≤ +5%）→ **V01d-①：{'支持' if ok else '未支持'}**", ""]
viol = [e for e in kept if e["after"] > 1.10 * e["base"]]
L += ["## V01d-② 关口与回滚按规则执行", "", f"提案 {len(props)}，通过 {sum(e['passed'] for e in props)}，替换 {len(prom)}，回滚 {len(rb)}，保留 {len(kept)}；"
      f"应回滚而未回滚：{len(viol)} → **{'成立' if not viol else '不成立'}**", ""]
L += ["## 描述", ""]
dg = ge_i - ge_f
L += [f"- 一般本领配对差 {dg.mean():+.5f}（2·SE {2 * dg.std(ddof=1) / np.sqrt(n):.5f}）"]
L += [f"- 规则改变后前 30 tick 的机关误差：迭代版 {A('first_i').mean():.4f}，不迭代版 {A('first_f').mean():.4f}（{A('first_i').mean() / A('first_f').mean() - 1:+.1%}）"]
pt = len(props) * 8 * 5 * 2
L += [f"- 算力开销：探针 {pt} 个体·tick / 迭代版生活 {n * TOTAL} 个体·tick = {pt / (n * TOTAL):.0%}"]
L += [f"- 放行率 {sum(e['passed'] for e in props) / max(len(props), 1):.1%}；按改动种类：" + "，".join(
    f"{k} {sum(e['passed'] for e in props if e['key'] == k)}/{sum(e['key'] == k for e in props)}" for k in ("eps", "lr", "gate_a"))]
L += ["- 迭代版最终可调项：" + "；".join(f"{r['seed']}：{r['tun']}" for r in rows)]
L += ["- 与 v0.1（原关口，种子 0–3，ROCm）的对照只作描述：v0.1 后半生机关误差 +1.2%，76 提案通过 9"]
out = os.path.join("results", "v01d_summary.md")
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
