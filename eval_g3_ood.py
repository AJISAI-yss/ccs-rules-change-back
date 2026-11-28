"""G3 的 OOD 描述（预注册 §2.18 补充，2026-11-24 写定，G3 结果出来前）：§6 要求"样本效率高"的结论同时看 OOD。

对四个条件 tick 3000 的最终存档（results/g3/<条件>/state.pt），在 6 个球的世界里评估（训练只见过 4 个球）：
  · ood_gen ：6 球一般动力学（1,500 个状态；动作限于不动与推第 0–2 个球，且排除所有规则的机关动作——这些动作编号在 4 球与 6 球下相同，门控可用）；
  · ood_trig：6 球、该种子最后一段生效规则的机关动作（300 个状态）。
归一化方差用 6 球一般动力学集自己的目标方差。只作描述，不进入 G3 判定。
  python eval_g3_ood.py [G3 目录，默认 results/g3]
"""
import json
import os
import sys

import numpy as np
import torch

import ccs.g3 as G
from ccs.active import n_actions, sample_states, targets
from ccs.active2 import FOUT, features, is_noisy
from ccs.life4 import RULES, step_world
from ccs.v0 import rule_schedule

BASE = sys.argv[1] if len(sys.argv) > 1 else "results/g3"
B = 6
torch.set_num_threads(2)


def ood_sets():
    rng = np.random.default_rng(9600)
    pos, vel, g = sample_states(1500, B, rng)
    a = rng.integers(0, 25, 1500)                                          # 不动 + 推第 0–2 个球
    bad = np.isin(a, [1 + d for d, _ in RULES]) | is_noisy(a, B)
    while bad.any():
        a[bad] = rng.integers(0, 25, bad.sum()); bad = np.isin(a, [1 + d for d, _ in RULES]) | is_noisy(a, B)
    y, _ = step_world(pos, vel, g, a, rng, [])
    gen = (torch.from_numpy(features(pos, vel, g, a)), torch.from_numpy(targets(pos, vel, y)), a)
    var = gen[1].reshape(-1, FOUT).var(0).clamp_min(1e-8)
    rules = []
    for k, (d, _) in enumerate(RULES):
        r2 = np.random.default_rng(9700 + k)
        p2, v2, g2 = sample_states(300, B, r2)
        a2 = np.full(300, 1 + d)
        y2, _ = step_world(p2, v2, g2, a2, r2, [k])
        rules.append((torch.from_numpy(features(p2, v2, g2, a2)), torch.from_numpy(targets(p2, v2, y2)), a2))
    return gen, rules, var


gen, rules, var = ood_sets()
out = {}
for cond in [c for c in G.ALL_CONDS if os.path.exists(f"{BASE}/{c}/state.pt")]:      # G3：四个条件；O4a：该目录里有的条件
    S = torch.load(f"{BASE}/{cond}/state.pt", weights_only=False)
    seeds = [json.loads(l) for l in open(f"{BASE}/{cond}/events.jsonl", encoding="utf-8")][0]["seeds"]
    pop = G.PopG3(seeds, G.ALL_CONDS[cond]); pop.load(S["pop"])
    pop.balls = B                                                          # 只影响预测时的形状；集合 Transformer 本身不限球数
    tick = S["tick"]
    eg = pop.errs(gen[0], gen[1], gen[2], var)
    last = [rule_schedule(s)[(tick - 1) // G.E] for s in seeds]
    et = np.zeros(len(seeds))
    for r in set(last):
        er = pop.errs(rules[r][0], rules[r][1], rules[r][2], var)
        for i in range(len(seeds)):
            if last[i] == r:
                et[i] = er[i]
    out[cond] = {"tick": tick, "seeds": seeds, "ood_gen": eg.tolist(), "ood_trig": et.tolist(), "last_rule": last}
json.dump(out, open(f"{BASE}/ood.json", "w"), indent=1)
L = [f"# G3 OOD 描述（6 球；最终存档 tick {next(iter(out.values()))['tick']}）\n", "| 条件 | 6 球一般动力学 | 6 球最后一段规则的机关误差 |", "|---|---|---|"]
for c, v in out.items():
    L.append(f"| {c} | {np.mean(v['ood_gen']):.4f} | {np.mean(v['ood_trig']):.4f} |")
open(f"{BASE}/ood_summary.md" if BASE != "results/g3" else "results/g3_ood_summary.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
