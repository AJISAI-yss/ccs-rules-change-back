"""O6a 事后描述（不进判定，2026-11-26 写定后再跑）：换标签测试——观点本身承载了多少规则信息。

重跑 O6_nv / O6_rand 的单个种子（与 ccs/o6.py 的 run 完全相同的经历流与学习；每 5 tick 的 trig 与已存 JSON 比对，确认逐位复现），
途中额外做两种只读的评估（不改变学习）：
  ① 每 25 tick：在当前规则的考试集上，用观点库里每一个观点（以及全零向量"没有观点"）分别预测，记误差。
  ② 每段末：每个观点 × 7 条规则的误差矩阵（这个观点"意味着"哪条规则、在别的规则上错多少）。
事先写定要看的量（tools/o6_swap_sum.py 计算）：
  a. 换标签比：回到旧规则的段里，其他观点误差的中位数 ÷ 当前观点误差；以及"没有观点" ÷ 当前观点。
     ≫ 1 → 观点承载规则信息；≈ 1 → 观点主要起隔离作用。
  b. 认错的代价：当前观点误差 − 库里最好观点的误差（如果总能选对，还能好多少）。
  c. 清楚度（段末矩阵）：每个观点在它最擅长的规则上的误差 vs 在其他规则上的误差中位数之比（尖锐度）；
     以及"擅长同一条规则的观点有几个"（重复的观点）。
  .venv/bin/python tools/o6_swap.py <cond> <seed> <out.json>
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

from ccs import life7 as L
from ccs.active import n_actions, sample_states, targets
from ccs.active2 import features
from ccs.life6 import gen_actions
from ccs.o6 import SLOW, RandAgent
from ccs.v0 import eval_sets


def main(cond, seed, outp, balls=4, total=L.TOTAL):
    assert cond in ("O6_nv", "O6_rand")
    torch.set_num_threads(1)
    t0 = time.time()
    A = n_actions(balls)
    sched = L.schedule7(seed)
    gen, _, var = eval_sets(balls)
    rsets = [L.rule_set7(k, balls) for k in range(len(L.RULES7))]
    rule_act = [np.full(300, 1 + d) for d, _ in L.RULES7]
    rng_act = np.random.default_rng(40_000 + seed)
    ag = RandAgent(seed, balls) if cond == "O6_rand" else L.Agent(SLOW[cond], seed, balls)
    zero = torch.zeros(L.CD)

    def e_of(mu, k):
        return float((((mu - rsets[k][1]) ** 2) / var).mean())

    def e_lib(j, k):
        return e_of(ag.pred_lib(rsets[k][0], j)[0].mean(0), k)

    def e_zero(k):
        X = rsets[k][0]
        return e_of(ag.net.mu_var(X, zero.expand(len(X), L.CD))[0].mean(0), k)

    out = {"cond": cond, "seed": seed, "trig": [], "swap": [], "mat": []}
    for tick in range(total):
        k = sched[tick // L.E]
        world = np.random.default_rng(80_000_000 + seed * 100_000 + tick)
        pos, vel, g = sample_states(L.BATCH, balls, world)
        a = rng_act.integers(0, A, L.BATCH)
        y, _ = L.step7(pos, vel, g, a, world, [k])
        xn, tn = features(pos, vel, g, a), targets(pos, vel, y)
        ag.observe(xn, tn, tick, k)
        if (tick + 1) % L.METRIC_EVERY == 0:
            out["trig"].append(e_of(ag.pred_cur(rsets[k][0])[0].mean(0), k))
        if (tick + 1) % 25 == 0:
            out["swap"].append({"tick": tick + 1, "rule": int(k), "cur": int(ag.cur), "n_ctx": int(ag.n_ctx),
                                "e": [e_lib(j, k) for j in range(ag.n_ctx)], "e_zero": e_zero(k)})
        if (tick + 1) % L.E == 0:
            out["mat"].append({"tick": tick + 1, "rule": int(k), "cur": int(ag.cur),
                               "e": [[e_lib(j, kk) for kk in range(len(L.RULES7))] for j in range(ag.n_ctx)]})
            print(f"{cond} s{seed} t={tick + 1} n_ctx={ag.n_ctx} {time.time() - t0:.0f}s", flush=True)
    ref = json.load(open(f"results/o6/{cond}_s{seed}.json", encoding="utf-8"))["trig"]
    out["max_abs_diff_vs_o6"] = float(np.max(np.abs(np.array(out["trig"]) - np.array(ref[:len(out["trig"])]))))
    out["wall_s"] = time.time() - t0
    json.dump(out, open(outp, "w", encoding="utf-8"))
    print(f"DONE {cond} s{seed} diff_vs_o6={out['max_abs_diff_vs_o6']:.3g}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], total=int(sys.argv[4]) if len(sys.argv) > 4 else L.TOTAL)
