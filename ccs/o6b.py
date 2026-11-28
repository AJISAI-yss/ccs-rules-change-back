"""O6b：先贴临时标签，巩固时再认——合并重复的观点。规则见 预注册 §2.21「O6b」（2026-11-26 晚写定，开跑前）。

一生、世界、观点网络与 L7 / O6a 完全相同（复用 ccs/life7.py、ccs/o6.py，不改它们）。内循环用 L7 的不验证版（= O6_nv）。
  O6_nv     ：= O6a 的 O6_nv（单一记忆 + 观点，每 tick 20 步）
  O6b_merge ：同 O6_nv；另外每 MERGE_EVERY tick（不在质疑期时）做一次"再认"：回放池里样本数 ≥ MIN_N 的每个活观点，
              各取最多 N_PER 个样本，算"用观点 b 预测观点 a 的样本"的误差 err[a][b]（只前向，不学习）。
              err[a][b] ≤ (1 + TAU)·err[a][a] 且 err[b][a] ≤ (1 + TAU)·err[b][b] 的一对算"同一个东西"：
              把较新的那个并进较旧的（回放池里的标签改写、当前观点若是它就改指向旧的），它从此不再是候选。
              每次检查里每个观点最多参与一次合并；按两个比值之和从小到大贪心选。梯度步数与 O6_nv 相同。
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ccs import life7 as L
from ccs.active import n_actions, sample_states, targets
from ccs.active2 import features
from ccs.life6 import gen_actions
from ccs.v0 import eval_sets

CONDS = ("O6_nv", "O6b_merge")
MERGE_EVERY, MIN_N, N_PER, TAU = 50, 64, 128, 0.10


class MergeAgent(L.Agent):
    def __init__(self, seed, balls):
        super().__init__("L7_noverify", seed, balls)
        self.alive = {0}
        self.rng_merge = np.random.default_rng(95_000 + seed)
        self.merges = []

    def cands(self):
        return [j for j in sorted(self.alive) if j != self.cur] + ["stay", "new"]

    def _adopt(self, h, tick, rule, scores):
        n0 = self.n_ctx
        super()._adopt(h, tick, rule, scores)
        if self.n_ctx > n0:
            self.alive.add(self.n_ctx - 1)

    @torch.no_grad()
    def recognize(self, tick, rule):
        nb = min(self.seen, L.BUF)
        C = self.bufC[:nb]
        labs = [j for j in sorted(self.alive) if (C == j).sum() >= MIN_N]
        if len(labs) < 2:
            return
        idx = {}
        for a in labs:
            w = np.flatnonzero(C == a)
            idx[a] = w if len(w) <= N_PER else self.rng_merge.choice(w, N_PER, replace=False)
        err = {}
        for a in labs:
            X, T = torch.from_numpy(self.bufX[idx[a]]), torch.from_numpy(self.bufT[idx[a]])
            for b in labs:
                mu, _ = self.pred_lib(X, b)
                err[(a, b)] = float(((mu.mean(0) - T) ** 2).mean())
        pairs = []
        for i, a in enumerate(labs):
            for b in labs[i + 1:]:
                ra, rb = err[(a, b)] / err[(a, a)], err[(b, a)] / err[(b, b)]
                if ra <= 1 + TAU and rb <= 1 + TAU:
                    pairs.append((ra + rb, a, b))
        used = set()
        for _, a, b in sorted(pairs):
            if a in used or b in used:
                continue
            old, young = min(a, b), max(a, b)
            self.bufC[:nb][self.bufC[:nb] == young] = old
            if self.cur == young:
                self.cur = old
            self.alive.discard(young); used |= {a, b}
            self.merges.append({"tick": tick, "rule": rule, "into": old, "from": young, "ra": err[(young, old)] / err[(young, young)],
                                "rb": err[(old, young)] / err[(old, old)]})


def run(cond, seed, balls=4, total=L.TOTAL, log=print):
    assert cond in CONDS
    torch.set_num_threads(1)
    t0 = time.time()
    A = n_actions(balls)
    sched = L.schedule7(seed)
    gen, _, var = eval_sets(balls)
    gen_act = gen_actions(balls)
    rsets = [L.rule_set7(k, balls) for k in range(len(L.RULES7))]
    rule_act = [np.full(300, 1 + d) for d, _ in L.RULES7]
    rng_act = np.random.default_rng(40_000 + seed)
    ag = MergeAgent(seed, balls) if cond == "O6b_merge" else L.Agent("L7_noverify", seed, balls)

    def err(X, T):
        return float((((ag.pred_cur(X)[0].mean(0) - T) ** 2) / var).mean())

    out = {"cond": cond, "seed": seed, "ticks": [], "rule": [], "trig": [], "gen_ticks": [], "gen": [], "cur": [], "n_alive": [], "alarms": []}
    for tick in range(total):
        k = sched[tick // L.E]
        world = np.random.default_rng(80_000_000 + seed * 100_000 + tick)  # 与 L7 / O6a 相同的经历流
        pos, vel, g = sample_states(L.BATCH, balls, world)
        a = rng_act.integers(0, A, L.BATCH)
        y, _ = L.step7(pos, vel, g, a, world, [k])
        xn, tn = features(pos, vel, g, a), targets(pos, vel, y)
        z, alarm = ag.observe(xn, tn, tick, k)
        if alarm:
            out["alarms"].append(tick)
        if cond == "O6b_merge" and (tick + 1) % MERGE_EVERY == 0 and not ag.doubt:
            ag.recognize(tick, k)
        if (tick + 1) % L.METRIC_EVERY == 0:
            out["ticks"].append(tick + 1); out["rule"].append(k)
            out["trig"].append(err(rsets[k][0], rsets[k][1]))
            out["cur"].append(ag.cur)
            out["n_alive"].append(len(ag.alive) if cond == "O6b_merge" else ag.n_ctx)
            if (tick + 1) % L.GEN_EVERY == 0:
                out["gen_ticks"].append(tick + 1); out["gen"].append(err(gen[0], gen[1]))
            if (tick + 1) % L.E == 0:
                log(f"  {cond} s{seed} t={tick + 1} rule={k} trig={out['trig'][-1]:.3f} n_ctx={ag.n_ctx} alive={out['n_alive'][-1]}")
    out["member_steps"] = ag.member_steps
    out["events"] = ag.events
    out["merges"] = getattr(ag, "merges", [])
    out["n_ctx"] = ag.n_ctx
    out["wall_s"] = time.time() - t0
    out["config"] = dict(E=L.E, TOTAL=total, schedule=sched, MERGE_EVERY=MERGE_EVERY, MIN_N=MIN_N, N_PER=N_PER, TAU=TAU)
    return out
