"""O6a：观点机制叠在双记忆上是否还有增益；好处来自"认对"还是"标签隔离"。规则见 预注册 §2.21「O6a」。

一生、世界、观点网络与 L7 完全相同（复用 ccs/life7.py，不改它）。内循环一律用 L7 的不验证版（报警那一刻当场比较并采用）。
  O6_replay：= L7_replay（单一记忆，观点固定第 0 行，每 tick 20 步）
  O6_nv    ：= L7_noverify（单一记忆 + 观点，20 步）
  O6_rand  ：同 O6_nv，报警时两个草稿照样学、候选照样打分，但采用的候选在候选集中均匀随机抽（独立随机数）
  O6_drep  ：双记忆。快记忆 = L7_dual 的快记忆（只学眼前，20 步）；慢记忆 = O6_replay 的学习者（20 步）；门控同 L7_dual。共 40 步
  O6_dnv   ：同 O6_drep，但慢记忆 = O6_nv 的学习者。O6_drep 与 O6_dnv 的慢记忆结构、初始化相同，只差观点机制
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ccs import life7 as L
from ccs.active import n_actions, sample_states, targets
from ccs.active2 import features
from ccs.life1 import G_STEPS
from ccs.life3 import GATE_A, Mem
from ccs.life6 import gen_actions
from ccs.v0 import eval_sets

CONDS = ("O6_replay", "O6_nv", "O6_rand", "O6_drep", "O6_dnv")
SLOW = {"O6_replay": "L7_replay", "O6_nv": "L7_noverify", "O6_rand": "L7_noverify", "O6_drep": "L7_replay", "O6_dnv": "L7_noverify"}
DUAL = ("O6_drep", "O6_dnv")


class RandAgent(L.Agent):
    """报警时的学习与打分同 L7_noverify，只把"采用最好的"换成"均匀随机采用一个候选"。"""

    def __init__(self, seed, balls):
        super().__init__("L7_noverify", seed, balls)
        self.rng_rand = np.random.default_rng(90_000 + seed)

    def _adopt(self, h, tick, rule, scores):
        c = self.cands()
        return super()._adopt(c[int(self.rng_rand.integers(len(c)))], tick, rule, scores)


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
    ag = RandAgent(seed, balls) if cond == "O6_rand" else L.Agent(SLOW[cond], seed, balls)
    dual = cond in DUAL
    if dual:
        fast = Mem(seed, balls, False, G_STEPS, 1)                       # 与 L7_dual 的快记忆相同
        ef, es, eset = np.zeros(A), np.zeros(A), np.zeros(A, bool)

    def slow_pred(X):
        return ag.pred_cur(X)[0].mean(0)

    def predict(X, a):
        if not dual:
            return slow_pred(X)
        with torch.no_grad():
            pf = fast.pred(X)
        ps = slow_pred(X)
        uf = torch.from_numpy(eset[a] & (ef[a] < es[a]))[:, None, None]
        return torch.where(uf, pf, ps)

    def err(X, T, a):
        return float((((predict(X, a) - T) ** 2) / var).mean())

    out = {"cond": cond, "seed": seed, "ticks": [], "rule": [], "trig": [], "gen_ticks": [], "gen": [], "cur": [], "z": [], "alarms": [],
           "use_fast": []}
    for tick in range(total):
        k = sched[tick // L.E]
        world = np.random.default_rng(80_000_000 + seed * 100_000 + tick)  # 与 L7 相同的经历流
        pos, vel, g = sample_states(L.BATCH, balls, world)
        a = rng_act.integers(0, A, L.BATCH)                               # 不验证版没有质疑期，动作全随机（同 L7_noverify）
        y, _ = L.step7(pos, vel, g, a, world, [k])
        xn, tn = features(pos, vel, g, a), targets(pos, vel, y)
        if dual:                                                          # 门控：学习之前，按动作比较快、慢记忆的误差（同 L7_dual）
            xt, tt = torch.from_numpy(xn), torch.from_numpy(tn)
            with torch.no_grad():
                pf = fast.pred(xt)
            ps = slow_pred(xt)
            e_f = (((pf - tt) ** 2) / var).mean(dim=(1, 2)).numpy(); e_s = (((ps - tt) ** 2) / var).mean(dim=(1, 2)).numpy()
            for act in np.unique(a):
                mf, ms = e_f[a == act].mean(), e_s[a == act].mean()
                if eset[act]:
                    ef[act] = (1 - GATE_A) * ef[act] + GATE_A * mf; es[act] = (1 - GATE_A) * es[act] + GATE_A * ms
                else:
                    ef[act], es[act], eset[act] = mf, ms, True
        z, alarm = ag.observe(xn, tn, tick, k)                            # 慢记忆（或单一记忆）：报警 + 学习，20 步
        out["z"].append(z)
        if alarm:
            out["alarms"].append(tick)
        if dual:
            fast.learn(xn, tn)                                            # 快记忆 20 步
        if (tick + 1) % L.METRIC_EVERY == 0:
            out["ticks"].append(tick + 1); out["rule"].append(k)
            out["trig"].append(err(rsets[k][0], rsets[k][1], rule_act[k]))
            out["cur"].append(ag.cur)
            out["use_fast"].append(float((eset & (ef < es)).mean()) if dual else 0.0)
            if (tick + 1) % L.GEN_EVERY == 0:
                out["gen_ticks"].append(tick + 1); out["gen"].append(err(gen[0], gen[1], gen_act))
            if (tick + 1) % L.E == 0:
                log(f"  {cond} s{seed} t={tick + 1} rule={k} trig={out['trig'][-1]:.3f} gen={out['gen'][-1]:.3f} "
                    f"n_ctx={ag.n_ctx} cur={ag.cur} adopts={sum(e['kind'] == 'adopt' for e in ag.events)}")
    out["member_steps"] = ag.member_steps + (total * G_STEPS if dual else 0)
    out["events"] = ag.events
    out["n_ctx"] = ag.n_ctx
    out["wall_s"] = time.time() - t0
    out["config"] = dict(E=L.E, N_EP=L.N_EP, TOTAL=total, CD=L.CD, MAXC=L.MAXC, Z_ALARM=L.Z_ALARM, WARM=L.WARM,
                         RULES7=L.RULES7, schedule=sched, BATCH=L.BATCH, G_STEPS=G_STEPS, slow=SLOW[cond], dual=dual)
    return out
