"""L4c：双记忆版的"越学越快"检验。规则见 预注册 §2.16 L4c。

L4（单一回放记忆）显示"越学越慢"：后三条规则比效果相同的前三条慢 25%，先学物理 300 tick 再学规则 0 比从头学慢一倍多。
推测：回放里旧经历越来越多，稀释新规则的证据（与 L1 同一机理）。这里把记忆换成 L3 的快慢双记忆（按动作选最近更准的那个），
其余与 L4 完全相同（世界、六条规则、随机动作、每段 100 tick、L4_phys 先学物理 300 tick）。
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from ccs.active import n_actions, sample_states, targets
from ccs.active2 import FOUT, features, is_noisy
from ccs.life1 import BATCH
from ccs.life3 import GATE_A, Mem
from ccs.life4 import EV_EVERY, PH, PRE, RULES, rule_set, step_world


class CLS:
    def __init__(self, seed, balls=4):
        from ccs.life1 import G_STEPS
        self.fast, self.slow = Mem(seed, balls, False, G_STEPS, 1), Mem(seed, balls, True, G_STEPS, 2)
        A = n_actions(balls)
        self.ef, self.es, self.eset = np.zeros(A), np.zeros(A), np.zeros(A, bool)

    def predict(self, X, a):
        ps, pf = self.slow.pred(X), self.fast.pred(X)
        uf = torch.from_numpy(self.eset[a] & (self.ef[a] < self.es[a]))[:, None, None]
        return torch.where(uf, pf, ps)

    def learn(self, xn, tn, a, var):
        xt, tt = torch.from_numpy(xn), torch.from_numpy(tn)
        e_f = (((self.fast.pred(xt) - tt) ** 2) / var).mean(dim=(1, 2)).numpy()
        e_s = (((self.slow.pred(xt) - tt) ** 2) / var).mean(dim=(1, 2)).numpy()
        for act in np.unique(a):
            mf, ms = e_f[a == act].mean(), e_s[a == act].mean()
            if self.eset[act]:
                self.ef[act] = (1 - GATE_A) * self.ef[act] + GATE_A * mf; self.es[act] = (1 - GATE_A) * self.es[act] + GATE_A * ms
            else:
                self.ef[act], self.es[act], self.eset[act] = mf, ms, True
        self.fast.learn(xn, tn); self.slow.learn(xn, tn)

    def err(self, X, T, a, var):
        return float((((self.predict(X, a) - T) ** 2) / var).mean())


def live(L, ticks, active, seed, tag, rng_act, evset, var, balls=4):
    A, curve = n_actions(balls), []
    for t in range(ticks):
        world = np.random.default_rng(90_000_000 + seed * 100_000 + tag * 1000 + t)       # 与 L4 相同的经历流
        pos, vel, g = sample_states(BATCH, balls, world)
        a = rng_act.integers(0, A, BATCH)
        y, _ = step_world(pos, vel, g, a, world, active)
        L.learn(features(pos, vel, g, a), targets(pos, vel, y), a, var)
        if evset is not None and t % EV_EVERY == EV_EVERY - 1:
            curve.append(L.err(*evset, var))
    return curve


def run(cond, seed, balls=4, log=print):
    assert cond in ("L4c_seq", "L4c_phys")
    torch.set_num_threads(1)
    t0 = time.time()
    sets = []
    for k in range(len(RULES)):
        X, T = rule_set(k, balls)
        sets.append((X, T, np.full(len(X), 1 + RULES[k][0])))
    rng0 = np.random.default_rng(9000)
    pos, vel, g = sample_states(1500, balls, rng0)
    a = rng0.integers(0, n_actions(balls), 1500)
    a[np.isin(a, [1 + d for d, _ in RULES]) | is_noisy(a, balls)] = 0
    y, _ = step_world(pos, vel, g, a, rng0, [])
    gen = (torch.from_numpy(features(pos, vel, g, a)), torch.from_numpy(targets(pos, vel, y)), a)
    var = gen[1].reshape(-1, FOUT).var(0).clamp_min(1e-8)
    rng_act = np.random.default_rng(40_000 + seed)
    out = {"cond": cond, "seed": seed, "curves": [], "gen_end": []}
    if cond == "L4c_seq":
        L = CLS(seed, balls)
        for k in range(len(RULES)):
            out["curves"].append(live(L, PH, list(range(k + 1)), seed, k, rng_act, sets[k], var))
            out["gen_end"].append(L.err(*gen, var))
            log(f"  {cond} s{seed} rule{k} mean={np.mean(out['curves'][-1]):.3f}")
    else:
        L = CLS(seed, balls)
        live(L, PRE, [], seed, 20, rng_act, None, var)
        out["gen_pre"] = L.err(*gen, var)
        snap = copy.deepcopy(L)
        for k in range(len(RULES)):
            L = copy.deepcopy(snap)
            out["curves"].append(live(L, PH, [k], seed, 10 + k, np.random.default_rng(41_000 + seed * 10 + k), sets[k], var))
            out["gen_end"].append(L.err(*gen, var))
            log(f"  {cond} s{seed} rule{k} mean={np.mean(out['curves'][-1]):.3f}")
    out["wall_s"] = time.time() - t0
    out["config"] = dict(RULES=RULES, PH=PH, PRE=PRE, EV_EVERY=EV_EVERY, GATE_A=GATE_A)
    return out
