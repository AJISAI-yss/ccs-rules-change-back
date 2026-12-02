"""L4：越学越快？——同一个模型连续学一串新规则，看后来的规则是否学得更快。规则见 预注册 §2.16 L4。

世界：A2 机关世界（4 球、随机动作、含噪声球），机关球（第 1 个球，有标记）朝不同方向推会触发不同效果（这 10 帧的重力
乘以一个系数）。六条规则，效果类型按 反向 / 归零 / 加倍 重复两遍，方向各不相同：后三条与前三条效果相同、方向是新的，
所以"已经学过这类规则"可能让后三条学得更快，而难度按效果配对、可以直接比。
  L4_seq ：一个模型从出生起依次经历 6 段（每段 100 tick），第 k 段时规则 0..k 都生效（世界越来越丰富）
  L4_phys：对照。先在没有任何规则的世界里学 300 tick（只学物理），然后每条规则各从这个快照出发学 100 tick
           ——区分"学过规则所以学新规则更快"与"只是物理学得更熟"。
在线学习、蓄水池回放、批大小与步数同 L1 的 L_replay。
"""
from __future__ import annotations

import copy
import os
import time

import numpy as np
import torch

from ccs import env
from ccs.active import H, IMP, action_impulse, n_actions, sample_states, targets
from ccs.active2 import FIN, FOUT, Ensemble, features, is_noisy
from ccs.life1 import BATCH, BS, BUF, G_STEPS, K

DEV = torch.device("cpu")          # run_life4_gpu.py 设为 DirectML
PAUSE_FLAG = None                  # 游戏暂停标志（GPU 时）


class Paused(Exception):
    pass


RULES = [(2, -1.0), (6, 0.0), (0, 2.0), (4, -1.0), (1, 0.0), (5, 2.0)]   # (机关球方向, 重力系数)
PH, PRE, EV_EVERY = 100, 300, 2


def step_world(pos, vel, g, a, rng, active):
    balls = pos.shape[1]
    imp = action_impulse(a, balls)
    noisy = is_noisy(a, balls)
    if noisy.any():
        ang = rng.uniform(0, 2 * np.pi, noisy.sum())
        imp[noisy, balls - 1] = IMP * np.stack([np.cos(ang), np.sin(ang)], -1)
    mult = np.ones(len(a))
    for k in active:
        d, c = RULES[k]
        mult[a == 1 + d] = c
    return env.simulate(pos, vel + imp, g * mult, frames=H, collide_balls=True)


def rule_set(k, balls=4, n=300):
    rng = np.random.default_rng(9100 + k)
    pos, vel, g = sample_states(n, balls, rng)
    a = np.full(n, 1 + RULES[k][0])
    y, _ = step_world(pos, vel, g, a, rng, [k])
    return torch.from_numpy(features(pos, vel, g, a)), torch.from_numpy(targets(pos, vel, y))


class Learner:
    def __init__(self, seed, balls=4, steps=G_STEPS):
        self.steps = steps                                              # L4_seq2x（L4c-d 算力对照）用 2 × G_STEPS
        self.ens = Ensemble(K, seed, nll=True)
        for m in self.ens.models:
            m.to(DEV)
        # 搬设备后必须重建优化器：在 DirectML 上 .to() 会换成新的参数对象，旧优化器会去更新留在 CPU 上的旧参数
        self.ens.opts = [torch.optim.Adam(m.parameters(), lr=1e-3, foreach=DEV.type == "cpu") for m in self.ens.models]
        self.bufX = np.zeros((BUF, balls, FIN), np.float32); self.bufT = np.zeros((BUF, balls, FOUT), np.float32)
        self.seen = 0
        self.rng_tr = np.random.default_rng(50_000 + seed); self.rng_buf = np.random.default_rng(60_000 + seed)

    def learn(self, xn, tn):
        for i in range(len(xn)):
            if self.seen < BUF:
                self.bufX[self.seen], self.bufT[self.seen] = xn[i], tn[i]
            else:
                j = self.rng_buf.integers(0, self.seen + 1)
                if j < BUF:
                    self.bufX[j], self.bufT[j] = xn[i], tn[i]
            self.seen += 1
        nb, xt, tt = min(self.seen, BUF), torch.from_numpy(xn).to(DEV), torch.from_numpy(tn).to(DEV)
        for m, opt in zip(self.ens.models, self.ens.opts):
            m.train()
            for _ in range(self.steps):
                i1 = torch.from_numpy(self.rng_tr.integers(0, len(xn), BS // 2))
                i2 = self.rng_tr.integers(0, nb, BS // 2)
                xb = torch.cat([xt[i1.to(DEV)], torch.from_numpy(self.bufX[i2]).to(DEV)]); tb = torch.cat([tt[i1.to(DEV)], torch.from_numpy(self.bufT[i2]).to(DEV)])
                loss = self.ens._loss(m(xb, None), tb)
                opt.zero_grad(); loss.backward(); opt.step()

    def err(self, X, T, var):
        p = self.ens.predict_all(X.to(DEV)).mean(0)
        return float((((p - T.to(DEV)) ** 2) / var.to(DEV)).mean())


def live(L, ticks, active, seed, tag, rng_act, evset, var, balls=4):
    """tag：整数，区分各段经历的随机流（不用 hash，保证跨进程可复现）。"""
    """经历 ticks 个 tick；返回规则评估集上的误差曲线（每 EV_EVERY tick）。"""
    A, curve = n_actions(balls), []
    for t in range(ticks):
        if PAUSE_FLAG and os.path.exists(PAUSE_FLAG):
            raise Paused()
        world = np.random.default_rng(90_000_000 + seed * 100_000 + tag * 1000 + t)
        pos, vel, g = sample_states(BATCH, balls, world)
        a = rng_act.integers(0, A, BATCH)
        y, _ = step_world(pos, vel, g, a, world, active)
        L.learn(features(pos, vel, g, a), targets(pos, vel, y))
        if evset is not None and t % EV_EVERY == EV_EVERY - 1:
            curve.append(L.err(*evset, var))
    return curve


def run(cond, seed, balls=4, log=print):
    assert cond in ("L4_seq", "L4_phys", "L4_seq2x")
    torch.set_num_threads(1)
    t0 = time.time()
    sets = [rule_set(k, balls) for k in range(len(RULES))]
    rng0 = np.random.default_rng(9000)
    pos, vel, g = sample_states(1500, balls, rng0)
    a = rng0.integers(0, n_actions(balls), 1500)
    bad = np.isin(a, [1 + d for d, _ in RULES]) | is_noisy(a, balls)
    a[bad] = 0
    y, _ = step_world(pos, vel, g, a, rng0, [])
    gen = (torch.from_numpy(features(pos, vel, g, a)), torch.from_numpy(targets(pos, vel, y)))
    var = gen[1].reshape(-1, FOUT).var(0).clamp_min(1e-8)
    rng_act = np.random.default_rng(40_000 + seed)
    out = {"cond": cond, "seed": seed, "curves": [], "gen_end": []}
    if cond in ("L4_seq", "L4_seq2x"):
        L = Learner(seed, balls, 2 * G_STEPS if cond == "L4_seq2x" else G_STEPS)
        for k in range(len(RULES)):
            out["curves"].append(live(L, PH, list(range(k + 1)), seed, k, rng_act, sets[k], var))
            out["gen_end"].append(L.err(*gen, var))
            log(f"  {cond} s{seed} rule{k} mean={np.mean(out['curves'][-1]):.3f} end={out['curves'][-1][-1]:.3f} gen={out['gen_end'][-1]:.3f}")
    else:
        L = Learner(seed, balls)
        live(L, PRE, [], seed, 20, rng_act, None, var)
        snap = (copy.deepcopy(L.ens.models), copy.deepcopy([o.state_dict() for o in L.ens.opts]),
                L.bufX.copy(), L.bufT.copy(), L.seen)
        out["gen_pre"] = L.err(*gen, var)
        for k in range(len(RULES)):
            L.ens.models = copy.deepcopy(snap[0])
            L.ens.opts = [torch.optim.Adam(m.parameters(), lr=1e-3, foreach=DEV.type == "cpu") for m in L.ens.models]
            for o, sd in zip(L.ens.opts, snap[1]):
                o.load_state_dict(sd)
            L.bufX, L.bufT, L.seen = snap[2].copy(), snap[3].copy(), snap[4]
            out["curves"].append(live(L, PH, [k], seed, 10 + k, np.random.default_rng(41_000 + seed * 10 + k), sets[k], var))
            out["gen_end"].append(L.err(*gen, var))
            log(f"  {cond} s{seed} rule{k} mean={np.mean(out['curves'][-1]):.3f} end={out['curves'][-1][-1]:.3f}")
    out["wall_s"] = time.time() - t0
    out["config"] = dict(RULES=RULES, PH=PH, PRE=PRE, EV_EVERY=EV_EVERY, BATCH=BATCH, G_STEPS=L.steps, BS=BS, BUF=BUF, K=K)
    return out
