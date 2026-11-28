"""L3：快慢双记忆（互补学习系统）。规则见 预注册 §2.16 L3。

世界、三段规则、随机动作、经历流同 L1。L1 显示单一记忆有两难：只学眼前适应快 7 倍但一般本领差 37%，带回放反之。
  L3_cls     ：两个集成。快记忆只用这一批新经历学（= L1 的 L_stream），慢记忆带蓄水池回放（= L1 的 L_replay）。
               预测时按动作选"最近更准的那个"：每个动作分别记两套记忆在新经历上（学之前）的误差滑动平均（α = 0.3），
               取较小的那个。智能体知道自己做了什么动作，所以按动作分组是它自己能用的信息。
  L3_replay2x：算力对照。单个带回放的集成，每 tick 学 40 步（与 L3_cls 两个集成各 20 步的总算力相同）。
L1 的 L_stream、L_replay 作为参照（同一经历流）。
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ccs.active import n_actions, sample_states, targets
from ccs.active2 import FIN, FOUT, Ensemble, features, is_noisy
from ccs.life1 import BATCH, BS, BUF, EVAL_EVERY, G_STEPS, K, P, TA, TB, phase, step_world

GATE_A = 0.3


def make_set_a(n, balls, seed, ph, action=None, exclude=()):
    rng = np.random.default_rng(seed)
    pos, vel, g = sample_states(n, balls, rng)
    if action is None:
        a = rng.integers(0, n_actions(balls), n)
        bad = np.isin(a, list(exclude)) | is_noisy(a, balls)
        while bad.any():
            a[bad] = rng.integers(0, n_actions(balls), bad.sum())
            bad = np.isin(a, list(exclude)) | is_noisy(a, balls)
    else:
        a = np.full(n, action)
    y, _ = step_world(pos, vel, g, a, rng, ph)
    return torch.from_numpy(features(pos, vel, g, a)), torch.from_numpy(targets(pos, vel, y)), a


class Mem:
    def __init__(self, seed, balls, replay, steps, salt):
        self.ens = Ensemble(K, seed * 7 + salt, nll=True)
        self.replay, self.steps = replay, steps
        self.bufX = np.zeros((BUF, balls, FIN), np.float32); self.bufT = np.zeros((BUF, balls, FOUT), np.float32)
        self.seen = 0
        self.rng_tr = np.random.default_rng(50_000 + seed * 3 + salt); self.rng_buf = np.random.default_rng(60_000 + seed * 3 + salt)

    def pred(self, X):
        return self.ens.predict_all(X).mean(0)

    def learn(self, xn, tn):
        xt, tt = torch.from_numpy(xn), torch.from_numpy(tn)
        if self.replay:
            for i in range(len(xn)):
                if self.seen < BUF:
                    self.bufX[self.seen], self.bufT[self.seen] = xn[i], tn[i]
                else:
                    j = self.rng_buf.integers(0, self.seen + 1)
                    if j < BUF:
                        self.bufX[j], self.bufT[j] = xn[i], tn[i]
                self.seen += 1
        nb = min(self.seen, BUF)
        for m, opt in zip(self.ens.models, self.ens.opts):
            m.train()
            for _ in range(self.steps):
                if self.replay:
                    i1 = torch.from_numpy(self.rng_tr.integers(0, len(xn), BS // 2)); i2 = self.rng_tr.integers(0, nb, BS // 2)
                    xb = torch.cat([xt[i1], torch.from_numpy(self.bufX[i2])]); tb = torch.cat([tt[i1], torch.from_numpy(self.bufT[i2])])
                else:
                    idx = torch.from_numpy(self.rng_tr.integers(0, len(xn), BS)); xb, tb = xt[idx], tt[idx]
                loss = self.ens._loss(m(xb, None), tb)
                opt.zero_grad(); loss.backward(); opt.step()


def run(cond, seed, balls=4, log=print):
    assert cond in ("L3_cls", "L3_replay2x")
    torch.set_num_threads(1)
    t0 = time.time()
    rng_act = np.random.default_rng(40_000 + seed)
    A = n_actions(balls)
    gen = make_set_a(1500, balls, 9001, "A", exclude=(TA, TB))
    evs = {"TA_A": make_set_a(400, balls, 9002, "A", action=TA), "TA_B": make_set_a(400, balls, 9002, "B", action=TA),
           "TB_A": make_set_a(400, balls, 9003, "A", action=TB), "TB_B": make_set_a(400, balls, 9003, "B", action=TB)}
    var = gen[1].reshape(-1, FOUT).var(0).clamp_min(1e-8)
    if cond == "L3_cls":
        fast, slow = Mem(seed, balls, False, G_STEPS, 1), Mem(seed, balls, True, G_STEPS, 2)
    else:
        slow = Mem(seed, balls, True, 2 * G_STEPS, 2)
        fast = None
    ef, es, eset = np.zeros(A), np.zeros(A), np.zeros(A, bool)
    use_fast_hist, curve = [], []

    def predict(X, a):
        ps = slow.pred(X)
        if fast is None:
            return ps
        pf = fast.pred(X)
        uf = torch.from_numpy(eset[a] & (ef[a] < es[a]))[:, None, None]
        return torch.where(uf, pf, ps)

    def err(X, T, a):
        return float((((predict(X, a) - T) ** 2) / var).mean())

    for tick in range(3 * P):
        ph = phase(tick)
        world = np.random.default_rng(70_000 + seed * 10_000 + tick)
        pos, vel, g = sample_states(BATCH, balls, world)
        a = rng_act.integers(0, A, BATCH)
        y, _ = step_world(pos, vel, g, a, world, ph)
        xn, tn = features(pos, vel, g, a), targets(pos, vel, y)
        if fast is not None:                                              # 先预测、更新门控，再学
            xt, tt = torch.from_numpy(xn), torch.from_numpy(tn)
            e_f = (((fast.pred(xt) - tt) ** 2) / var).mean(dim=(1, 2)).numpy()
            e_sl = (((slow.pred(xt) - tt) ** 2) / var).mean(dim=(1, 2)).numpy()
            for act in np.unique(a):
                mf, ms = e_f[a == act].mean(), e_sl[a == act].mean()
                if eset[act]:
                    ef[act] = (1 - GATE_A) * ef[act] + GATE_A * mf; es[act] = (1 - GATE_A) * es[act] + GATE_A * ms
                else:
                    ef[act], es[act], eset[act] = mf, ms, True
            use_fast_hist.append({"all": float((eset & (ef < es)).mean()), "TA": bool(eset[TA] and ef[TA] < es[TA]),
                                  "TB": bool(eset[TB] and ef[TB] < es[TB])})
            fast.learn(xn, tn)
        slow.learn(xn, tn)
        if tick % EVAL_EVERY == EVAL_EVERY - 1:
            cur = "B" if ph == "B" else "A"
            row = {"tick": tick, "phase": ph, "gen": err(*gen)}
            for k2, (X2, T2, a2) in evs.items():
                row[k2] = err(X2, T2, a2)
            row["trig_cur"] = row["TB_B"] if cur == "B" else row["TA_A"]
            row["other_cur"] = row["TA_B"] if cur == "B" else row["TB_A"]
            curve.append(row)
            if tick % 50 == 49:
                log(f"  {cond} s{seed} t={tick} {ph} gen={row['gen']:.3f} trig_cur={row['trig_cur']:.3f} other_cur={row['other_cur']:.3f}")
    return {"cond": cond, "seed": seed, "curve": curve, "use_fast": use_fast_hist, "wall_s": time.time() - t0,
            "config": dict(P=P, BATCH=BATCH, G_STEPS=G_STEPS, BS=BS, BUF=BUF, K=K, TA=TA, TB=TB, GATE_A=GATE_A)}
