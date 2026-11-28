"""连续生命线 L1：一个模型从出生起持续在线学习，不重置，世界中途改规则又改回来。规则见 预注册 §2.16 L1。

世界沿用 A2 的机关世界（ccs/active2.py），只把"哪个动作是机关"做成随阶段变化：
  阶段 A（0 ≤ tick < P）：向正上方推机关球（TA）→ 这 10 帧内重力反向
  阶段 B（P ≤ tick < 2P）：规则改了：向正下方推机关球（TB）才反向，TA 变成普通推
  阶段 C（2P ≤ tick < 3P）：改回阶段 A 的规则
每个 tick 看到 BATCH 条新经历（随机动作），先用当前模型预测（记"意外"），再学。数据不全部保存：
  L_stream：只用这一批新经历学；L_replay：另有容量 BUF 的蓄水池回放，一半新、一半旧。
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ccs import env
from ccs.active import H, N_DIR, n_actions, sample_states, targets, action_impulse, IMP
from ccs.active2 import FIN, FOUT, Ensemble, features, is_noisy
from ccs.active4 import predict_mu_var

TA = 1 + 2            # 机关球，方向 2（正上方）
TB = 1 + 6            # 机关球，方向 6（正下方）
P, BATCH, G_STEPS, BS, BUF, K = 150, 64, 20, 128, 4000, 5
EVAL_EVERY = 5
Z_THR, Z_WIN, WARM = 3.0, 20, 30      # 意外检测：批误差相对前 Z_WIN 个 tick 的 z 分数；前 WARM 个 tick 不检测
DETECT_WIN = 10


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def phase(tick):
    return "A" if tick < P else ("B" if tick < 2 * P else "C")


def trig_of(ph):
    return TB if ph == "B" else TA


def step_world(pos, vel, g, a, rng, ph):
    balls = pos.shape[1]
    imp = action_impulse(a, balls)
    noisy = is_noisy(a, balls)
    if noisy.any():
        ang = rng.uniform(0, 2 * np.pi, noisy.sum())
        imp[noisy, balls - 1] = IMP * np.stack([np.cos(ang), np.sin(ang)], -1)
    g_eff = np.where(a == trig_of(ph), -g, g)
    return env.simulate(pos, vel + imp, g_eff, frames=H, collide_balls=True)


def make_set(n, balls, seed, ph, action=None, exclude=()):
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
    return torch.from_numpy(features(pos, vel, g, a)), torch.from_numpy(targets(pos, vel, y))


def err(ens, X, T, var):
    p = ens.predict_all(X).mean(0)
    return float((((p - T) ** 2) / var).mean())


def run(cond, seed, balls=4, log=print):
    assert cond in ("L_stream", "L_replay")
    torch.set_num_threads(1)
    t0 = time.time()
    rng_act = np.random.default_rng(40_000 + seed)
    rng_tr = np.random.default_rng(50_000 + seed)
    rng_buf = np.random.default_rng(60_000 + seed)
    A = n_actions(balls)
    # 评估集：一般动力学（排除两个机关动作与噪声球）；各规则下的机关动作
    gen = make_set(1500, balls, 9001, "A", exclude=(TA, TB))
    evs = {"TA_A": make_set(400, balls, 9002, "A", action=TA),       # 规则 A 下推 TA（反向）
           "TA_B": make_set(400, balls, 9002, "B", action=TA),       # 规则 B 下推 TA（普通）
           "TB_A": make_set(400, balls, 9003, "A", action=TB),       # 规则 A 下推 TB（普通）
           "TB_B": make_set(400, balls, 9003, "B", action=TB)}       # 规则 B 下推 TB（反向）
    var = gen[1].reshape(-1, FOUT).var(0).clamp_min(1e-8)
    ens = Ensemble(K, seed, nll=True)
    bufX = np.zeros((BUF, balls, FIN), np.float32); bufT = np.zeros((BUF, balls, FOUT), np.float32)
    seen = 0
    surprise, calib, curve, inc = [], [], [], []
    for tick in range(3 * P):
        ph = phase(tick)
        world = np.random.default_rng(70_000 + seed * 10_000 + tick)      # 两种条件看到相同经历
        pos, vel, g = sample_states(BATCH, balls, world)
        a = rng_act.integers(0, A, BATCH)
        y, _ = step_world(pos, vel, g, a, world, ph)
        xn, tn = features(pos, vel, g, a), targets(pos, vel, y)
        xt, tt = torch.from_numpy(xn), torch.from_numpy(tn)
        # 先预测，再学：意外 = 这批新经历在当前模型下的误差；自我估计 = 模型自己预测的方差
        mu, v = predict_mu_var(ens, xt)
        e_s = (((mu.mean(0) - tt) ** 2) / var).mean(dim=(1, 2))
        pv = ((v.mean(0) + mu.var(0)) / var).mean(dim=(1, 2))
        surprise.append(float(e_s.mean()))
        inc.append({"a": a.tolist(), "e": [round(float(x), 5) for x in e_s], "pv": [round(float(x), 5) for x in pv]})
        if tick >= 1:
            calib.append({"tick": tick, "rho": spearman(pv.numpy(), e_s.numpy())})
        # 学
        if cond == "L_stream":
            X, T = xt, tt
        else:
            for i in range(BATCH):                                       # 蓄水池抽样
                if seen < BUF:
                    bufX[seen], bufT[seen] = xn[i], tn[i]
                else:
                    j = rng_buf.integers(0, seen + 1)
                    if j < BUF:
                        bufX[j], bufT[j] = xn[i], tn[i]
                seen += 1
            nb = min(seen, BUF)
            X, T = None, None
        for m, opt in zip(ens.models, ens.opts):
            m.train()
            for _ in range(G_STEPS):
                if cond == "L_stream":
                    idx = torch.from_numpy(rng_tr.integers(0, BATCH, BS))
                    xb, tb = xt[idx], tt[idx]
                else:
                    i1 = torch.from_numpy(rng_tr.integers(0, BATCH, BS // 2))
                    i2 = rng_tr.integers(0, nb, BS // 2)
                    xb = torch.cat([xt[i1], torch.from_numpy(bufX[i2])])
                    tb = torch.cat([tt[i1], torch.from_numpy(bufT[i2])])
                loss = ens._loss(m(xb, None), tb)
                opt.zero_grad(); loss.backward(); opt.step()
        if tick % EVAL_EVERY == EVAL_EVERY - 1 or tick == 3 * P - 1:
            cur = "B" if ph == "B" else "A"
            row = {"tick": tick, "phase": ph, "gen": err(ens, *gen, var)}
            for k2, (X2, T2) in evs.items():
                row[k2] = err(ens, X2, T2, var)
            row["trig_cur"] = row["TB_B"] if cur == "B" else row["TA_A"]          # 当前规则下"该反向"的那个动作
            row["other_cur"] = row["TA_B"] if cur == "B" else row["TB_A"]          # 当前规则下的普通推
            curve.append(row)
            if tick % 50 == 49:
                log(f"  {cond} s{seed} t={tick} {ph} gen={row['gen']:.3f} trig_cur={row['trig_cur']:.3f} "
                    f"other_cur={row['other_cur']:.3f}")
    return {"cond": cond, "seed": seed, "curve": curve, "surprise": surprise, "calib": calib, "incoming": inc,
            "wall_s": time.time() - t0,
            "config": dict(P=P, BATCH=BATCH, G_STEPS=G_STEPS, BS=BS, BUF=BUF, K=K, TA=TA, TB=TB, balls=balls,
                           Z_THR=Z_THR, Z_WIN=Z_WIN, WARM=WARM, DETECT_WIN=DETECT_WIN)}
