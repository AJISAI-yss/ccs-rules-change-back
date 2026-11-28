"""L5：按意外分配学习算力。规则见 预注册 §2.16 L5。

世界、三段规则、随机动作、在线学习 + 蓄水池回放同 L1 的 L_replay。两种条件总学习步数相同（每个集成成员一生 ≤ 450 × 20 步）：
  L5_fixed：每个 tick 固定学 20 步（= L1 的 L_replay）
  L5_adapt：平时省着用、报警时集中投入。每个 tick 存入 20 步进"算力账户"（上限 1,200）：
      平时每 tick 只学 14 步（存下 6 步）；账户满了就把当 tick 的存入全部用掉，不浪费。
      报警（"自信地错"）：每条新经历的误差除以模型自己预测的方差（集成的偶然方差 + 成员间分歧），按维度平均；
      任一条 > 30（tick 30 以后）→ 接下来 10 个 tick 每 tick 最多学 60 步（不超过账户余额）。
      噪声动作模型已学会"不确定"，比值不大；规则一变，模型很自信却错了，比值骤升。
      阈值来自开跑前的一次校准（种子 1、每阶段 60 tick、固定分配）：平稳期最大 22.9，第一次改规则后 52.9 / 77.7。
（冒烟测试中最初的"按批平均超额误差成比例分配"被噪声淹没、账户攒不下余额，与固定分配几乎一样，开跑前改为本设计。）
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ccs.active import n_actions, sample_states, targets
from ccs.active2 import FIN, FOUT, Ensemble, features
from ccs.active4 import predict_mu_var
from ccs.life1 import BATCH, BS, BUF, EVAL_EVERY, G_STEPS, K, P, TA, TB, err, make_set, phase, step_world

CALM, BURST, BURST_LEN, Z_ALARM, WARM, BANK_MAX = 14, 60, 10, 30.0, 30, 1200


def run(cond, seed, balls=4, log=print):
    assert cond in ("L5_fixed", "L5_adapt")
    torch.set_num_threads(1)
    t0 = time.time()
    rng_act = np.random.default_rng(40_000 + seed)
    rng_tr = np.random.default_rng(50_000 + seed)
    rng_buf = np.random.default_rng(60_000 + seed)
    A = n_actions(balls)
    gen = make_set(1500, balls, 9001, "A", exclude=(TA, TB))
    evs = {"TA_A": make_set(400, balls, 9002, "A", action=TA), "TA_B": make_set(400, balls, 9002, "B", action=TA),
           "TB_A": make_set(400, balls, 9003, "A", action=TB), "TB_B": make_set(400, balls, 9003, "B", action=TB)}
    var = gen[1].reshape(-1, FOUT).var(0).clamp_min(1e-8)
    ens = Ensemble(K, seed, nll=True)
    bufX = np.zeros((BUF, balls, FIN), np.float32); bufT = np.zeros((BUF, balls, FOUT), np.float32)
    seen, bank, burst = 0, 0, 0
    alarms = []
    S_hist, steps_hist, curve = [], [], []
    for tick in range(3 * P):
        ph = phase(tick)
        world = np.random.default_rng(70_000 + seed * 10_000 + tick)      # 与 L1 相同的经历流
        pos, vel, g = sample_states(BATCH, balls, world)
        a = rng_act.integers(0, A, BATCH)
        y, _ = step_world(pos, vel, g, a, world, ph)
        xn, tn = features(pos, vel, g, a), targets(pos, vel, y)
        xt, tt = torch.from_numpy(xn), torch.from_numpy(tn)
        mu, v = predict_mu_var(ens, xt)
        zmax = float((((mu.mean(0) - tt) ** 2) / (v.mean(0) + mu.var(0))).mean(dim=(1, 2)).max())
        S_hist.append(float(zmax))
        if cond == "L5_fixed":
            steps = G_STEPS
        else:
            if tick >= WARM and zmax > Z_ALARM:
                burst = BURST_LEN
                alarms.append(tick)
            bank += G_STEPS
            if burst > 0:
                steps = min(BURST, bank); burst -= 1
            else:
                steps = min(CALM, bank)
            bank -= steps
            if bank > BANK_MAX:
                steps += bank - BANK_MAX; bank = BANK_MAX
        steps_hist.append(steps)
        for i in range(BATCH):
            if seen < BUF:
                bufX[seen], bufT[seen] = xn[i], tn[i]
            else:
                j = rng_buf.integers(0, seen + 1)
                if j < BUF:
                    bufX[j], bufT[j] = xn[i], tn[i]
            seen += 1
        nb = min(seen, BUF)
        for mdl, opt in zip(ens.models, ens.opts):
            mdl.train()
            for _ in range(steps):
                i1 = torch.from_numpy(rng_tr.integers(0, BATCH, BS // 2))
                i2 = rng_tr.integers(0, nb, BS // 2)
                xb = torch.cat([xt[i1], torch.from_numpy(bufX[i2])]); tb = torch.cat([tt[i1], torch.from_numpy(bufT[i2])])
                loss = ens._loss(mdl(xb, None), tb)
                opt.zero_grad(); loss.backward(); opt.step()
        if tick % EVAL_EVERY == EVAL_EVERY - 1:
            cur = "B" if ph == "B" else "A"
            row = {"tick": tick, "phase": ph, "gen": err(ens, *gen, var)}
            for k2, (X2, T2) in evs.items():
                row[k2] = err(ens, X2, T2, var)
            row["trig_cur"] = row["TB_B"] if cur == "B" else row["TA_A"]
            row["other_cur"] = row["TA_B"] if cur == "B" else row["TB_A"]
            curve.append(row)
            if tick % 50 == 49:
                log(f"  {cond} s{seed} t={tick} {ph} gen={row['gen']:.3f} trig_cur={row['trig_cur']:.3f} "
                    f"other_cur={row['other_cur']:.3f} steps(last50)={np.mean(steps_hist[-50:]):.1f}")
    return {"cond": cond, "seed": seed, "curve": curve, "S": S_hist, "steps": steps_hist,
            "total_steps": int(np.sum(steps_hist)), "alarms": alarms, "wall_s": time.time() - t0,
            "config": dict(P=P, BATCH=BATCH, G_STEPS=G_STEPS, BS=BS, BUF=BUF, K=K, TA=TA, TB=TB,
                           CALM=CALM, BURST=BURST, BURST_LEN=BURST_LEN, Z_ALARM=Z_ALARM, WARM=WARM, BANK_MAX=BANK_MAX)}
