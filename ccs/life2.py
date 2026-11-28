"""L2：A 线最小闭环——模型自己选动作 → 预测后果 → 发现误差 → 在线修正。规则见 预注册 §2.16 L2。

世界与一生的三段规则同 L1（ccs/life1.py：阶段 A 推 TA 反重力，B 改成 TB，C 改回）。所有条件都带 L1 的蓄水池回放。
每个 tick 64 条经历，区别只在"选哪个动作"：
  L2_R    ：随机动作
  L2_HD   ：集成均值的分歧（A2–A4 的 HD），每个状态取分数最高的动作
  L2_DEUP ：DEUP（Lahlou 等，TMLR 2023）——认知不确定性 = 预测的泛化误差 − 偶然噪声估计。
            误差预测器 g 只在"新经历学之前的误差"（留出残差）上训练，且只用最近 W 个 tick（跟上模型的进步）；
            偶然噪声按动作用"重复探针"直接测：同一状态同一动作做两次，结果差的一半即偶然方差（婴儿也会重复同一个动作）。
HD 与 DEUP 都留 ε = 0.1 的随机动作。DEUP 每 tick 用 4 对重复探针（8 条），其余 56 条按分数选，总预算与其他条件相同。
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from ccs.active import n_actions, sample_states, targets
from ccs.active2 import FIN, FOUT, Ensemble, features, is_noisy
from ccs.life1 import (BATCH, BS, BUF, EVAL_EVERY, G_STEPS, K, P, TA, TB, err, make_set, phase, spearman,
                       step_world)
from ccs.models import SetTransformer

EPS, W_G, G_D, N_PROBE = 0.1, 20, 32, 4


def eff_rank(m):
    rs = []
    for n_, p in m.named_parameters():
        if p.dim() == 2 and min(p.shape) >= 8:
            s = torch.linalg.svdvals(p.detach())
            rs.append(float((s.sum() ** 2) / (s ** 2).sum() / min(p.shape)))   # 归一化参与比（奇异值一次方）
    return float(np.mean(rs))


class ErrPred:
    """DEUP 的误差预测器：特征 → 该经历在当前模型下的预期误差（非负）。"""

    def __init__(self, seed, balls):
        torch.manual_seed(seed * 100 + 77)
        self.m = SetTransformer(None, FIN, 1, d=G_D, layers=2)
        self.opt = torch.optim.Adam(self.m.parameters(), lr=1e-3)
        self.win = []                                                      # 最近 W_G 个 tick 的 (x, e)

    def __call__(self, X):
        self.m.eval()
        with torch.no_grad():
            return F.softplus(self.m(X, None).mean(dim=(1, 2)))

    def add(self, x, e):
        self.win.append((x, e)); self.win = self.win[-W_G:]

    def train(self, rng, steps=G_STEPS):
        X = torch.cat([w[0] for w in self.win]); E = torch.cat([w[1] for w in self.win])
        self.m.train()
        for _ in range(steps):
            idx = torch.from_numpy(rng.integers(0, len(X), min(BS, len(X))))
            p = F.softplus(self.m(X[idx], None).mean(dim=(1, 2)))
            loss = ((p - E[idx]) ** 2).mean()
            self.opt.zero_grad(); loss.backward(); self.opt.step()


def run(cond, seed, balls=4, log=print):
    base, eps = cond, EPS
    if cond.startswith("L2_DEUP_e"):                   # L2e：DEUP 加大随机覆盖（ε = 后缀 / 100）
        base, eps = "L2_DEUP", int(cond.split("_e")[1]) / 100
    assert base in ("L2_R", "L2_HD", "L2_DEUP")
    torch.set_num_threads(1)
    t0 = time.time()
    rng_act = np.random.default_rng(40_000 + seed)
    rng_tr = np.random.default_rng(50_000 + seed)
    rng_buf = np.random.default_rng(60_000 + seed)
    rng_g = np.random.default_rng(80_000 + seed)
    A = n_actions(balls)
    noisy_act = is_noisy(np.arange(A), balls)
    gen = make_set(1500, balls, 9001, "A", exclude=(TA, TB))
    evs = {"TA_A": make_set(400, balls, 9002, "A", action=TA), "TA_B": make_set(400, balls, 9002, "B", action=TA),
           "TB_A": make_set(400, balls, 9003, "A", action=TB), "TB_B": make_set(400, balls, 9003, "B", action=TB)}
    var = gen[1].reshape(-1, FOUT).var(0).clamp_min(1e-8)
    ens = Ensemble(K, seed, nll=True)
    gp = ErrPred(seed, balls) if base == "L2_DEUP" else None
    alea_sum, alea_n = np.zeros(A), np.zeros(A)
    bufX = np.zeros((BUF, balls, FIN), np.float32); bufT = np.zeros((BUF, balls, FOUT), np.float32)
    seen = 0
    curve, acts, calib, surprise = [], [], [], []
    for tick in range(3 * P):
        ph = phase(tick)
        world = np.random.default_rng(70_000 + seed * 10_000 + tick)
        n_probe = N_PROBE if base == "L2_DEUP" else 0
        m = BATCH - 2 * n_probe
        pos, vel, g = sample_states(m + n_probe, balls, world)
        # ---- 选动作 ----
        a = rng_act.integers(0, A, m)
        chosen = np.zeros(m, bool)
        if base != "L2_R" and tick > 0:
            cand = np.tile(np.arange(A), m)
            xs = torch.from_numpy(features(np.repeat(pos[:m], A, 0), np.repeat(vel[:m], A, 0), np.repeat(g[:m], A), cand))
            if base == "L2_HD":
                pr = ens.predict_all(xs)
                sc = (pr.var(0) / var).mean(dim=(1, 2)).reshape(m, A).numpy()
            else:
                alea = np.where(alea_n > 0, alea_sum / np.maximum(alea_n, 1), 0.0)
                sc = gp(xs).reshape(m, A).numpy() - alea[None]
            greedy = rng_act.random(m) >= eps
            a[greedy] = sc[greedy].argmax(1)
            chosen = greedy
        # ---- 执行（DEUP 另做重复探针）----
        y, _ = step_world(pos[:m], vel[:m], g[:m], a, world, ph)
        xn, tn = features(pos[:m], vel[:m], g[:m], a), targets(pos[:m], vel[:m], y)
        if n_probe:
            pa = (tick * n_probe + np.arange(n_probe)) % A                     # 轮流探每个动作
            pp, pv_, pg = pos[m:], vel[m:], g[m:]
            y1, _ = step_world(pp, pv_, pg, pa, world, ph)
            y2, _ = step_world(pp, pv_, pg, pa, world, ph)
            t1, t2 = targets(pp, pv_, y1), targets(pp, pv_, y2)
            d = 0.5 * (((torch.from_numpy(t1) - torch.from_numpy(t2)) ** 2) / var).mean(dim=(1, 2)).numpy()
            np.add.at(alea_sum, pa, d); np.add.at(alea_n, pa, 1)
            xp = features(pp, pv_, pg, pa)
            xn, tn = np.concatenate([xn, xp, xp]), np.concatenate([tn, t1, t2])
        xt, tt = torch.from_numpy(xn), torch.from_numpy(tn)
        acts.append({"noisy": float(noisy_act[a[chosen]].mean()) if chosen.any() else None,
                     "TA": float((a == TA).mean()), "TB": float((a == TB).mean())})
        # ---- 先预测、记误差（留出残差），再学 ----
        p_mean = ens.predict_all(xt).mean(0)
        e_s = (((p_mean - tt) ** 2) / var).mean(dim=(1, 2))
        surprise.append(float(e_s.mean()))
        if gp is not None:
            if tick > 0:
                calib.append(spearman(gp(xt).numpy(), e_s.numpy()))
            gp.add(xt, e_s)
            gp.train(rng_g)
        for i in range(len(xn)):
            if seen < BUF:
                bufX[seen], bufT[seen] = xn[i], tn[i]
            else:
                j = rng_buf.integers(0, seen + 1)
                if j < BUF:
                    bufX[j], bufT[j] = xn[i], tn[i]
            seen += 1
        nb = min(seen, BUF)
        nn_ = len(xn)
        for mdl, opt in zip(ens.models, ens.opts):
            mdl.train()
            for _ in range(G_STEPS):
                i1 = torch.from_numpy(rng_tr.integers(0, nn_, BS // 2))
                i2 = rng_tr.integers(0, nb, BS // 2)
                xb = torch.cat([xt[i1], torch.from_numpy(bufX[i2])]); tb = torch.cat([tt[i1], torch.from_numpy(bufT[i2])])
                loss = ens._loss(mdl(xb, None), tb)
                opt.zero_grad(); loss.backward(); opt.step()
        if tick % EVAL_EVERY == EVAL_EVERY - 1:
            cur = "B" if ph == "B" else "A"
            row = {"tick": tick, "phase": ph, "gen": err(ens, *gen, var), "eff_rank": eff_rank(ens.models[0])}
            for k2, (X2, T2) in evs.items():
                row[k2] = err(ens, X2, T2, var)
            row["trig_cur"] = row["TB_B"] if cur == "B" else row["TA_A"]
            row["other_cur"] = row["TA_B"] if cur == "B" else row["TB_A"]
            curve.append(row)
            if tick % 50 == 49:
                log(f"  {cond} s{seed} t={tick} {ph} gen={row['gen']:.3f} trig_cur={row['trig_cur']:.3f} "
                    f"other_cur={row['other_cur']:.3f} noisy={np.mean([x['noisy'] for x in acts[-50:] if x['noisy'] is not None] or [0]):.2f}")
    return {"cond": cond, "seed": seed, "curve": curve, "acts": acts, "calib": calib, "surprise": surprise,
            "alea": (alea_sum / np.maximum(alea_n, 1)).tolist(), "wall_s": time.time() - t0,
            "config": dict(P=P, BATCH=BATCH, G_STEPS=G_STEPS, BS=BS, BUF=BUF, K=K, TA=TA, TB=TB, EPS=eps,
                           W_G=W_G, G_D=G_D, N_PROBE=N_PROBE, balls=balls)}
