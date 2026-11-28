"""L6：因材施教——按情境自己选学法（策略性学习者）。规则见 预注册 §2.16 L6。

一生同 v0 / G3：六条规则（ccs/life4.RULES），每 150 tick 换一条当前生效的规则（40% 回到见过的），3,000 tick，给定状态，
随机动作（只看"怎么学"，不看"去哪儿学"）。每 tick 64 条新经历，先预测（记新经历上的误差与"自信地错"报警），再学。

学习者（L6_fast / slow / rule / strat）：一个 β-NLL 集成（K = 5）+ 容量 4,000 的蓄水池（经历总是存进去），每 tick 20 步。
两种学法：
  fast：只用这一批新经历学（= L1 的 L_stream）；
  slow：一半新经历、一半蓄水池回放（= L1 的 L_replay）。
  L6_fast / L6_slow：一直用同一种学法。
  L6_rule ：手写的情境规则——"意外"时用 fast，平时用 slow。
  L6_strat：自己学"什么情境用什么学法"。情境由 L5 的"自信地错"报警决定（每条新经历的误差 ÷ 模型自己预测的方差，
            按维度平均，任一条 > 30 即报警；tick 30 以前不报）：
              意外段：报警时开始，10 个 tick 内没有新报警就结束（最长 40 tick）；
              平时段：其余时间，每 30 tick 切成一段（报警打断则提前结束）。
            每段开始时为该情境选一种学法；段结束后得到回报 = 每 tick 学习进展
              r = (log e_开始 − log ē_结束) / 段长，e = 新经历上（学之前）的平均归一化误差，
              ē_结束 = 段的最后 2 个 tick 与下一段第 1 个 tick 的 e 的平均。
            选法：该情境下某学法回报少于 2 个 → 先试它；否则 ε-贪心（ε = 0.2），价值 = 最近 6 个回报的平均。
            出生到第一次报警这段固定用 slow，不计入学习。
参照（不进主判定）：
  L6_dual：L3 的快慢双记忆（两个集成各 20 步，算力 2 倍），按动作选最近更准的那个（α = 0.3）。
  L6_shift（时机对照，2026-11-24 补，结果出来前）：照搬同一种子 L6_rule 每个 tick 的学法序列，但整体推后 75 tick
            （前 75 tick 用 slow）——fast 的总量和成段方式与 L6_rule 相同，只是不再对准"意外"。
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ccs.active import n_actions, sample_states, targets
from ccs.active2 import FIN, FOUT, Ensemble, features, is_noisy
from ccs.active4 import predict_mu_var
from ccs.life1 import BATCH, BS, BUF, G_STEPS, K
from ccs.life3 import GATE_A, Mem
from ccs.life4 import RULES, step_world
from ccs.v0 import eval_sets, rule_schedule

E, TOTAL, METRIC_EVERY = 150, 3000, 5
Z_ALARM, WARM, SURP_LEN, SURP_MAX, CALM_WIN = 30.0, 30, 10, 40, 30
EPS, MIN_TRY, VAL_WIN = 0.2, 2, 6
CONDS = ("L6_fast", "L6_slow", "L6_rule", "L6_strat", "L6_dual")
ARMS = ("slow", "fast")


class Switcher:
    """单个集成 + 总在记录的蓄水池；每 tick 按给定学法学。"""

    def __init__(self, seed, balls):
        self.ens = Ensemble(K, seed, nll=True)
        self.bufX = np.zeros((BUF, balls, FIN), np.float32); self.bufT = np.zeros((BUF, balls, FOUT), np.float32)
        self.seen = 0
        self.rng_tr = np.random.default_rng(50_000 + seed); self.rng_buf = np.random.default_rng(60_000 + seed)

    def pred(self, X):
        with torch.no_grad():
            return self.ens.predict_all(X).mean(0)

    def learn(self, xn, tn, mode):
        for i in range(len(xn)):
            if self.seen < BUF:
                self.bufX[self.seen], self.bufT[self.seen] = xn[i], tn[i]
            else:
                j = self.rng_buf.integers(0, self.seen + 1)
                if j < BUF:
                    self.bufX[j], self.bufT[j] = xn[i], tn[i]
            self.seen += 1
        nb, xt, tt = min(self.seen, BUF), torch.from_numpy(xn), torch.from_numpy(tn)
        for m, opt in zip(self.ens.models, self.ens.opts):
            m.train()
            for _ in range(G_STEPS):
                if mode == "fast":
                    idx = torch.from_numpy(self.rng_tr.integers(0, len(xn), BS)); xb, tb = xt[idx], tt[idx]
                else:
                    i1 = torch.from_numpy(self.rng_tr.integers(0, len(xn), BS // 2)); i2 = self.rng_tr.integers(0, nb, BS // 2)
                    xb = torch.cat([xt[i1], torch.from_numpy(self.bufX[i2])]); tb = torch.cat([tt[i1], torch.from_numpy(self.bufT[i2])])
                loss = self.ens._loss(m(xb, None), tb)
                opt.zero_grad(); loss.backward(); opt.step()


SHIFT = 75


def run(cond, seed, balls=4, total=TOTAL, log=print, rule_modes=None):
    assert cond in CONDS + ("L6_shift",)
    if cond == "L6_shift":
        assert rule_modes is not None and len(rule_modes) >= total - SHIFT
        shift_seq = [0] * SHIFT + list(rule_modes[:total - SHIFT])
    torch.set_num_threads(1)
    t0 = time.time()
    A = n_actions(balls)
    sched = rule_schedule(seed)
    gen, rule_sets, var = eval_sets(balls)
    rng_act = np.random.default_rng(40_000 + seed)
    rng_pol = np.random.default_rng(70_000 + seed)                      # 只给 L6_strat 的 ε-贪心用
    if cond == "L6_dual":
        fast, slow = Mem(seed, balls, False, G_STEPS, 1), Mem(seed, balls, True, G_STEPS, 2)
        ef, es, eset = np.zeros(A), np.zeros(A), np.zeros(A, bool)
        sw = None
    else:
        sw = Switcher(seed, balls)

    def predict(X, a):
        if sw is not None:
            return sw.pred(X)
        with torch.no_grad():
            pf, ps = fast.pred(X), slow.pred(X)
        uf = torch.from_numpy(eset[a] & (ef[a] < es[a]))[:, None, None]
        return torch.where(uf, pf, ps)

    def err(X, T, a):
        return float((((predict(X, a) - T) ** 2) / var).mean())

    out = {"cond": cond, "seed": seed, "ticks": [], "rule": [], "trig": [], "gen": [], "e": [], "z": [], "mode": [],
           "alarms": [], "segments": [], "use_fast": []}
    # 评估集的动作（门控按动作选记忆时要用）
    gen_act = gen_actions(balls)
    rule_act = [np.full(len(X), 1 + d) for (X, _), (d, _) in zip(rule_sets, RULES)]

    # —— L6_rule / L6_strat 的情境状态 ——
    ctx, seg_start, seg_arm, last_alarm, birth = "C", 0, "slow", -10 ** 9, True
    rewards = {(c, a): [] for c in ("S", "C") for a in ARMS}
    e_hist = []

    def choose(c):
        n = {a: len(rewards[(c, a)]) for a in ARMS}
        few = [a for a in ARMS if n[a] < MIN_TRY]
        if few:
            m = min(n[a] for a in few)
            cand = [a for a in few if n[a] == m]
            return cand[int(rng_pol.integers(len(cand)))]
        if rng_pol.random() < EPS:
            return ARMS[int(rng_pol.integers(len(ARMS)))]
        v = {a: np.mean(rewards[(c, a)][-VAL_WIN:]) for a in ARMS}
        return max(ARMS, key=lambda a: (v[a], a == "slow"))

    def close_segment(tick):
        """在 tick（下一段的第一个 tick，e 已算出）结束当前段，记回报。"""
        L = tick - seg_start
        if L <= 0:
            return
        e0 = e_hist[seg_start]
        e1 = float(np.mean(e_hist[max(seg_start, tick - 2):tick + 1]))
        r = (np.log(e0) - np.log(e1)) / L
        out["segments"].append({"start": seg_start, "len": L, "ctx": ctx, "arm": seg_arm, "r": float(r), "birth": birth})
        if cond == "L6_strat" and not birth:
            rewards[(ctx, seg_arm)].append(float(r))

    for tick in range(total):
        k = sched[tick // E]
        world = np.random.default_rng(80_000_000 + seed * 100_000 + tick)
        pos, vel, g = sample_states(BATCH, balls, world)
        a = rng_act.integers(0, A, BATCH)
        y, _ = step_world(pos, vel, g, a, world, [k])
        xn, tn = features(pos, vel, g, a), targets(pos, vel, y)
        xt, tt = torch.from_numpy(xn), torch.from_numpy(tn)

        if sw is not None:
            with torch.no_grad():
                mu, v = predict_mu_var(sw.ens, xt)
            pm = mu.mean(0)
            e = float((((pm - tt) ** 2) / var).mean())
            z = float((((pm - tt) ** 2) / (v.mean(0) + mu.var(0))).mean(dim=(1, 2)).max())
            e_hist.append(e); out["e"].append(e); out["z"].append(z)
            alarm = tick >= WARM and z > Z_ALARM
            if alarm:
                out["alarms"].append(tick); last_alarm = tick
            # 情境与段
            if cond in ("L6_rule", "L6_strat"):
                new_seg = None
                if ctx == "C" and alarm:
                    new_seg = "S"
                elif ctx == "S" and (tick - last_alarm >= SURP_LEN or tick - seg_start >= SURP_MAX):
                    new_seg = "S" if alarm else "C"
                elif ctx == "C" and not birth and tick - seg_start >= CALM_WIN:
                    new_seg = "C"
                if new_seg is not None:
                    close_segment(tick)
                    ctx, seg_start, birth = new_seg, tick, False
                    seg_arm = ("fast" if ctx == "S" else "slow") if cond == "L6_rule" else choose(ctx)
                mode = seg_arm
            elif cond == "L6_shift":
                mode = "fast" if shift_seq[tick] else "slow"
            else:
                mode = "fast" if cond == "L6_fast" else "slow"
            out["mode"].append(1 if mode == "fast" else 0)
            sw.learn(xn, tn, mode)
        else:
            with torch.no_grad():
                pf, ps = fast.pred(xt), slow.pred(xt)
            e_f = (((pf - tt) ** 2) / var).mean(dim=(1, 2)).numpy(); e_s = (((ps - tt) ** 2) / var).mean(dim=(1, 2)).numpy()
            for act in np.unique(a):
                mf, ms = e_f[a == act].mean(), e_s[a == act].mean()
                if eset[act]:
                    ef[act] = (1 - GATE_A) * ef[act] + GATE_A * mf; es[act] = (1 - GATE_A) * es[act] + GATE_A * ms
                else:
                    ef[act], es[act], eset[act] = mf, ms, True
            out["use_fast"].append(float((eset & (ef < es)).mean()))
            fast.learn(xn, tn); slow.learn(xn, tn)

        if (tick + 1) % METRIC_EVERY == 0:
            out["ticks"].append(tick + 1); out["rule"].append(k)
            out["trig"].append(err(rule_sets[k][0], rule_sets[k][1], rule_act[k]))
            out["gen"].append(err(gen[0], gen[1], gen_act))
            if (tick + 1) % 150 == 0:
                log(f"  {cond} s{seed} t={tick + 1} rule={k} trig={out['trig'][-1]:.3f} gen={out['gen'][-1]:.3f}"
                    + (f" fast_frac(last150)={np.mean(out['mode'][-150:]):.2f} alarms={len(out['alarms'])}" if sw is not None else ""))
    out["member_steps"] = int(total * G_STEPS * (2 if cond == "L6_dual" else 1))
    out["wall_s"] = time.time() - t0
    out["config"] = dict(E=E, TOTAL=total, BATCH=BATCH, G_STEPS=G_STEPS, BS=BS, BUF=BUF, K=K, Z_ALARM=Z_ALARM, WARM=WARM,
                         SURP_LEN=SURP_LEN, SURP_MAX=SURP_MAX, CALM_WIN=CALM_WIN, EPS=EPS, MIN_TRY=MIN_TRY, VAL_WIN=VAL_WIN,
                         GATE_A=GATE_A, schedule=sched[:total // E + 1])
    return out


def gen_actions(balls=4):
    """ccs.v0.eval_sets 里一般动力学评估集的动作编号（按同样的随机数顺序重算）。"""
    rng = np.random.default_rng(9000)
    sample_states(1500, balls, rng)
    a = rng.integers(0, n_actions(balls), 1500)
    a[np.isin(a, [1 + d for d, _ in RULES]) | is_noisy(a, balls)] = 0
    return a
