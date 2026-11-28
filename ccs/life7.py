"""L7：内循环——先质疑、再假设、再验证、最后才改观点（不是上来就改权重）。规则见 预注册 §2.16 L7。

一生同 v0 / G3 / L6（六条规则、每 150 tick 换、40% 回到见过的，给定状态，随机动作为主），共 3,150 tick：
第 0–19 段按 v0 的日程，第 20 段换成一条**从没见过的规则类型**（推机关球方向 7 → 重力 × 3；训练中的倍数只有 −1、0、2），
检验 H4 的"留出的变化类型"。

学习者都用同一个"带观点输入"的世界模型：β-NLL 集合 Transformer 集成（K = 5），每个球的输入后面接一个 8 维的
**观点向量**（"我认为现在世界是哪种情形"）。观点库 E 里每一行是一种情形；回放池里每条经历都记着当时采用的观点。
  L7_replay  ：观点永远是第 0 行，每 tick 照常学 20 步（一半新经历、一半回放）——"上来就改权重"。同一网络、同一初始化。
  L7_hyp     ：内循环。平时同 L7_replay（用当前观点学）。
     ① 质疑：新经历上"自信地错"报警（同 L5 / L6，阈值 30，tick 30 以前不报）→ 进入质疑期；这期间的新经历先放进
        "待定区"，**不拿来改主模型的权重**（主模型这期间不学）。
     ② 假设：候选 = 观点库里其他每一种情形（"回到了以前见过的某种情形"）+ "维持现状" + "新情形"。
        "维持现状"与"新情形"各由一个临时草稿模型代表，都从主模型复制，每 tick 各学 10 步，学的数据也完全相同
        （一半待定区、一半全部旧经历）；唯一的区别是待定区的经历归在当前观点下（维持现状）还是归在一个新观点下
        （新情形）——一个原因能不能同时解释新旧经历。（2026-11-24 两次校准后改：第一版"维持现状"不学习，第二版两个
        草稿学待定区的比例不同，都让"新情形"仅因多学了最近的数据而胜出。）
     ③ 验证：从质疑后的下一 tick 起，每个候选**先预测、再看答案**（预测时没用过这批数据），累计负对数似然。
        主动验证：质疑期内一半的状态选"最能区分当前最好的两个候选"的动作（两者预测差 ÷ 两者偶然方差最大），另一半随机。
     ④ 改观点：验证 ≥ 3 tick 后，最好的候选比第二好的累计负对数似然低 ≥ LR_THR → 采用；最多 20 tick，到时采用最好的。
        采用"维持现状"或"新情形" → 主模型直接换成获胜草稿的权重与观点库（"新情形"同时让观点库多一行）；
        采用旧情形 → 换回那一行，丢掉草稿。
        待定区的经历这时才以采用的观点存入回放池，主模型从此才学它们。
  L7_passive ：同 L7_hyp，但质疑期也全用随机动作（去掉主动验证）。
  L7_noverify：同 L7_hyp，但报警那一刻就用这一批数据当场比较（草稿模型刚在这批数据上学过）并立刻采用——"不验证就下结论"。
  L7_dual    ：参照（不进主判定）：L3 的快慢双记忆，无观点输入，2 倍算力。
每 tick 的梯度步数（主模型 + 草稿）L7_replay / hyp / passive / noverify 都是 20 × 5 个成员；L7_dual 是 40。
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch

from ccs import env
from ccs.active import H, IMP, action_impulse, n_actions, sample_states, targets
from ccs.active2 import BETA, FIN, FOUT, features, is_noisy
from ccs.life1 import BATCH, BS, BUF, G_STEPS, K
from ccs.life3 import GATE_A, Mem
from ccs.life4 import RULES
from ccs.life6 import gen_actions
from ccs.models import SetTransformer
from ccs.v0 import eval_sets, rule_schedule

RULES7 = list(RULES) + [(7, 3.0)]                 # 第 6 条：留出的规则类型（方向 7、重力 × 3）
HELD = 6
E, N_EP = 150, 21
TOTAL = E * N_EP
CD, MAXC = 8, 64
Z_ALARM, WARM = 30.0, 30
V_MIN, T_MAX, LR_THR = 3, 20, 1874.7          # LR_THR 由开跑前校准按事先写定的规则得出（预注册 §2.16 L7，第三次校准）
METRIC_EVERY, GEN_EVERY = 5, 10
CONDS = ("L7_replay", "L7_hyp", "L7_passive", "L7_noverify", "L7_dual")


def step7(pos, vel, g, a, rng, active):
    balls = pos.shape[1]
    imp = action_impulse(a, balls)
    noisy = is_noisy(a, balls)
    if noisy.any():
        ang = rng.uniform(0, 2 * np.pi, noisy.sum())
        imp[noisy, balls - 1] = IMP * np.stack([np.cos(ang), np.sin(ang)], -1)
    mult = np.ones(len(a))
    for k in active:
        d, c = RULES7[k]
        mult[a == 1 + d] = c
    return env.simulate(pos, vel + imp, g * mult, frames=H, collide_balls=True)


def rule_set7(k, balls=4, n=300):
    rng = np.random.default_rng(9100 + k)
    pos, vel, g = sample_states(n, balls, rng)
    a = np.full(n, 1 + RULES7[k][0])
    y, _ = step7(pos, vel, g, a, rng, [k])
    return torch.from_numpy(features(pos, vel, g, a)), torch.from_numpy(targets(pos, vel, y))


def schedule7(seed):
    return rule_schedule(seed)[:N_EP - 1] + [HELD]


class CtxNet:
    """K 个集合 Transformer（输入 = 球特征 + 观点向量）+ 观点库 E。"""

    def __init__(self, seed, balls):
        self.models, self.opts = [], []
        for i in range(K):
            torch.manual_seed(seed * 100 + i)
            m = SetTransformer(None, FIN + CD, 2 * FOUT, d=64, layers=3)
            self.models.append(m); self.opts.append(torch.optim.Adam(m.parameters(), lr=1e-3))
        self.E = torch.zeros(MAXC, CD, requires_grad=True)
        self.optE = torch.optim.Adam([self.E], lr=1e-2)

    @staticmethod
    def inp(X, c):
        return torch.cat([X, c[:, None, :].expand(-1, X.shape[1], -1)], -1)

    def mu_var(self, X, c, models=None):
        mus, vs = [], []
        with torch.no_grad():
            for m in (models or self.models):
                m.eval()
                o = m(self.inp(X, c), None)
                mus.append(o[..., :FOUT]); vs.append(o[..., FOUT:].clamp(-10, 6).exp())
        return torch.stack(mus), torch.stack(vs)


def loss_fn(o, t):
    mu, lv = o[..., :FOUT], o[..., FOUT:].clamp(-10, 6)
    var = lv.exp()
    return (0.5 * (lv + (t - mu) ** 2 / var) * var.detach() ** BETA).mean()


def nll(mu, var, T):
    m = mu.mean(0); v = var.mean(0) + mu.var(0) + 1e-6
    return (0.5 * (torch.log(2 * math.pi * v) + (T - m) ** 2 / v)).mean(dim=(1, 2))


class Agent:
    """校准后第三版（2026-11-24）：两个草稿完全对称——都从主模型复制、都学"一半待定区 + 一半全部旧经历"、步数相同；
    唯一的区别是待定区的经历归在当前观点下（"维持现状"），还是归在一个新观点下（"新情形"）。
    采用"维持现状"或"新情形"时，主模型直接换成获胜草稿的权重与观点库（验证过的观点成为主观点）；召回旧观点时丢掉草稿。"""

    def __init__(self, cond, seed, balls):
        self.cond, self.balls, self.A = cond, balls, n_actions(balls)
        self.net = CtxNet(seed, balls)
        self.n_ctx, self.cur = 1, 0
        self.bufX = np.zeros((BUF, balls, FIN), np.float32); self.bufT = np.zeros((BUF, balls, FOUT), np.float32)
        self.bufC = np.zeros(BUF, int); self.seen = 0
        self.rng_tr = np.random.default_rng(50_000 + seed); self.rng_buf = np.random.default_rng(60_000 + seed)
        self.rng_ctx = np.random.default_rng(80_000 + seed)
        self.doubt = False; self.Q = []; self.S = {}; self.nver = 0; self.t0 = 0
        self.drafts = {}                        # "stay" / "new" -> {"models", "opts", "E", "optE", "qlab"}
        self.member_steps = 0
        self.events = []

    # —— 预测 ——
    def pred_lib(self, X, j):
        return self.net.mu_var(X, self.net.E[j].detach().expand(len(X), CD))

    def pred_cur(self, X):
        return self.pred_lib(X, self.cur)

    def pred_h(self, X, h):
        if h in ("stay", "new"):
            d = self.drafts[h]
            return self.net.mu_var(X, d["E"][d["qlab"]].detach().expand(len(X), CD), d["models"])
        return self.pred_lib(X, h)

    def cands(self):
        return [j for j in range(self.n_ctx) if j != self.cur] + ["stay", "new"]

    # —— 学习 ——
    def _steps(self, models, opts, E, optE, n, xq, tq, qlab):
        """每步一半来自 xq（标为 qlab），一半来自回放池（各自的观点）；xq 为 None 时只回放。"""
        nb = min(self.seen, BUF)
        if nb == 0 and xq is None:
            return
        for _ in range(n):
            if xq is not None and nb > 0:
                i1 = self.rng_tr.integers(0, len(xq), BS // 2); i2 = self.rng_tr.integers(0, nb, BS // 2)
                xb = np.concatenate([xq[i1], self.bufX[i2]]); tb = np.concatenate([tq[i1], self.bufT[i2]])
                cb = np.concatenate([np.full(BS // 2, qlab), self.bufC[i2]])
            elif xq is not None:
                i1 = self.rng_tr.integers(0, len(xq), BS); xb, tb, cb = xq[i1], tq[i1], np.full(BS, qlab)
            else:
                i2 = self.rng_tr.integers(0, nb, BS); xb, tb, cb = self.bufX[i2], self.bufT[i2], self.bufC[i2]
            xb, tb = torch.from_numpy(xb), torch.from_numpy(tb)
            optE.zero_grad()
            for m, opt in zip(models, opts):
                m.train()
                o = m(CtxNet.inp(xb, E[torch.from_numpy(cb)]), None)
                opt.zero_grad(); loss_fn(o, tb).backward(); opt.step()
            optE.step()
            self.member_steps += 1

    def _main_steps(self, n, xn=None, tn=None):
        self._steps(self.net.models, self.net.opts, self.net.E, self.net.optE, n, xn, tn, self.cur)

    def _make_draft(self, new):
        ms = copy.deepcopy(self.net.models)
        opts = [torch.optim.Adam(m.parameters(), lr=1e-3) for m in ms]
        for o, o0 in zip(opts, self.net.opts):
            o.load_state_dict(o0.state_dict())
        E = self.net.E.detach().clone()
        qlab = self.cur
        if new and self.n_ctx < MAXC:
            qlab = self.n_ctx
            E[qlab] = E[self.cur] + 0.5 * torch.from_numpy(self.rng_ctx.standard_normal(CD).astype(np.float32))
        E.requires_grad_(True)
        return {"models": ms, "opts": opts, "E": E, "optE": torch.optim.Adam([E], lr=1e-2), "qlab": qlab}

    def _draft_steps(self, h, n, QX, QT):
        d = self.drafts[h]
        self._steps(d["models"], d["opts"], d["E"], d["optE"], n, QX, QT, d["qlab"])

    def _store(self, xn, tn, ctx):
        for i in range(len(xn)):
            if self.seen < BUF:
                j = self.seen
            else:
                j = self.rng_buf.integers(0, self.seen + 1)
                if j >= BUF:
                    self.seen += 1; continue
            self.bufX[j], self.bufT[j], self.bufC[j] = xn[i], tn[i], ctx
            self.seen += 1

    # —— 选动作 ——
    def act(self, pos, vel, g, rng_act):
        a = rng_act.integers(0, self.A, BATCH)
        if self.cond == "L7_hyp" and self.doubt and self.nver >= 1 and len(self.S) >= 2:
            h1, h2 = sorted(self.S, key=lambda h: self.S[h])[:2]
            half = BATCH // 2
            cand = np.tile(np.arange(self.A), half)
            X = torch.from_numpy(features(np.repeat(pos[:half], self.A, 0), np.repeat(vel[:half], self.A, 0), np.repeat(g[:half], self.A), cand))
            m1, v1 = self.pred_h(X, h1); m2, v2 = self.pred_h(X, h2)
            sc = (((m1.mean(0) - m2.mean(0)) ** 2) / (v1.mean(0) + v2.mean(0) + 1e-6)).mean(dim=(1, 2)).view(half, self.A)
            a[:half] = sc.argmax(1).numpy()
        return a

    # —— 一个 tick ——
    def observe(self, xn, tn, tick, rule):
        X, T = torch.from_numpy(xn), torch.from_numpy(tn)
        mu, v = self.pred_cur(X)
        pm = mu.mean(0)
        z = float((((pm - T) ** 2) / (v.mean(0) + mu.var(0))).mean(dim=(1, 2)).max())
        alarm = tick >= WARM and z > Z_ALARM
        if self.cond == "L7_replay":
            self._store(xn, tn, 0); self._main_steps(G_STEPS, xn, tn)
            return z, alarm
        if not self.doubt and alarm:
            self.doubt, self.Q, self.S, self.nver, self.t0 = True, [], {}, 0, tick
            self.drafts = {"stay": self._make_draft(False), "new": self._make_draft(True)}
            self.events.append({"kind": "doubt", "tick": tick, "rule": rule, "cur": self.cur})
            if self.cond == "L7_noverify":                               # 不验证：当场用这批数据比较并采用
                self._draft_steps("stay", G_STEPS // 2, xn, tn); self._draft_steps("new", G_STEPS // 2, xn, tn)
                sc = {h: float(nll(*self.pred_h(X, h), T).sum()) for h in self.cands()}
                self.Q = [(xn, tn)]
                self._adopt(min(sc, key=sc.get), tick, rule, sc)
                return z, alarm
        if self.doubt:
            if tick > self.t0:                                           # 先预测、再看答案
                for h in self.cands():
                    self.S[h] = self.S.get(h, 0.0) + float(nll(*self.pred_h(X, h), T).sum())
                self.nver += 1
            self.Q.append((xn, tn))
            QX = np.concatenate([q[0] for q in self.Q]); QT = np.concatenate([q[1] for q in self.Q])
            self._draft_steps("stay", G_STEPS // 2, QX, QT)              # 两个草稿各 10 步，主模型不学
            self._draft_steps("new", G_STEPS // 2, QX, QT)
            if self.nver >= 1:
                order = sorted(self.S, key=self.S.get)
                self.events.append({"kind": "verify", "tick": tick, "rule": rule, "n_ver": self.nver, "best": order[0],
                                    "second": order[1], "margin": float(self.S[order[1]] - self.S[order[0]])})
            if self.nver >= V_MIN:
                order = sorted(self.S, key=self.S.get)
                if self.S[order[1]] - self.S[order[0]] >= LR_THR or self.nver >= T_MAX:
                    self._adopt(order[0], tick, rule, dict(self.S))
            return z, alarm
        self._store(xn, tn, self.cur)
        self._main_steps(G_STEPS, xn, tn)
        return z, alarm

    def _adopt(self, h, tick, rule, scores):
        prev = self.cur
        if h in ("stay", "new"):                                         # 主模型换成获胜草稿（权重 + 观点库）
            d = self.drafts[h]
            for m, md in zip(self.net.models, d["models"]):
                m.load_state_dict(md.state_dict())
            for o, od in zip(self.net.opts, d["opts"]):
                o.load_state_dict(od.state_dict())
            with torch.no_grad():
                self.net.E.copy_(d["E"])
            if h == "new" and d["qlab"] != self.cur:
                self.cur = d["qlab"]; self.n_ctx += 1; kind = "new"
            else:
                kind = "stay"
        else:
            self.cur = int(h); kind = "recall"
        for xq, tq in self.Q:
            self._store(xq, tq, self.cur)
        order = sorted(scores, key=scores.get)
        self.events.append({"kind": "adopt", "tick": tick, "rule": rule, "what": kind, "ctx": self.cur, "prev": prev,
                            "n_ver": self.nver, "n_ctx": self.n_ctx,
                            "margin": float(scores[order[1]] - scores[order[0]]) if len(order) > 1 else None})
        self.doubt, self.Q, self.S, self.drafts = False, [], {}, {}


def run(cond, seed, balls=4, total=TOTAL, log=print, lr_thr=None):
    """lr_thr 只给开跑前的校准用（种子 99、100，不进入判定）。"""
    global LR_THR
    if lr_thr is not None:
        LR_THR = lr_thr
    assert cond in CONDS
    torch.set_num_threads(1)
    t0 = time.time()
    A = n_actions(balls)
    sched = schedule7(seed)
    gen, _, var = eval_sets(balls)
    gen_act = gen_actions(balls)
    rsets = [rule_set7(k, balls) for k in range(len(RULES7))]
    rule_act = [np.full(300, 1 + d) for d, _ in RULES7]
    rng_act = np.random.default_rng(40_000 + seed)
    if cond == "L7_dual":
        fast, slow = Mem(seed, balls, False, G_STEPS, 1), Mem(seed, balls, True, G_STEPS, 2)
        ef, es, eset = np.zeros(A), np.zeros(A), np.zeros(A, bool)
        ag = None
    else:
        ag = Agent(cond, seed, balls)

    def predict(X, a):
        if ag is not None:
            return ag.pred_cur(X)[0].mean(0)
        with torch.no_grad():
            pf, ps = fast.pred(X), slow.pred(X)
        uf = torch.from_numpy(eset[a] & (ef[a] < es[a]))[:, None, None]
        return torch.where(uf, pf, ps)

    def err(X, T, a):
        return float((((predict(X, a) - T) ** 2) / var).mean())

    out = {"cond": cond, "seed": seed, "ticks": [], "rule": [], "trig": [], "gen_ticks": [], "gen": [], "cur": [], "doubt": [],
           "z": [], "alarms": []}
    for tick in range(total):
        k = sched[tick // E]
        world = np.random.default_rng(80_000_000 + seed * 100_000 + tick)     # 与 L6 相同的经历流（第 0–19 段）
        pos, vel, g = sample_states(BATCH, balls, world)
        a = ag.act(pos, vel, g, rng_act) if ag is not None else rng_act.integers(0, A, BATCH)
        y, _ = step7(pos, vel, g, a, world, [k])
        xn, tn = features(pos, vel, g, a), targets(pos, vel, y)
        if ag is not None:
            z, alarm = ag.observe(xn, tn, tick, k)
            out["z"].append(z)
            if alarm:
                out["alarms"].append(tick)
        else:
            xt, tt = torch.from_numpy(xn), torch.from_numpy(tn)
            with torch.no_grad():
                pf, ps = fast.pred(xt), slow.pred(xt)
            e_f = (((pf - tt) ** 2) / var).mean(dim=(1, 2)).numpy(); e_s = (((ps - tt) ** 2) / var).mean(dim=(1, 2)).numpy()
            for act in np.unique(a):
                mf, ms = e_f[a == act].mean(), e_s[a == act].mean()
                if eset[act]:
                    ef[act] = (1 - GATE_A) * ef[act] + GATE_A * mf; es[act] = (1 - GATE_A) * es[act] + GATE_A * ms
                else:
                    ef[act], es[act], eset[act] = mf, ms, True
            fast.learn(xn, tn); slow.learn(xn, tn)
        if (tick + 1) % METRIC_EVERY == 0:
            out["ticks"].append(tick + 1); out["rule"].append(k)
            out["trig"].append(err(rsets[k][0], rsets[k][1], rule_act[k]))
            out["cur"].append(ag.cur if ag is not None else -1); out["doubt"].append(bool(ag.doubt) if ag is not None else False)
            if (tick + 1) % GEN_EVERY == 0:
                out["gen_ticks"].append(tick + 1); out["gen"].append(err(gen[0], gen[1], gen_act))
            if (tick + 1) % E == 0:
                log(f"  {cond} s{seed} t={tick + 1} rule={k} trig={out['trig'][-1]:.3f} gen={out['gen'][-1]:.3f}"
                    + (f" n_ctx={ag.n_ctx} cur={ag.cur} adopts={sum(e['kind'] == 'adopt' for e in ag.events)}" if ag is not None else ""))
    out["member_steps"] = ag.member_steps if ag is not None else total * 2 * G_STEPS
    out["events"] = ag.events if ag is not None else []
    out["n_ctx"] = ag.n_ctx if ag is not None else None
    out["wall_s"] = time.time() - t0
    out["config"] = dict(E=E, N_EP=N_EP, TOTAL=total, CD=CD, MAXC=MAXC, Z_ALARM=Z_ALARM, WARM=WARM, V_MIN=V_MIN, T_MAX=T_MAX,
                         LR_THR=LR_THR, RULES7=RULES7, schedule=sched, BATCH=BATCH,
                         G_STEPS=G_STEPS, BS=BS, BUF=BUF, K=K)
    return out
