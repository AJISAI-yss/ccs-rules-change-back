"""G3：CCS 个体 vs 同等算力的标准 Transformer 学习（预注册 §2.18）。在 v0.1 的批量代码上加条件开关。

条件（每个条件一个群体，8 个种子同进程批量地活，都不自我迭代）：
  CCS           ：双记忆 + DEUP（含重复探针），慢 / 快记忆各 20 步 / tick                     （= v0.1 默认、冻结）
  T_online      ：单一记忆（回放），随机动作，40 步 / tick
  T_online_deup ：单一记忆（回放），DEUP（含重复探针），40 步 / tick
  T_periodic    ：单一记忆，随机动作，数据全部保存，每 PERIOD tick 在全部数据上训练 PERIOD × 40 步
世界、评估集、规则日程同 v0.1；当前规则机关误差每 5 tick 记一次，一般动力学每 25 tick。
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

import ccs.v01 as V
from ccs.active import n_actions, sample_states, targets
from ccs.active2 import FIN, FOUT, features, is_noisy
from ccs.bens import BatchedSetTransformer
from ccs.life4 import RULES, step_world
from ccs.v0 import eval_sets, rule_schedule

CONDS = {
    "CCS": dict(dual=True, curious=True, steps=20, periodic=0),
    "T_online": dict(dual=False, curious=False, steps=40, periodic=0),
    "T_online_deup": dict(dual=False, curious=True, steps=40, periodic=0),
    "T_periodic": dict(dual=False, curious=False, steps=40, periodic=50),
    # 论文补基线（预注册 §2.18e，11-29 写定）：只学眼前；定期重训 + 两次重训之间在线学（每 tick 20 步在线 + 每 50 tick 50×20 步重训，平均 40 步）
    "T_stream": dict(dual=False, curious=False, steps=40, periodic=0, stream=True),
    "T_hybrid": dict(dual=False, curious=False, steps=20, periodic=50, hybrid_online=20),
    "T_derpp": dict(dual=False, curious=False, steps=40, periodic=0, derpp=dict(alpha=0.5)),   # 预注册 §2.18h：DER++（Buzzega 等 2020）移植到回归：回放样本上额外蒸馏存入时的网络输出
    "CCS_slowonly": dict(dual=True, curious=True, steps=20, periodic=0, gate="slow"),   # 预注册 §2.18g 门控消融：训练同 CCS，预测永远用慢记忆
    "CCS_fastonly": dict(dual=True, curious=True, steps=20, periodic=0, gate="fast"),   # 预测永远用快记忆
    "T_online_wide": dict(dual=False, curious=False, steps=40, periodic=0, width=92),   # 预注册 §2.18f：参数量对齐（d = 92 每成员 33.2 万 ≈ CCS 两套 33.9 万）
}
# O4a（预注册 §2.21，2026-11-25 写定）：只改慢记忆的训练日程。consol = 巩固周期（tick），store = 存储容量（满了用蓄水池），
# slow_online = 慢记忆每 tick 在线学几步（其余 steps − slow_online 步攒到巩固时在全部存储上学）。快记忆、好奇心、门控不变。
O4_CONDS = {
    "C_sleep": dict(dual=True, curious=True, steps=20, periodic=0, consol=50, store=192_000, slow_online=0),
    "C_half": dict(dual=True, curious=True, steps=20, periodic=0, consol=50, store=192_000, slow_online=10),
    "C_bounded": dict(dual=True, curious=True, steps=20, periodic=0, consol=50, store=32_000, slow_online=0),
}
# O5a（预注册 §2.21，2026-11-25 写定）：只改慢记忆的训练数据（好奇心选动作、快记忆、门控、算力不变）。
# slow_data = "iw"：重要性加权，w = (1/A) / p(a|s)；"unbiased"：慢记忆只用随机分支的样本与重复探针。eps：覆盖默认的 ε。
O5_CONDS = {
    "C_iw": dict(dual=True, curious=True, steps=20, periodic=0, slow_data="iw"),
    "C_split": dict(dual=True, curious=True, steps=20, periodic=0, slow_data="unbiased"),
    "C_eps75": dict(dual=True, curious=True, steps=20, periodic=0, eps=0.75),
}
# CB（预注册 §2.18d，2026-11-26 写定）：文献基线 CLS-ER（Arani 等 2022）+ 存储对齐。
# CLS-ER：单一工作网络（每 tick 40 步，回放池 BUF，与 CCS 同存储、同梯度步）+ 可塑 / 稳定两份语义记忆（工作网络权重的 EMA，
# 每步分别以概率 rP / rS 更新，θ ← α θ + (1 − α) θ_W）；回放样本上加一致性损失 λ·MSE(工作网络均值, 两份语义记忆中在该样本上误差更小者的均值)；
# 推断（评估、好奇心、门控之外的一切预测）用稳定记忆（原文做法）。好奇心与 CCS 相同（只换记忆机制）。原文没有回归版："更有把握"改为"误差更小"。
_CL = dict(dual=False, curious=True, steps=40, periodic=0)
CB_CONDS = {
    "CLS_ER_a": dict(_CL, clser=dict(rP=0.9, rS=0.1, alpha=0.99, lam=0.01)),
    "CLS_ER_b": dict(_CL, clser=dict(rP=0.9, rS=0.1, alpha=0.99, lam=0.1)),
    "CLS_ER_c": dict(_CL, clser=dict(rP=0.9, rS=0.1, alpha=0.995, lam=0.01)),
    "CLS_ER_d": dict(_CL, clser=dict(rP=0.9, rS=0.1, alpha=0.995, lam=0.1)),
    "C_sleep_32k": dict(dual=True, curious=True, steps=20, periodic=0, consol=50, store=32_000, slow_online=0),
    "C_sleep_4k": dict(dual=True, curious=True, steps=20, periodic=0, consol=50, store=4_000, slow_online=0),
}
if os.environ.get("CB_PICK"):                                          # CB 确认阶段：开发选出的网格点（tools/cb_select.py 写入 results/cb_dev/pick.txt）
    CB_CONDS["CLS_ER"] = CB_CONDS[os.environ["CB_PICK"]]
    CB_CONDS["CLS_ER20"] = dict(CB_CONDS[os.environ["CB_PICK"]], steps=20)
ALL_CONDS = {**CONDS, **O4_CONDS, **O5_CONDS, **CB_CONDS}
TRIG_EVERY, GEN_EVERY, CKPT_EVERY, E = 5, 25, 50, 150
ARCHIVE_EVERY = int(os.environ.get("G3_ARCHIVE_EVERY", "250"))          # 不覆盖的存档（供事后 CPU 抽查），2026-11-24 晚加；CB 用 1000 省硬盘（不影响计算）


def _all_finite(o):
    if torch.is_tensor(o):
        return (not o.is_floating_point()) or bool(torch.isfinite(o).all())
    if isinstance(o, dict):
        return all(_all_finite(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return all(_all_finite(v) for v in o)
    return True
PAUSE_FLAG = None
K, BATCH, BS, BUF, N_PROBE, W_G, G_STEPS = V.K, V.BATCH, V.BS, V.BUF, V.N_PROBE, V.W_G, V.G_STEPS


class _Hold:
    """只做 EMA 的网络（CB 的语义记忆）：有 .net，没有优化器。"""

    def __init__(self, net):
        self.net = net.to(V.DEV)

    def cpu_params(self):
        return [p.detach().cpu() for p in self.net.parameters()]

    def load_params(self, ps):
        for p, q in zip(self.net.parameters(), ps):
            p.data = q.to(V.DEV)


class PopG3(V.Pop):
    def __init__(self, seeds, cfg, balls=4):
        self.cfg = dict(cfg)
        self.n, self.balls, self.A = len(seeds), balls, n_actions(balls)
        self.seeds, self.tun = list(seeds), [dict(V.DEFAULT_TUN) for _ in seeds]
        lr = torch.full((self.n * K,), V.DEFAULT_TUN["lr"])
        dw = int(cfg.get("width", os.environ.get("G3_WIDTH", "64")))    # 缩放检验（预注册 §2.19b）：世界模型宽度；默认 64 不变；§2.18f 的 T_online_wide 在条件里写死 92
        self.slow = V.Net(BatchedSetTransformer(self.n * K, FIN, 2 * FOUT, [s * 100 + j for s in seeds for j in range(K)], d=dw), lr)
        self.fast = V.Net(BatchedSetTransformer(self.n * K, FIN, 2 * FOUT, [s * 100 + 50 + j for s in seeds for j in range(K)], d=dw), lr.clone()) if cfg["dual"] else None
        self.g = V.Net(BatchedSetTransformer(self.n, FIN, 1, [s * 100 + 77 for s in seeds], d=32, layers=2), torch.full((self.n,), 1e-3)) if cfg["curious"] else None
        A = self.A
        self.alea_sum, self.alea_n = np.zeros((self.n, A)), np.zeros((self.n, A))
        self.ef, self.es, self.eset = np.zeros((self.n, A)), np.zeros((self.n, A)), np.zeros((self.n, A), bool)
        cap = 192_000 if cfg["periodic"] else cfg.get("store", BUF)
        self.bufX = np.zeros((self.n, cap, balls, FIN), np.float32); self.bufT = np.zeros((self.n, cap, balls, FOUT), np.float32)
        self.seen = np.zeros(self.n, int)
        if cfg.get("derpp"):                                               # §2.18h：每条回放经历存下"存入时"每个成员的原始输出
            self.bufZ = np.zeros((self.n, cap, K, balls, 2 * FOUT), np.float32)
        if "eps" in cfg:                                                   # O5a：C_eps75
            for t_ in self.tun:
                t_["eps"] = cfg["eps"]
        if cfg.get("slow_data") == "iw":                                   # O5a：回放记忆里每条的重要性权重
            self.bufW = np.ones((self.n, cap), np.float32)
        assert not (cfg.get("slow_data") and (cfg["periodic"] or cfg.get("consol")))
        self.win = [[] for _ in range(self.n)]
        self.rng_act = [np.random.default_rng(40_000 + s) for s in seeds]
        self.rng_tr = [np.random.default_rng(50_000 + s) for s in seeds]
        self.rng_buf = [np.random.default_rng(60_000 + s) for s in seeds]
        self.ticks_lived = 0
        self.member_steps = 0                                              # 算力记账：成员 × 梯度步（批 128）
        if cfg.get("clser"):                                               # CB：两份语义记忆 = 工作网络（self.slow）的拷贝，只做 EMA
            self.plast, self.stab = _Hold(copy.deepcopy(self.slow.net)), _Hold(copy.deepcopy(self.slow.net))
            self.rng_ema = [np.random.default_rng(70_000 + s) for s in seeds]

    def state(self):
        d = {k: v for k, v in self.__dict__.items() if k not in ("slow", "fast", "g", "win", "plast", "stab")}
        if self.cfg.get("clser"):
            d["plast"], d["stab"] = self.plast.cpu_params(), self.stab.cpu_params()
        for k in ("slow", "fast", "g"):
            d[k] = getattr(self, k).to_cpu_state() if getattr(self, k) is not None else None
        d["win"] = [[(x.cpu(), e.cpu()) for x, e in w] for w in self.win]
        if self.cfg["periodic"] or self.cfg.get("consol"):                 # 只存已用的部分
            u = int(min(self.seen.max(), self.bufX.shape[1]))
            d["bufX"], d["bufT"], d["cap"] = self.bufX[:, :u].copy(), self.bufT[:, :u].copy(), self.bufX.shape[1]
        return d

    def load(self, d):
        d = dict(d)
        if "cap" in d:
            u = d["bufX"].shape[1]
            bx = np.zeros((self.n, d["cap"], self.balls, FIN), np.float32); bt = np.zeros((self.n, d["cap"], self.balls, FOUT), np.float32)
            bx[:, :u], bt[:, :u] = d.pop("bufX"), d.pop("bufT"); d.pop("cap")
            d["bufX"], d["bufT"] = bx, bt
        for k, v in d.items():
            if k not in ("slow", "fast", "g", "win", "plast", "stab"):
                setattr(self, k, v)
        if self.cfg.get("clser"):
            self.plast.load_params(d["plast"]); self.stab.load_params(d["stab"])
        for k in ("slow", "fast", "g"):
            if d[k] is not None:
                getattr(self, k).load_cpu_state(d[k])
        self.win = [[(x.to(V.DEV), e.to(V.DEV)) for x, e in w] for w in d["win"]]

    @torch.no_grad()
    def predict(self, X, a):
        Xm = X if X.dim() == 3 else X.repeat_interleave(K, 0)
        ms, vs = self._mu_var(self.stab if self.cfg.get("clser") else self.slow, Xm)
        if self.fast is None:
            return ms, vs, ms, ms
        mf, vf = self._mu_var(self.fast, Xm)
        if self.cfg.get("gate") == "slow":                                 # §2.18g 门控消融
            return ms, vs, ms, mf
        if self.cfg.get("gate") == "fast":
            return mf, vf, ms, mf
        rows = np.arange(self.n)[:, None]
        uf = torch.from_numpy(self.eset[rows, a] & (self.ef[rows, a] < self.es[rows, a])).to(V.DEV)[..., None, None]
        return torch.where(uf, mf, ms), torch.where(uf, vf, vs), ms, mf

    def _train_mem(self, net, xb, tb, wb=None):
        xb = torch.from_numpy(np.concatenate(xb)).to(V.DEV); tb = torch.from_numpy(np.concatenate(tb)).to(V.DEV)
        out = net.net(xb)
        mu_, lv_ = out[..., :FOUT], out[..., FOUT:].clamp(-10, 6)
        var_ = lv_.exp()
        per = (0.5 * (lv_ + (tb - mu_) ** 2 / var_)) * var_.detach() ** V.BETA
        if wb is None:
            loss = per.mean(dim=(1, 2, 3)).sum()
        else:                                                              # O5a C_iw：按样本加权，批内归一化
            w = torch.from_numpy(np.concatenate(wb)).to(V.DEV); w = w / w.mean(1, keepdim=True)
            loss = (per.mean(dim=(2, 3)) * w).mean(1).sum()
        net.opt.zero_grad(); loss.backward(); net.opt.step()
        self.member_steps += 1                                             # 每个成员的梯度步数（批 128）

    def _train_derpp(self, xb, tb, zb, alpha):
        """§2.18h DER++：NLL（新经历 + 回放的标签，相当于 β = 1）+ α × 回放样本上与存入时原始输出的均方差（Buzzega 等 2020 的回归移植）。"""
        xb = torch.from_numpy(np.concatenate(xb)).to(V.DEV); tb = torch.from_numpy(np.concatenate(tb)).to(V.DEV)
        zb = torch.from_numpy(np.concatenate(zb)).to(V.DEV)
        out = self.slow.net(xb)
        mu_, lv_ = out[..., :FOUT], out[..., FOUT:].clamp(-10, 6)
        var_ = lv_.exp()
        nll = ((0.5 * (lv_ + (tb - mu_) ** 2 / var_)) * var_.detach() ** V.BETA).mean(dim=(1, 2, 3)).sum()
        h = xb.shape[1] // 2
        der = ((out[:, h:] - zb) ** 2).mean(dim=(1, 2, 3)).sum()
        loss = nll + alpha * der
        self.slow.opt.zero_grad(); loss.backward(); self.slow.opt.step()
        self.member_steps += 1

    def _train_clser(self, xb, tb, var):
        """CB：工作网络一步（NLL + λ·一致性），然后两份语义记忆按概率做 EMA。批的后一半是回放样本。"""
        cl = self.cfg["clser"]
        xb = torch.from_numpy(np.concatenate(xb)).to(V.DEV); tb = torch.from_numpy(np.concatenate(tb)).to(V.DEV)
        out = self.slow.net(xb)
        mu_, lv_ = out[..., :FOUT], out[..., FOUT:].clamp(-10, 6)
        var_ = lv_.exp()
        nll = ((0.5 * (lv_ + (tb - mu_) ** 2 / var_)) * var_.detach() ** V.BETA).mean(dim=(1, 2, 3)).sum()
        h = xb.shape[1] // 2
        with torch.no_grad():
            mp = self.plast.net(xb[:, h:])[..., :FOUT]; mst = self.stab.net(xb[:, h:])[..., :FOUT]
            ep = (((mp - tb[:, h:]) ** 2) / var).mean(dim=(2, 3)); es_ = (((mst - tb[:, h:]) ** 2) / var).mean(dim=(2, 3))
            tgt = torch.where((ep < es_)[..., None, None], mp, mst)
        cons = (((mu_[:, h:] - tgt) ** 2) / var).mean(dim=(1, 2, 3)).sum()
        loss = nll + cl["lam"] * cons
        self.slow.opt.zero_grad(); loss.backward(); self.slow.opt.step()
        self.member_steps += 1
        self.cl_last = (float(nll.detach()) / xb.shape[0], float(cons.detach()) / xb.shape[0])
        a = cl["alpha"]
        for hold, r in ((self.plast, cl["rP"]), (self.stab, cl["rS"])):
            m = torch.from_numpy(np.repeat([self.rng_ema[i].random() < r for i in range(self.n)], K)).to(V.DEV)
            with torch.no_grad():
                for ph, pw in zip(hold.net.parameters(), self.slow.net.parameters()):
                    mm = m.view(-1, *([1] * (ph.dim() - 1)))
                    ph.copy_(torch.where(mm, a * ph + (1 - a) * pw, ph))

    # ---------- 回放池的两个接口 ----------
    def _buf_store(self, i, x, t, w=None):
        """存一条经历：没满就放在末尾，满了按蓄水池（每条经历被留下的概率相同）随机替换。"""
        s_ = self.seen[i]
        if s_ < self.bufX.shape[1]:                                        # 容量：G3 各条件 = BUF；O4a 的 store
            self.bufX[i, s_], self.bufT[i, s_] = x, t
            if w is not None:
                self.bufW[i, s_] = w
            return s_
        else:
            r = self.rng_buf[i].integers(0, s_ + 1)
            if r < self.bufX.shape[1]:
                self.bufX[i, r], self.bufT[i, r] = x, t
                if w is not None:
                    self.bufW[i, r] = w
                return r
        return None                                                        # §2.18h：返回存入的位置（DER++ 用），其余调用方不用返回值

    def _buf_idx(self, i, shape):
        """抽一批回放的下标（CLS-ER 分支用）：在已存的经历里均匀抽。"""
        return self.rng_tr[i].integers(0, min(self.seen[i], BUF), shape)

    def step(self, worlds, actives, var):
        self._learn(*self._collect(worlds, actives, var), var)

    def _collect(self, worlds, actives, var):
        """与世界交互，得到本 tick 每个个体的 BATCH 条经历。W2（ccs/g3w2.py，成长世界）只重写这一步。"""
        c = self.cfg
        n, A = self.n, self.A
        npb = N_PROBE if c["curious"] else 0
        m = BATCH - 2 * npb
        S = [sample_states(m + npb, self.balls, w) for w in worlds]
        acts = [self.rng_act[i].integers(0, A, m) for i in range(n)]
        sd = c.get("slow_data", "all")
        prob = [np.full(BATCH, 1.0 / A) for _ in range(n)]                 # O5a：每个样本被选中的概率（探针按均匀计）
        unb = [np.ones(BATCH, bool) for _ in range(n)]                     # O5a：随机分支选出的样本与探针 = 无偏
        if c["curious"] and self.ticks_lived > 0:
            cand = np.tile(np.arange(A), m)
            Xc = torch.from_numpy(np.stack([features(np.repeat(p[:m], A, 0), np.repeat(v[:m], A, 0), np.repeat(g[:m], A), cand)
                                            for p, v, g in S])).to(V.DEV)
            with torch.no_grad():
                sc = F.softplus(self.g.net(Xc).mean(dim=(2, 3))).view(n, m, A).cpu().numpy()
            alea = np.where(self.alea_n > 0, self.alea_sum / np.maximum(self.alea_n, 1), 0.0)
            for i in range(n):
                greedy = self.rng_act[i].random(m) >= self.tun[i]["eps"]
                acts[i][greedy] = (sc[i] - alea[i][None])[greedy].argmax(1)
                if sd != "all":
                    am, eps_ = (sc[i] - alea[i][None]).argmax(1), self.tun[i]["eps"]
                    prob[i][:m] = eps_ / A + (1 - eps_) * (acts[i] == am)
                    unb[i][:m] = ~greedy
        wts = [((1.0 / A) / p_).astype(np.float32) for p_ in prob]
        xs, ts, aa = [], [], []
        for i in range(n):
            p, v, g = S[i]; a = acts[i]
            y, _ = step_world(p[:m], v[:m], g[:m], a, worlds[i], actives[i])
            x_i, t_i, a_i = [features(p[:m], v[:m], g[:m], a)], [targets(p[:m], v[:m], y)], [a]
            if npb:
                pa = (self.ticks_lived * npb + np.arange(npb)) % A
                y1, _ = step_world(p[m:], v[m:], g[m:], pa, worlds[i], actives[i])
                y2, _ = step_world(p[m:], v[m:], g[m:], pa, worlds[i], actives[i])
                t1, t2 = targets(p[m:], v[m:], y1), targets(p[m:], v[m:], y2)
                d = 0.5 * (((torch.from_numpy(t1) - torch.from_numpy(t2)) ** 2) / var.cpu()).mean(dim=(1, 2)).numpy()
                np.add.at(self.alea_sum[i], pa, d); np.add.at(self.alea_n[i], pa, 1)
                xp = features(p[m:], v[m:], g[m:], pa)
                x_i += [xp, xp]; t_i += [t1, t2]; a_i += [pa, pa]
            xs.append(np.concatenate(x_i)); ts.append(np.concatenate(t_i)); aa.append(np.concatenate(a_i))
        return xs, ts, aa, wts, unb

    def _learn(self, xs, ts, aa, wts, unb, var):
        c, n, sd = self.cfg, self.n, self.cfg.get("slow_data", "all")
        X = torch.from_numpy(np.stack(xs)).to(V.DEV); T = torch.from_numpy(np.stack(ts)).to(V.DEV); a_all = np.stack(aa)
        mu, vv, ms, mf = self.predict(X, a_all)
        e = (((mu - T) ** 2) / var).mean(dim=(2, 3))
        if c.get("derpp"):
            with torch.no_grad():
                Z = self.slow.net(X.repeat_interleave(K, 0)).view(n, K, *X.shape[1:3], 2 * FOUT).cpu().numpy()
        if c["dual"]:
            e_s = (((ms - T) ** 2) / var).mean(dim=(2, 3)).cpu().numpy(); e_f = (((mf - T) ** 2) / var).mean(dim=(2, 3)).cpu().numpy()
        for i in range(n):
            if c["dual"]:
                ga = self.tun[i]["gate_a"]
                for act in np.unique(a_all[i]):
                    sel = a_all[i] == act
                    if self.eset[i, act]:
                        self.ef[i, act] = (1 - ga) * self.ef[i, act] + ga * e_f[i, sel].mean()
                        self.es[i, act] = (1 - ga) * self.es[i, act] + ga * e_s[i, sel].mean()
                    else:
                        self.ef[i, act], self.es[i, act], self.eset[i, act] = e_f[i, sel].mean(), e_s[i, sel].mean(), True
            if c["curious"]:
                self.win[i].append((X[i], e[i])); self.win[i] = self.win[i][-W_G:]
            for j in (np.flatnonzero(unb[i]) if sd == "unbiased" else range(BATCH)):   # O5a C_split：回放只存无偏样本
                s_ = self.seen[i]
                if c["periodic"]:
                    self.bufX[i, s_], self.bufT[i, s_] = xs[i][j], ts[i][j]
                else:
                    pos = self._buf_store(i, xs[i][j], ts[i][j], wts[i][j] if sd == "iw" else None)
                    if c.get("derpp") and pos is not None:
                        self.bufZ[i, pos] = Z[i, :, j]
                self.seen[i] += 1
        if c["curious"]:
            WX = [torch.cat([w[0] for w in self.win[i]]) for i in range(n)]; WE = [torch.cat([w[1] for w in self.win[i]]) for i in range(n)]
            for _ in range(G_STEPS):
                idx = [torch.from_numpy(self.rng_tr[i].integers(0, len(WX[i]), BS)).to(V.DEV) for i in range(n)]
                xb = torch.stack([WX[i][idx[i]] for i in range(n)]); eb = torch.stack([WE[i][idx[i]] for i in range(n)])
                p_ = F.softplus(self.g.net(xb).mean(dim=(2, 3)))
                loss = ((p_ - eb) ** 2).mean(1).sum()
                self.g.opt.zero_grad(); loss.backward(); self.g.opt.step()
        if c["periodic"]:                                                  # 标准的定期重训：每 PERIOD tick 在全部数据上训练
            for _ in range(c.get("hybrid_online", 0)):                    # T_hybrid：两次重训之间也在线学（一半新经历、一半全部存储）
                xb, tb = [], []
                for i in range(n):
                    i1 = self.rng_tr[i].integers(0, BATCH, (K, BS // 2)); i2 = self.rng_tr[i].integers(0, self.seen[i], (K, BS // 2))
                    xb.append(np.concatenate([xs[i][i1], self.bufX[i][i2]], 1)); tb.append(np.concatenate([ts[i][i1], self.bufT[i][i2]], 1))
                self._train_mem(self.slow, xb, tb)
            if (self.ticks_lived + 1) % c["periodic"] == 0:
                for _ in range(c["periodic"] * c["steps"]):
                    xb, tb = [], []
                    for i in range(n):
                        ii = self.rng_tr[i].integers(0, self.seen[i], (K, BS))
                        xb.append(self.bufX[i][ii]); tb.append(self.bufT[i][ii])
                    self._train_mem(self.slow, xb, tb)
        elif c.get("clser"):                                               # CB：CLS-ER
            for _ in range(c["steps"]):
                xb_s, tb_s = [], []
                for i in range(n):
                    i1 = self.rng_tr[i].integers(0, BATCH, (K, BS // 2)); i2 = self._buf_idx(i, (K, BS // 2))
                    xb_s.append(np.concatenate([xs[i][i1], self.bufX[i][i2]], 1)); tb_s.append(np.concatenate([ts[i][i1], self.bufT[i][i2]], 1))
                self._train_clser(xb_s, tb_s, var)
        elif c.get("consol"):                                              # O4a：快记忆在线；慢记忆少量在线 + 定期在存储上巩固
            cap = self.bufX.shape[1]
            for _ in range(c["steps"]):
                xb_f, tb_f = [], []
                for i in range(n):
                    i3 = self.rng_tr[i].integers(0, BATCH, (K, BS))
                    xb_f.append(xs[i][i3]); tb_f.append(ts[i][i3])
                self._train_mem(self.fast, xb_f, tb_f)
            for _ in range(c["slow_online"]):
                xb_s, tb_s = [], []
                for i in range(n):
                    nb = min(self.seen[i], cap)
                    i1 = self.rng_tr[i].integers(0, BATCH, (K, BS // 2)); i2 = self.rng_tr[i].integers(0, nb, (K, BS // 2))
                    xb_s.append(np.concatenate([xs[i][i1], self.bufX[i][i2]], 1)); tb_s.append(np.concatenate([ts[i][i1], self.bufT[i][i2]], 1))
                self._train_mem(self.slow, xb_s, tb_s)
            if (self.ticks_lived + 1) % c["consol"] == 0:
                for _ in range(c["consol"] * (c["steps"] - c["slow_online"])):
                    xb, tb = [], []
                    for i in range(n):
                        ii = self.rng_tr[i].integers(0, min(self.seen[i], cap), (K, BS))
                        xb.append(self.bufX[i][ii]); tb.append(self.bufT[i][ii])
                    self._train_mem(self.slow, xb, tb)
        elif c.get("stream"):                                              # T_stream：只学眼前（只用本 tick 的新经历）
            for _ in range(c["steps"]):
                xb, tb = [], []
                for i in range(n):
                    i1 = self.rng_tr[i].integers(0, BATCH, (K, BS))
                    xb.append(xs[i][i1]); tb.append(ts[i][i1])
                self._train_mem(self.slow, xb, tb)
        else:
            for _ in range(c["steps"]):
                xb_s, tb_s, xb_f, tb_f, wb_s, i2s = [], [], [], [], [], []
                for i in range(n):
                    nb = min(self.seen[i], BUF)
                    if sd == "unbiased":                                   # O5a C_split：慢记忆的"当前"一半也只取无偏样本
                        ui = np.flatnonzero(unb[i])
                        i1 = ui[self.rng_tr[i].integers(0, len(ui), (K, BS // 2))]; i2 = self.rng_tr[i].integers(0, nb, (K, BS // 2))
                    else:
                        i1 = self.rng_tr[i].integers(0, BATCH, (K, BS // 2)); i2 = self.rng_tr[i].integers(0, nb, (K, BS // 2))
                    xb_s.append(np.concatenate([xs[i][i1], self.bufX[i][i2]], 1)); tb_s.append(np.concatenate([ts[i][i1], self.bufT[i][i2]], 1)); i2s.append(i2)
                    if sd == "iw":
                        wb_s.append(np.concatenate([wts[i][i1], self.bufW[i][i2]], 1))
                    if c["dual"]:
                        i3 = self.rng_tr[i].integers(0, BATCH, (K, BS))
                        xb_f.append(xs[i][i3]); tb_f.append(ts[i][i3])
                if c.get("derpp"):                                        # §2.18h DER++：回放那一半再加 α × 与存入时输出的均方差
                    zb = [self.bufZ[i][i2s[i], np.arange(K)[:, None]] for i in range(n)]
                    self._train_derpp(xb_s, tb_s, zb, c["derpp"]["alpha"])
                else:
                    self._train_mem(self.slow, xb_s, tb_s, wb_s if sd == "iw" else None)
                if c["dual"]:
                    self._train_mem(self.fast, xb_f, tb_f)
        self.ticks_lived += 1


def live(cond, seeds, out_dir, total_ticks, log=print):
    os.makedirs(out_dir, exist_ok=True)
    ck, ev_path = os.path.join(out_dir, "state.pt"), os.path.join(out_dir, "events.jsonl")
    gen, rules, var_cpu = eval_sets()
    var = var_cpu.to(V.DEV)
    rng0 = np.random.default_rng(9000); sample_states(1500, 4, rng0)
    gen_a = rng0.integers(0, n_actions(4), 1500)
    gen_a[np.isin(gen_a, [1 + d for d, _ in RULES]) | is_noisy(gen_a, 4)] = 0
    rule_a = [np.full(300, 1 + d) for d, _ in RULES]
    scheds = [rule_schedule(s) for s in seeds]
    n = len(seeds)
    pop = PopG3(seeds, ALL_CONDS[cond])
    if os.path.exists(ck):
        S = torch.load(ck, weights_only=False); pop.load(S.pop("pop")); S["resumes"] += 1
        log(f"{cond} resume at tick {S['tick']}")
    else:
        S = {"tick": 0, "resumes": 0}

    def event(kind, **kw):
        with open(ev_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"tick": S["tick"], "kind": kind, **kw}, default=float) + "\n")

    def save():
        # 2026-11-24 晚：显卡驱动出错后 T_online / T_periodic 的权重整体变 NaN，又被存档覆盖了干净的存档。
        # 现在：① 存档前检查网络与优化器状态全部有限，否则报错退出（父进程从上一份干净存档重来）；
        # ② 每 ARCHIVE_EVERY tick 另存一份不覆盖的存档，事后可在 CPU 上抽段重放、核对显卡算得对不对。
        S["pop"] = pop.state()
        bad = [k for k in ("slow", "fast", "g") if S["pop"][k] is not None and not _all_finite(S["pop"][k])]
        if bad:
            S.pop("pop"); raise RuntimeError(f"non-finite state in {bad} at tick {S['tick']}; not saved")
        torch.save(S, ck + ".tmp"); os.replace(ck + ".tmp", ck); S.pop("pop")
        if S["tick"] % ARCHIVE_EVERY == 0:
            shutil.copyfile(ck, os.path.join(out_dir, f"state_t{S['tick']:04d}.pt"))

    event("birth" if S["tick"] == 0 else "resume", cond=cond, seeds=seeds, cfg=ALL_CONDS[cond])
    t0 = time.time()
    while S["tick"] < total_ticks:
        t = S["tick"]
        if PAUSE_FLAG and os.path.exists(PAUSE_FLAG):
            save(); event("pause_for_game"); S["paused"] = True; return S
        cur = [scheds[i][t // E] for i in range(n)]
        pop.step([np.random.default_rng(700_000_000 + seeds[i] * 1_000_000 + t) for i in range(n)], [[c_] for c_ in cur], var)
        S["tick"] = t = t + 1
        if t % TRIG_EVERY == 0:
            tr = np.zeros(n)
            for r in set(cur):
                er = pop.errs(*rules[r], rule_a[r], var)
                for i in range(n):
                    if cur[i] == r:
                        tr[i] = er[i]
            rec = {"trig": tr.tolist(), "rule": cur, "member_steps": pop.member_steps}
            if t % GEN_EVERY == 0:
                rec["gen"] = pop.errs(*gen, gen_a, var).tolist()
            if not (np.all(np.isfinite(rec["trig"])) and np.all(np.isfinite(rec.get("gen", 0.0)))):
                raise RuntimeError(f"non-finite metric at tick {t}; not logged, not saved")
            event("metric", **rec)
            if t % 250 == 0:
                log(f"  {cond} t={t} trig={np.round(tr, 3).tolist()} {(time.time() - t0) / 250:.1f}s/tick"); t0 = time.time()
        if t % CKPT_EVERY == 0:
            save()
    save(); event("end")
    return S
