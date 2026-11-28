"""雏形个体 v0.1：快慢双记忆 + DEUP + 永不重启的自我迭代；多个个体批量地活在显卡上。设计与判据见 预注册 §2.17b。

与 v0（ccs/v0.py）的区别：
  · 记忆：快记忆（只学这一批新经历）+ 慢记忆（蓄水池回放），按动作选"最近更准的那个"（L3 通过的设计）；
  · 计算：一个"群体"里的所有个体、所有集成成员的参数叠在一起一次算（ccs/bens.py），在显卡上约为 CPU 逐个成员的 10 倍快；
  · 自我迭代的探针也批量做：所有要提案的个体同时把自己复制成"现行版 / 候选版"，在同样的留出探针世界里活 PT 个 tick；
  · 可调项（白名单，预先批准）：ε、学习率、门控滑动平均速率 gate_a。结构改动接口：STRUCTURAL（需人工批准，暂空）。
世界、关口、回滚、存档 / 继续、control.json 的语义与 v0 相同。
"""
from __future__ import annotations

import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ccs.active import n_actions, sample_states, targets
from ccs.active2 import FIN, FOUT, features, is_noisy
from ccs.bens import BatchedSetTransformer
from ccs.life4 import RULES, step_world
from ccs.v0 import eval_sets, rule_schedule

DEV = torch.device("cpu")
PAUSE_FLAG = None            # 暂停标志（GPU 时由 run_v01_gpu.py 设置）
K, BATCH, BS, BUF, G_STEPS, N_PROBE, W_G = 5, 64, 128, 4000, 20, 4, 20
E, ITER_EVERY, ITER_START, PT, N_PROBE_WORLDS, METRIC_EVERY, CKPT_EVERY, ROLLBACK_WIN = 150, 150, 300, 20, 2, 25, 50, 150
DEFAULT_TUN = {"eps": 0.5, "lr": 1e-3, "gate_a": 0.3}
RANGES = {"eps": (0.1, 0.7), "lr": (3e-4, 3e-3), "gate_a": (0.05, 0.8)}
STRUCTURAL = set()
BETA = 0.5


class AdamK:
    """只用基本运算的 Adam，参数第 0 维是成员，每个成员可以有自己的学习率。"""

    def __init__(self, params, lr_vec, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr = lr_vec
        self.b1, self.b2, self.eps, self.t = betas[0], betas[1], eps, 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            m.mul_(self.b1).add_(g * (1 - self.b1))
            v.mul_(self.b2).add_(g * g * (1 - self.b2))
            p.sub_(self.lr.view(-1, *[1] * (p.dim() - 1)) * (m / c1) / (torch.sqrt(v / c2) + self.eps))


class Net:
    """叠起来的一组集成成员（或误差预测器）+ 各自的优化器状态。"""

    def __init__(self, net, lr_vec):
        self.net = net.to(DEV)
        self.opt = AdamK(self.net.parameters(), lr_vec.to(DEV))

    def gather(self, idx):
        idx_t = torch.tensor(list(idx), dtype=torch.long).to(DEV)
        new = copy.deepcopy(self)
        for p_new, p_src in zip(new.net.parameters(), self.net.parameters()):
            p_new.data = p_src.data[idx_t].clone()
        new.net.k = len(idx)
        new.opt = AdamK(new.net.parameters(), self.opt.lr[idx_t].clone())
        new.opt.t = self.opt.t
        new.opt.m = [m[idx_t].clone() for m in self.opt.m]
        new.opt.v = [v[idx_t].clone() for v in self.opt.v]
        return new

    def to_cpu_state(self):
        return {"params": [p.detach().cpu() for p in self.net.parameters()], "m": [m.cpu() for m in self.opt.m],
                "v": [v.cpu() for v in self.opt.v], "t": self.opt.t, "lr": self.opt.lr.cpu(), "k": self.net.k}

    def load_cpu_state(self, st):
        for p, q in zip(self.net.parameters(), st["params"]):
            p.data = q.to(DEV)
        self.net.k = st["k"]
        self.opt = AdamK(self.net.parameters(), st["lr"].to(DEV))
        self.opt.t, self.opt.m, self.opt.v = st["t"], [m.to(DEV) for m in st["m"]], [v.to(DEV) for v in st["v"]]


class Pop:
    """一个群体：n 个个体，每个个体有慢记忆（K 成员）、快记忆（K 成员）、DEUP 误差预测器（1 个）。"""

    def __init__(self, seeds, tuns, balls=4):
        self.n, self.balls, self.A = len(seeds), balls, n_actions(balls)
        self.seeds, self.tun = list(seeds), [dict(t) for t in tuns]
        lr_mem = torch.tensor([t["lr"] for t in self.tun for _ in range(K)], dtype=torch.float32)
        self.slow = Net(BatchedSetTransformer(self.n * K, FIN, 2 * FOUT, [s * 100 + j for s in seeds for j in range(K)]), lr_mem)
        self.fast = Net(BatchedSetTransformer(self.n * K, FIN, 2 * FOUT, [s * 100 + 50 + j for s in seeds for j in range(K)]), lr_mem.clone())
        self.g = Net(BatchedSetTransformer(self.n, FIN, 1, [s * 100 + 77 for s in seeds], d=32, layers=2), torch.full((self.n,), 1e-3))
        A = self.A
        self.alea_sum, self.alea_n = np.zeros((self.n, A)), np.zeros((self.n, A))
        self.ef, self.es, self.eset = np.zeros((self.n, A)), np.zeros((self.n, A)), np.zeros((self.n, A), bool)
        self.bufX = np.zeros((self.n, BUF, balls, FIN), np.float32); self.bufT = np.zeros((self.n, BUF, balls, FOUT), np.float32)
        self.seen = np.zeros(self.n, int)
        self.win = [[] for _ in range(self.n)]                            # DEUP：最近 W_G 个 tick 的 (x, e)
        self.rng_act = [np.random.default_rng(40_000 + s) for s in seeds]
        self.rng_tr = [np.random.default_rng(50_000 + s) for s in seeds]
        self.rng_buf = [np.random.default_rng(60_000 + s) for s in seeds]
        self.ticks_lived = 0

    # ---------- 复制（探针）与存档 ----------
    def subpop(self, rows, tuns):
        new = copy.copy(self)
        new.n, new.seeds, new.tun = len(rows), [self.seeds[r] for r in rows], [dict(t) for t in tuns]
        mem_idx = [r * K + j for r in rows for j in range(K)]
        new.slow, new.fast, new.g = self.slow.gather(mem_idx), self.fast.gather(mem_idx), self.g.gather(rows)
        lr_mem = torch.tensor([t["lr"] for t in new.tun for _ in range(K)], dtype=torch.float32, device=DEV)
        new.slow.opt.lr, new.fast.opt.lr = lr_mem, lr_mem.clone()
        for a in ("alea_sum", "alea_n", "ef", "es", "eset", "bufX", "bufT", "seen"):
            setattr(new, a, getattr(self, a)[rows].copy())
        new.win = [list(self.win[r]) for r in rows]
        for a in ("rng_act", "rng_tr", "rng_buf"):
            setattr(new, a, [copy.deepcopy(getattr(self, a)[r]) for r in rows])
        return new

    def set_tun(self, i, tun):
        self.tun[i] = dict(tun)
        for net in (self.slow, self.fast):
            net.opt.lr[i * K:(i + 1) * K] = tun["lr"]

    def state(self):
        d = {k: v for k, v in self.__dict__.items() if k not in ("slow", "fast", "g", "win")}
        d["slow"], d["fast"], d["g"] = self.slow.to_cpu_state(), self.fast.to_cpu_state(), self.g.to_cpu_state()
        d["win"] = [[(x.cpu(), e.cpu()) for x, e in w] for w in self.win]
        return d

    def load(self, d):
        for k, v in d.items():
            if k not in ("slow", "fast", "g", "win"):
                setattr(self, k, v)
        self.slow.load_cpu_state(d["slow"]); self.fast.load_cpu_state(d["fast"]); self.g.load_cpu_state(d["g"])
        self.win = [[(x.to(DEV), e.to(DEV)) for x, e in w] for w in d["win"]]

    # ---------- 预测 ----------
    def _mu_var(self, net, X):
        out = net.net(X)                                                  # (n*K, B, N, 2F)
        mu, lv = out[..., :FOUT], out[..., FOUT:].clamp(-10, 6)
        B_ = mu.shape[1]
        mu, var = mu.view(self.n, K, B_, self.balls, FOUT), lv.exp().view(self.n, K, B_, self.balls, FOUT)
        return mu.mean(1), var.mean(1) + mu.var(1)

    @torch.no_grad()
    def predict(self, X, a):
        """X：(B, N, fin) 所有个体共用，或 (n, B, N, fin) 各用各的；a：(n, B) 动作。返回门控后的均值与方差、快慢各自均值。"""
        Xm = X if X.dim() == 3 else X.repeat_interleave(K, 0)
        ms, vs = self._mu_var(self.slow, Xm)
        mf, vf = self._mu_var(self.fast, Xm)
        rows = np.arange(self.n)[:, None]
        uf = torch.from_numpy(self.eset[rows, a] & (self.ef[rows, a] < self.es[rows, a])).to(DEV)[..., None, None]
        return torch.where(uf, mf, ms), torch.where(uf, vf, vs), ms, mf

    # ---------- 活一个 tick ----------
    def step(self, worlds, actives, var):
        n, A, m = self.n, self.A, BATCH - 2 * N_PROBE
        S = [sample_states(m + N_PROBE, self.balls, w) for w in worlds]
        acts = [self.rng_act[i].integers(0, A, m) for i in range(n)]
        if self.ticks_lived > 0:
            cand = np.tile(np.arange(A), m)
            Xc = torch.from_numpy(np.stack([features(np.repeat(p[:m], A, 0), np.repeat(v[:m], A, 0), np.repeat(g[:m], A), cand)
                                            for p, v, g in S])).to(DEV)
            with torch.no_grad():
                sc = F.softplus(self.g.net(Xc).mean(dim=(2, 3))).view(n, m, A).cpu().numpy()
            alea = np.where(self.alea_n > 0, self.alea_sum / np.maximum(self.alea_n, 1), 0.0)
            for i in range(n):
                greedy = self.rng_act[i].random(m) >= self.tun[i]["eps"]
                acts[i][greedy] = (sc[i] - alea[i][None])[greedy].argmax(1)
        xs, ts, aa = [], [], []
        for i in range(n):
            p, v, g = S[i]; a = acts[i]
            y, _ = step_world(p[:m], v[:m], g[:m], a, worlds[i], actives[i])
            pa = (self.ticks_lived * N_PROBE + np.arange(N_PROBE)) % A
            y1, _ = step_world(p[m:], v[m:], g[m:], pa, worlds[i], actives[i])
            y2, _ = step_world(p[m:], v[m:], g[m:], pa, worlds[i], actives[i])
            t1, t2 = targets(p[m:], v[m:], y1), targets(p[m:], v[m:], y2)
            d = 0.5 * (((torch.from_numpy(t1) - torch.from_numpy(t2)) ** 2) / var.cpu()).mean(dim=(1, 2)).numpy()
            np.add.at(self.alea_sum[i], pa, d); np.add.at(self.alea_n[i], pa, 1)
            xp = features(p[m:], v[m:], g[m:], pa)
            xs.append(np.concatenate([features(p[:m], v[:m], g[:m], a), xp, xp]))
            ts.append(np.concatenate([targets(p[:m], v[:m], y), t1, t2]))
            aa.append(np.concatenate([a, pa, pa]))
        X = torch.from_numpy(np.stack(xs)).to(DEV); T = torch.from_numpy(np.stack(ts)).to(DEV); a_all = np.stack(aa)
        # 先预测（门控、意外），再学
        mu, vv, ms, mf = self.predict(X, a_all)
        e = (((mu - T) ** 2) / var).mean(dim=(2, 3))                         # (n, B) 留出误差
        zmax = (((mu - T) ** 2) / vv).mean(dim=(2, 3)).max(1).values.cpu().numpy()
        e_s = (((ms - T) ** 2) / var).mean(dim=(2, 3)).cpu().numpy(); e_f = (((mf - T) ** 2) / var).mean(dim=(2, 3)).cpu().numpy()
        for i in range(n):
            ga = self.tun[i]["gate_a"]
            for act in np.unique(a_all[i]):
                sel = a_all[i] == act
                if self.eset[i, act]:
                    self.ef[i, act] = (1 - ga) * self.ef[i, act] + ga * e_f[i, sel].mean()
                    self.es[i, act] = (1 - ga) * self.es[i, act] + ga * e_s[i, sel].mean()
                else:
                    self.ef[i, act], self.es[i, act], self.eset[i, act] = e_f[i, sel].mean(), e_s[i, sel].mean(), True
            self.win[i].append((X[i], e[i])); self.win[i] = self.win[i][-W_G:]
            for j in range(BATCH):                                         # 慢记忆的蓄水池
                s_ = self.seen[i]
                if s_ < BUF:
                    self.bufX[i, s_], self.bufT[i, s_] = xs[i][j], ts[i][j]
                else:
                    r = self.rng_buf[i].integers(0, s_ + 1)
                    if r < BUF:
                        self.bufX[i, r], self.bufT[i, r] = xs[i][j], ts[i][j]
                self.seen[i] += 1
        # DEUP 误差预测器（每个个体只用自己最近 W_G 个 tick 的留出误差）
        WX = [torch.cat([w[0] for w in self.win[i]]) for i in range(n)]; WE = [torch.cat([w[1] for w in self.win[i]]) for i in range(n)]
        for _ in range(G_STEPS):
            idx = [torch.from_numpy(self.rng_tr[i].integers(0, len(WX[i]), BS)).to(DEV) for i in range(n)]
            xb = torch.stack([WX[i][idx[i]] for i in range(n)]); eb = torch.stack([WE[i][idx[i]] for i in range(n)])
            p_ = F.softplus(self.g.net(xb).mean(dim=(2, 3)))
            loss = ((p_ - eb) ** 2).mean(1).sum()
            self.g.opt.zero_grad(); loss.backward(); self.g.opt.step()
        # 慢记忆（一半新、一半回放）与快记忆（只用这一批）
        for _ in range(G_STEPS):
            xb_s, tb_s, xb_f, tb_f = [], [], [], []
            for i in range(n):
                nb = min(self.seen[i], BUF)
                i1 = self.rng_tr[i].integers(0, BATCH, (K, BS // 2)); i2 = self.rng_tr[i].integers(0, nb, (K, BS // 2))
                xb_s.append(np.concatenate([xs[i][i1], self.bufX[i][i2]], 1)); tb_s.append(np.concatenate([ts[i][i1], self.bufT[i][i2]], 1))
                i3 = self.rng_tr[i].integers(0, BATCH, (K, BS))
                xb_f.append(xs[i][i3]); tb_f.append(ts[i][i3])
            for net, xb, tb in ((self.slow, xb_s, tb_s), (self.fast, xb_f, tb_f)):
                xb = torch.from_numpy(np.concatenate(xb)).to(DEV); tb = torch.from_numpy(np.concatenate(tb)).to(DEV)
                out = net.net(xb)
                mu_, lv_ = out[..., :FOUT], out[..., FOUT:].clamp(-10, 6)
                var_ = lv_.exp()
                loss = ((0.5 * (lv_ + (tb - mu_) ** 2 / var_)) * var_.detach() ** BETA).mean(dim=(1, 2, 3)).sum()
                net.opt.zero_grad(); loss.backward(); net.opt.step()
        self.ticks_lived += 1
        return {"surprise": e.mean(1).cpu().numpy(), "zmax": zmax}

    @torch.no_grad()
    def errs(self, X, T, a_vec, var):
        """所有个体在同一个评估集上的误差 (n,)。"""
        a = np.repeat(a_vec[None], self.n, 0)
        mu, _, _, _ = self.predict(X.to(DEV), a)
        return (((mu - T.to(DEV)) ** 2) / var).mean(dim=(1, 2, 3)).cpu().numpy()


def propose(tun, rng):
    c = dict(tun)
    k = str(rng.choice(["eps", "lr", "gate_a"]))
    if k == "eps":
        c["eps"] = float(np.clip(round(c["eps"] + rng.choice([-0.1, 0.1]), 2), *RANGES["eps"]))
    else:
        c[k] = float(np.clip(c[k] * (1.5 if rng.random() < 0.5 else 1 / 1.5), *RANGES[k]))
    return c, k


GATE = os.environ.get("V01_GATE", "d0")      # d0 = 原关口（默认，行为不变）；dcur = O1b 选出的 D_cur + 2·SE（预注册 §2.17d）
GATE_W, GATE_L = 8, 5


def _gate_dcur(pop, props, t, seeds, scheds, rules, rule_a, gen, gen_a, var, S, event, log):
    """D_cur：个体刚才一直在过的那条规则，8 个探针世界 × 5 tick（后 3 tick 规则误差 + 结束时一般本领）；
    现行 / 候选在同一探针世界里共用世界与个体内部的随机数，各探针世界之间独立；放行 = 2·SE 规则。"""
    meta = [(i, q, w) for i in props for q in range(GATE_W) for w in ("inc", "cand")]
    sp = pop.subpop([i for i, _, _ in meta], [pop.tun[i] if w == "inc" else props[i][0] for i, _, w in meta])
    for a, tag in (("rng_act", 1), ("rng_tr", 2), ("rng_buf", 3)):
        setattr(sp, a, [np.random.default_rng([tag, 17, seeds[i], t, q]) for i, q, _ in meta])
    rule = [scheds[i][(t - 1) // E] for i, _, _ in meta]
    tr = np.zeros(len(meta))
    for pt in range(GATE_L):
        sp.step([np.random.default_rng([17, seeds[i], t, q, pt]) for i, q, _ in meta], [[r] for r in rule], var)
        if pt >= GATE_L // 2:
            for r in set(rule):
                e_r = sp.errs(*rules[r], rule_a[r], var)
                for j in range(len(meta)):
                    if rule[j] == r:
                        tr[j] += e_r[j] / (GATE_L - GATE_L // 2)
    score = tr + sp.errs(*gen, gen_a, var)
    del sp
    S["probe_ticks"] += GATE_L * len(meta)
    for i, (c, k) in props.items():
        si = np.array([score[j] for j, (ii, q, w) in enumerate(meta) if ii == i and w == "inc"])
        sc = np.array([score[j] for j, (ii, q, w) in enumerate(meta) if ii == i and w == "cand"])
        d = (sc - si) / si
        passed = bool(d.mean() < 0 and -d.mean() > 2 * d.std(ddof=1) / np.sqrt(len(d)))
        approved = k not in STRUCTURAL
        event("proposal", who=i, key=k, incumbent=pop.tun[i], candidate=c, score_inc=si.tolist(), score_cand=sc.tolist(),
              rel=float(d.mean()), passed=passed, approved=approved, gate="dcur")
        if passed and approved:
            prev = dict(pop.tun[i]); pop.set_tun(i, c)
            base = float(np.mean([g for _, g in S["gen_hist"][i][-4:]]))
            S["pending"][i] = {"at": t, "until": t + ROLLBACK_WIN, "prev": prev, "base": base}
            event("promote", who=i, new=c, prev=prev); log(f"  t={t} ind{i} PROMOTE {k}: {prev} -> {c}")


def live(seeds, iterate, out_dir, total_ticks, log=print):
    """seeds：每个个体的种子；iterate：每个个体是否自我迭代（布尔列表）。整个群体一起活。"""
    os.makedirs(out_dir, exist_ok=True)
    ck, ev_path, ctl = (os.path.join(out_dir, f) for f in ("state.pt", "events.jsonl", "control.json"))
    gen, rules, var_cpu = eval_sets()
    var = var_cpu.to(DEV)
    rng0 = np.random.default_rng(9000)                                    # 复原 eval_sets 里一般动力学评估集的动作（同种子同顺序）
    sample_states(1500, 4, rng0)
    gen_a = rng0.integers(0, n_actions(4), 1500)
    gen_a[np.isin(gen_a, [1 + d for d, _ in RULES]) | is_noisy(gen_a, 4)] = 0
    rule_a = [np.full(300, 1 + d) for d, _ in RULES]
    scheds = [rule_schedule(s) for s in seeds]
    n = len(seeds)
    pop = Pop(seeds, [DEFAULT_TUN] * n)
    if os.path.exists(ck):
        S = torch.load(ck, weights_only=False)
        pop.load(S.pop("pop"))
        S["resumes"] += 1
        log(f"resume at tick {S['tick']}")
    else:
        S = {"tick": 0, "rng_iter": [np.random.default_rng(90_000 + s) for s in seeds], "pending": [None] * n,
             "gen_hist": [[] for _ in range(n)], "resumes": 0, "probe_ticks": 0}

    def event(kind, **kw):
        with open(ev_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"tick": S["tick"], "kind": kind, **kw}, ensure_ascii=False, default=float) + "\n")

    def save():
        # 2026-11-25：同 ccs/g3.py——存档前检查网络与优化器状态全部有限，否则报错退出（不覆盖干净存档）；每 250 tick 另存一份不覆盖的存档
        from ccs.g3 import _all_finite
        S["pop"] = pop.state()
        bad = [k for k in ("slow", "fast", "g") if S["pop"].get(k) is not None and not _all_finite(S["pop"][k])]
        if bad:
            S.pop("pop"); raise RuntimeError(f"non-finite state in {bad} at tick {S['tick']}; not saved")
        torch.save(S, ck + ".tmp"); os.replace(ck + ".tmp", ck); S.pop("pop")
        if S["tick"] % 250 == 0 and S["tick"] > 0:
            import shutil
            shutil.copyfile(ck, os.path.join(out_dir, f"state_t{S['tick']:04d}.pt"))

    event("birth" if S["tick"] == 0 else "resume", seeds=seeds, iterate=iterate, tun=pop.tun, resumes=S["resumes"])
    while S["tick"] < total_ticks:
        t = S["tick"]
        if os.path.exists(ctl):
            try:
                cmd = json.load(open(ctl, encoding="utf-8"))
            except Exception:
                cmd = {}
            os.replace(ctl, ctl + f".done{t}")
            if cmd.get("set") and (cmd.get("approved") or not (set(cmd["set"]) & STRUCTURAL)):
                for i in cmd.get("who", range(n)):
                    old = dict(pop.tun[i]); pop.set_tun(i, {**old, **cmd["set"]}); event("external_set", who=i, old=old, new=pop.tun[i])
            if cmd.get("stop"):
                save(); event("stop_checkpoint"); log(f"stopped at tick {t}"); return S
        if PAUSE_FLAG and os.path.exists(PAUSE_FLAG):                     # 临时让出显卡：存档后退出释放显存，标志消失后从存档继续
            save(); event("pause_for_game"); log(f"paused (flag) at tick {t}"); S["paused"] = True; return S
        cur = [scheds[i][t // E] for i in range(n)]
        pop.step([np.random.default_rng(700_000_000 + seeds[i] * 1_000_000 + t) for i in range(n)], [[c] for c in cur], var)
        S["tick"] = t = t + 1
        if t % METRIC_EVERY == 0:
            ge = pop.errs(*gen, gen_a, var)
            if not np.all(np.isfinite(ge)):
                raise RuntimeError(f"non-finite metric at tick {t}; not logged, not saved")
            for i in range(n):
                tr = pop.errs(*rules[cur[i]], rule_a[cur[i]], var)[i]
                S["gen_hist"][i].append((t, float(ge[i])))
                event("metric", who=i, gen=float(ge[i]), trig_cur=float(tr), rule=cur[i], epoch=(t - 1) // E, tun=pop.tun[i],
                      fast_share=float((pop.eset[i] & (pop.ef[i] < pop.es[i])).mean()))
            if t % 250 == 0:
                log(f"  t={t} gen={np.round(ge, 3).tolist()}")
        for i in range(n):                                                  # 观察期：变差就回滚
            p = S["pending"][i]
            if p and t >= p["until"]:
                after = float(np.mean([g for tt, g in S["gen_hist"][i] if tt > p["at"]][-4:]))
                if after > 1.10 * p["base"]:
                    bad = dict(pop.tun[i]); pop.set_tun(i, p["prev"]); event("rollback", who=i, reverted_from=bad, to=p["prev"], base=p["base"], after=after)
                else:
                    event("kept", who=i, tun=pop.tun[i], base=p["base"], after=after)
                S["pending"][i] = None
        if t >= ITER_START and t % ITER_EVERY == 0:
            who = [i for i in range(n) if iterate[i] and S["pending"][i] is None]
            props = {}
            for i in who:
                c, k = propose(pop.tun[i], S["rng_iter"][i])
                if c != pop.tun[i]:
                    props[i] = (c, k)
            if props and GATE == "dcur":
                _gate_dcur(pop, props, t, seeds, scheds, rules, rule_a, gen, gen_a, var, S, event, log)
            elif props:
                rows, tuns, meta = [], [], []
                for i, (c, k) in props.items():
                    for q in range(N_PROBE_WORLDS):
                        for which, tn in (("inc", pop.tun[i]), ("cand", c)):
                            rows.append(i); tuns.append(tn); meta.append((i, q, which))
                sp = pop.subpop(rows, tuns)
                news = [(cur[i] + 1 + (1000 * seeds[i] + t + q) % (len(RULES) - 1)) % len(RULES) for i, q, _ in meta]
                tr_err = np.zeros(len(rows))
                for pt in range(PT):
                    sp.step([np.random.default_rng(500_000_000 + seeds[i] * 100_000 + t * 10 + q * 1000 + pt) for i, q, _ in meta],
                            [[r] for r in news], var)
                    if pt >= PT // 2:
                        for r in set(news):
                            e_r = sp.errs(*rules[r], rule_a[r], var)
                            for j in range(len(rows)):
                                if news[j] == r:
                                    tr_err[j] += e_r[j] / (PT - PT // 2)
                score = tr_err + sp.errs(*gen, gen_a, var)
                S["probe_ticks"] += PT * len(rows)
                for i, (c, k) in props.items():
                    si = [score[j] for j, (ii, q, w) in enumerate(meta) if ii == i and w == "inc"]
                    sc = [score[j] for j, (ii, q, w) in enumerate(meta) if ii == i and w == "cand"]
                    passed = all(a < b for a, b in zip(sc, si)) and np.mean(sc) <= 0.95 * np.mean(si)
                    approved = k not in STRUCTURAL
                    event("proposal", who=i, key=k, incumbent=pop.tun[i], candidate=c, score_inc=si, score_cand=sc, passed=bool(passed), approved=approved)
                    if passed and approved:
                        prev = dict(pop.tun[i]); pop.set_tun(i, c)
                        base = float(np.mean([g for _, g in S["gen_hist"][i][-4:]]))
                        S["pending"][i] = {"at": t, "until": t + ROLLBACK_WIN, "prev": prev, "base": base}
                        event("promote", who=i, new=c, prev=prev); log(f"  t={t} ind{i} PROMOTE {k}: {prev} -> {c}")
                del sp
        if t % CKPT_EVERY == 0:
            save()
    save(); event("end")
    return S
