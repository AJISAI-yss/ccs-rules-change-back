"""A 线 A2：稀疏机关世界 + 不被噪声吸走的好奇心（学习进展 LP、异方差分歧 HD）。规则见 预注册 §2.11 A2。

世界同 A1（ccs/active.py），另加机关：第 1 个球是机关球，向正上方推它时这 10 帧内重力反向（所有球）。
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch

from ccs import env
from ccs.active import IMP, N_DIR, H, action_impulse, n_actions, sample_states, targets
from ccs.models import SetTransformer

FIN, FOUT = 9, H * 4
TRIG_DIR = 2                       # 方向编号：2 × 45° = 90°，正上方
TRIG_ACTION = 1 + 0 * N_DIR + TRIG_DIR
LP_ALPHA, LP_MIX, BETA = 0.3, 0.5, 0.5


def is_noisy(a, balls):
    return (a > 0) & ((a - 1) // N_DIR == balls - 1)


def step_world(pos, vel, g, a, rng):
    balls = pos.shape[1]
    imp = action_impulse(a, balls)
    noisy = is_noisy(a, balls)
    if noisy.any():
        ang = rng.uniform(0, 2 * math.pi, noisy.sum())
        imp[noisy, balls - 1] = IMP * np.stack([np.cos(ang), np.sin(ang)], -1)
    g_eff = np.where(a == TRIG_ACTION, -g, g)
    return env.simulate(pos, vel + imp, g_eff, frames=H, collide_balls=True)


def features(pos, vel, g, a):
    """(n, balls, 9)：位置/W、速度/5、g/10、意图冲量/5、是否噪声球、是否机关球。"""
    n, balls = pos.shape[:2]
    imp = action_impulse(a, balls)
    flags = np.zeros((n, balls, 2)); flags[:, -1, 0] = 1; flags[:, 0, 1] = 1
    x = np.concatenate([pos / env.POS_SCALE, vel / env.VEL_SCALE,
                        np.repeat((g / env.G_SCALE)[:, None, None], balls, 1), imp / env.VEL_SCALE, flags], -1)
    return x.astype(np.float32)


def make_eval(n, balls, seed, action=None):
    rng = np.random.default_rng(seed)
    pos, vel, g = sample_states(n, balls, rng)
    a = rng.integers(0, n_actions(balls), n) if action is None else np.full(n, action)
    y, coll = step_world(pos, vel, g, a, rng)
    return dict(x=features(pos, vel, g, a), t=targets(pos, vel, y), coll=coll > 0, noisy=is_noisy(a, balls),
                trig=a == TRIG_ACTION)


class Ensemble:
    """nll=False：MSE 训练（同 A1）；nll=True：输出均值与 log 方差，β-NLL 训练。"""

    def __init__(self, k, seed, nll=False, lr=1e-3):
        self.nll, self.models, self.opts = nll, [], []
        for i in range(k):
            torch.manual_seed(seed * 100 + i)
            m = SetTransformer(None, FIN, FOUT * (2 if nll else 1), d=64, layers=3)
            self.models.append(m)
            self.opts.append(torch.optim.Adam(m.parameters(), lr=lr))

    def _loss(self, out, t):
        if not self.nll:
            return ((out - t) ** 2).mean()
        mu, lv = out[..., :FOUT], out[..., FOUT:].clamp(-10, 6)
        var = lv.exp()
        nll = 0.5 * (lv + (t - mu) ** 2 / var)
        return (nll * var.detach() ** BETA).mean()

    def train(self, X, T, steps, bs, rng):
        n = len(X)
        for m, opt in zip(self.models, self.opts):
            m.train()
            for _ in range(steps):
                idx = torch.from_numpy(rng.integers(0, n, min(bs, n)))
                loss = self._loss(m(X[idx], None), T[idx])
                opt.zero_grad(); loss.backward(); opt.step()

    @torch.no_grad()
    def predict_all(self, X, chunk=8192):
        """返回各成员的均值预测 (k, n, balls, FOUT)。"""
        outs = []
        for m in self.models:
            m.eval()
            outs.append(torch.cat([m(X[i:i + chunk], None)[..., :FOUT] for i in range(0, len(X), chunk)]))
        return torch.stack(outs)

    def snapshot(self):
        return [copy.deepcopy(m.state_dict()) for m in self.models]

    @torch.no_grad()
    def predict_with(self, states, X):
        outs = []
        for m, sd in zip(self.models, states):
            cur = copy.deepcopy(m.state_dict()); m.load_state_dict(sd); m.eval()
            outs.append(m(X, None)[..., :FOUT]); m.load_state_dict(cur)
        return torch.stack(outs)


def evaluate(ens, ev, var):
    p = ens.predict_all(ev["xt"]).mean(0)
    per = (((p - ev["tt"]) ** 2) / var).mean(dim=(1, 2))
    out = {"all": float(per.mean())}
    for k in ("coll", "noisy", "trig"):
        m = torch.from_numpy(ev[k])
        out[k] = float(per[m].mean()) if m.any() else None
    out["learnable"] = float(per[~torch.from_numpy(ev["noisy"])].mean())
    return out


def run(strategy, seed, balls=4, n0=250, batch=250, n_max=4000, steps=500, bs=128, k=5,
        checkpoints=(500, 1000, 2000, 4000), n_test=5000, n_ood=2000, n_trig=1000, log=print):
    torch.set_num_threads(1)
    t_wall, t_cpu = time.time(), time.process_time()
    rng_act = np.random.default_rng(10_000 + seed)
    rng_train = np.random.default_rng(20_000 + seed)
    A = n_actions(balls)

    test, ood = make_eval(n_test, balls, 8001), make_eval(n_ood, 6, 8002)
    trig = make_eval(n_trig, balls, 8003, action=TRIG_ACTION)
    var = torch.from_numpy(test["t"].reshape(-1, FOUT).var(0)).clamp_min(1e-8)
    for ev in (test, ood, trig):
        ev["xt"], ev["tt"] = torch.from_numpy(ev["x"]), torch.from_numpy(ev["t"])

    ens = Ensemble(k, seed, nll=strategy in ("R_nll", "HD"))
    prev = ens.snapshot() if strategy == "LP" else None     # 上一轮训练前的集成（LP 用）
    lp = np.zeros(A)
    X = np.zeros((0, balls, FIN), np.float32); T = np.zeros((0, balls, FOUT), np.float32)
    stats = {"noisy": [], "trig": [], "noop": [], "coll": []}
    lp_hist, curve, results = [], [], {}
    rnd = 0
    while len(X) < n_max:
        m = n0 if rnd == 0 else batch
        world = np.random.default_rng(30_000 + seed * 1000 + rnd)    # 同种子下各策略看到相同状态
        pos, vel, g = sample_states(m, balls, world)
        if rnd == 0 or strategy in ("R", "R_nll"):
            a = rng_act.integers(0, A, m)
        elif strategy == "LP":
            pp = np.maximum(lp, 0)
            p = (1 - LP_MIX) / A + LP_MIX * (pp / pp.sum() if pp.sum() > 0 else np.full(A, 1 / A))
            a = rng_act.choice(A, m, p=p / p.sum())
        else:                                                         # D / HD：集成均值的分歧
            cand = np.repeat(np.arange(A)[None], m, 0)
            xs = features(np.repeat(pos, A, 0), np.repeat(vel, A, 0), np.repeat(g, A), cand.reshape(-1))
            pr = ens.predict_all(torch.from_numpy(xs))
            a = (pr.var(0) / var).mean(dim=(1, 2)).reshape(m, A).numpy().argmax(1)
        y, coll = step_world(pos, vel, g, a, rng_act)
        xn, tn = features(pos, vel, g, a), targets(pos, vel, y)
        if strategy == "LP" and rnd > 0:                              # 新数据在上一轮与当前模型下的 log 误差之差
            xt, tt = torch.from_numpy(xn), torch.from_numpy(tn)
            e_cur = (((ens.predict_all(xt).mean(0) - tt) ** 2) / var).mean(dim=(1, 2))
            e_prev = (((ens.predict_with(prev, xt).mean(0) - tt) ** 2) / var).mean(dim=(1, 2))
            d = (torch.log(e_prev + 1e-6) - torch.log(e_cur + 1e-6)).numpy()
            for act in np.unique(a):
                lp[act] = (1 - LP_ALPHA) * lp[act] + LP_ALPHA * d[a == act].mean()
            lp_hist.append({"noisy": float(lp[1 + (balls - 1) * N_DIR:].mean()), "trig": float(lp[TRIG_ACTION]),
                            "other": float(np.delete(lp, [TRIG_ACTION] + list(range(1 + (balls - 1) * N_DIR, A))).mean())})
        X, T = np.concatenate([X, xn]), np.concatenate([T, tn])
        if rnd > 0:
            stats["noisy"].append(float(is_noisy(a, balls).mean()))
            stats["trig"].append(float((a == TRIG_ACTION).mean()))
            stats["noop"].append(float((a == 0).mean()))
            stats["coll"].append(float((coll > 0).mean()))
        if strategy == "LP":
            prev = ens.snapshot()
        ens.train(torch.from_numpy(X), torch.from_numpy(T), steps, bs, rng_train)
        rnd += 1
        n = len(X)
        ev = evaluate(ens, test, var)
        curve.append({"n": n, "test": ev["all"]})
        if n in checkpoints:
            results[n] = {"test": ev, "trig_test": evaluate(ens, trig, var), "ood_n6": evaluate(ens, ood, var)}
            log(f"  {strategy} s{seed} n={n} test={ev['all']:.4f} trig={results[n]['trig_test']['all']:.4f} "
                f"learnable={ev['learnable']:.4f} ood={results[n]['ood_n6']['all']:.4f}")
    return {"strategy": strategy, "seed": seed, "results": results, "curve": curve, "acq_stats": stats,
            "lp_hist": lp_hist, "cpu_s": time.process_time() - t_cpu, "wall_s": time.time() - t_wall,
            "config": dict(balls=balls, n0=n0, batch=batch, n_max=n_max, steps=steps, bs=bs, k=k, imp=IMP,
                           n_dir=N_DIR, H=H, trig_action=TRIG_ACTION, lp_alpha=LP_ALPHA, lp_mix=LP_MIX, beta=BETA)}
