"""A 线 A1：带动作的小球世界 + 主动探索（H7）。规则见 预注册 §2.11。

世界：CCS-0 的盒子与物理。每个样本给一个随机状态，智能体选 33 个动作之一
（不动，或对某球施加大小 IMP、8 个方向之一的冲量），然后模拟 H 帧。
最后一个球是噪声球：对它施加冲量时实际方向随机。
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn

from ccs import env
from ccs.models import SetTransformer

IMP = 3.0
N_DIR = 8
H = env.H
G_RANGE, V_RANGE = (5.0, 10.0), (0.0, 4.0)
FIN, FOUT = 8, H * 4


def n_actions(balls):
    return 1 + balls * N_DIR


def action_impulse(a, balls):
    """a: (n,) 动作编号 → (n, balls, 2) 意图冲量。"""
    imp = np.zeros((len(a), balls, 2))
    k = a > 0
    b, d = (a[k] - 1) // N_DIR, (a[k] - 1) % N_DIR
    ang = d * 2 * math.pi / N_DIR
    imp[np.nonzero(k)[0], b] = IMP * np.stack([np.cos(ang), np.sin(ang)], -1)
    return imp


def sample_states(n, balls, rng):
    pos, vel, g = env.sample_init(n, balls, G_RANGE, V_RANGE, rng)
    return pos, vel, g


def step_world(pos, vel, g, a, rng):
    """执行动作并模拟。噪声球（最后一个）被推时实际方向随机。返回 y (n,H,balls,4)、碰撞次数。"""
    balls = pos.shape[1]
    imp = action_impulse(a, balls)
    noisy = (a > 0) & ((a - 1) // N_DIR == balls - 1)
    if noisy.any():
        ang = rng.uniform(0, 2 * math.pi, noisy.sum())
        imp[noisy, balls - 1] = IMP * np.stack([np.cos(ang), np.sin(ang)], -1)
    y, coll = env.simulate(pos, vel + imp, g, frames=H, collide_balls=True)
    return y, coll


def features(pos, vel, g, a):
    """(n, balls, FIN)：位置/W、速度/5、g/10、意图冲量/5、是否噪声球。"""
    n, balls = pos.shape[:2]
    imp = action_impulse(a, balls)
    noisy = np.zeros((n, balls, 1)); noisy[:, -1] = 1
    x = np.concatenate([pos / env.POS_SCALE, vel / env.VEL_SCALE,
                        np.repeat((g / env.G_SCALE)[:, None, None], balls, 1),
                        imp / env.VEL_SCALE, noisy], -1)
    return x.astype(np.float32)


def targets(pos, vel, y):
    """(n, balls, H*4)：相对当前状态的变化，按尺度归一化。"""
    cur = np.concatenate([pos, vel], -1)[:, None]
    d = (y - cur) / np.array([env.POS_SCALE] * 2 + [env.VEL_SCALE] * 2)
    return d.transpose(0, 2, 1, 3).reshape(y.shape[0], y.shape[2], -1).astype(np.float32)


def make_eval(n, balls, seed):
    rng = np.random.default_rng(seed)
    pos, vel, g = sample_states(n, balls, rng)
    a = rng.integers(0, n_actions(balls), n)
    y, coll = step_world(pos, vel, g, a, rng)
    noisy = (a > 0) & ((a - 1) // N_DIR == balls - 1)
    return dict(x=features(pos, vel, g, a), t=targets(pos, vel, y), coll=coll > 0, noisy=noisy)


class Ensemble:
    def __init__(self, k, seed, lr=1e-3):
        self.models, self.opts = [], []
        for i in range(k):
            torch.manual_seed(seed * 100 + i)
            m = SetTransformer(None, FIN, FOUT, d=64, layers=3)
            self.models.append(m)
            self.opts.append(torch.optim.Adam(m.parameters(), lr=lr))

    def train(self, X, T, steps, bs, rng):
        n = len(X)
        for m, opt in zip(self.models, self.opts):
            m.train()
            for _ in range(steps):
                idx = torch.from_numpy(rng.integers(0, n, min(bs, n)))
                loss = ((m(X[idx], None) - T[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()

    @torch.no_grad()
    def predict_all(self, X, chunk=8192):
        outs = []
        for m in self.models:
            m.eval()
            outs.append(torch.cat([m(X[i:i + chunk], None) for i in range(0, len(X), chunk)]))
        return torch.stack(outs)          # (k, n, balls, FOUT)


class SurpriseNet(nn.Module):
    """预测"样本刚拿到时模型的误差"（log），用于策略 P。"""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed * 100 + 99)
        self.body = SetTransformer(None, FIN, 32, d=64, layers=2)
        self.head = nn.Linear(32, 1)
        self.opt = torch.optim.Adam(self.parameters(), lr=1e-3)

    def forward(self, x):
        return self.head(self.body(x, None).mean(1)).squeeze(-1)

    def fit(self, X, s, steps, bs, rng):
        self.train()
        for _ in range(steps):
            idx = torch.from_numpy(rng.integers(0, len(X), min(bs, len(X))))
            loss = ((self(X[idx]) - s[idx]) ** 2).mean()
            self.opt.zero_grad(); loss.backward(); self.opt.step()


def evaluate(ens, ev, var):
    p = ens.predict_all(ev["xt"]).mean(0)
    t = ev["tt"]
    per = (((p - t) ** 2) / var).mean(dim=(1, 2))          # 每样本 nMSE
    out = {"all": float(per.mean())}
    for k in ("coll", "noisy"):
        m = torch.from_numpy(ev[k])
        out[k] = float(per[m].mean()) if m.any() else None
    out["learnable"] = float(per[~torch.from_numpy(ev["noisy"])].mean())
    return out


def run(strategy, seed, balls=4, n0=250, batch=250, n_max=4000, steps=500, bs=128, k=5,
        checkpoints=(500, 1000, 2000, 4000), n_test=5000, n_ood=2000, log=print):
    torch.set_num_threads(1)
    t_wall, t_cpu = time.time(), time.process_time()
    rng_act = np.random.default_rng(10_000 + seed)       # 策略内部的随机性（随机动作、噪声球方向、训练批次）
    rng_train = np.random.default_rng(20_000 + seed)
    A = n_actions(balls)

    test = make_eval(n_test, balls, 7001)
    ood = make_eval(n_ood, 6, 7002)
    var = torch.from_numpy(test["t"].reshape(-1, FOUT).var(0)).clamp_min(1e-8)
    for ev in (test, ood):
        ev["xt"], ev["tt"] = torch.from_numpy(ev["x"]), torch.from_numpy(ev["t"])

    ens = Ensemble(k, seed)
    sur = SurpriseNet(seed) if strategy == "P" else None
    X = np.zeros((0, balls, FIN), np.float32); T = np.zeros((0, balls, FOUT), np.float32)
    S = np.zeros(0, np.float32)
    stats = {"noisy": [], "noop": [], "coll": []}
    curve, results = [], {}
    rnd = 0
    while len(X) < n_max:
        m = n0 if rnd == 0 else batch
        world = np.random.default_rng(30_000 + seed * 1000 + rnd)   # 同种子下各策略看到相同状态
        pos, vel, g = sample_states(m, balls, world)
        if rnd == 0 or strategy == "R":
            a = rng_act.integers(0, A, m)
        else:
            cand = np.repeat(np.arange(A)[None], m, 0)            # (m, A)
            xs = features(np.repeat(pos, A, 0), np.repeat(vel, A, 0), np.repeat(g, A), cand.reshape(-1))
            xt = torch.from_numpy(xs)
            if strategy == "D":
                pr = ens.predict_all(xt)                          # (k, m*A, balls, FOUT)
                score = (pr.var(0) / var).mean(dim=(1, 2))
            else:
                with torch.no_grad():
                    sur.eval(); score = torch.cat([sur(xt[i:i + 8192]) for i in range(0, len(xt), 8192)])
            score = score.reshape(m, A).numpy()
            a = score.argmax(1)
        y, coll = step_world(pos, vel, g, a, rng_act)
        xn, tn = features(pos, vel, g, a), targets(pos, vel, y)
        with torch.no_grad():                                     # 刚拿到时的惊讶（训练前的误差）
            pn = ens.predict_all(torch.from_numpy(xn)).mean(0)
            s_new = torch.log((((pn - torch.from_numpy(tn)) ** 2) / var).mean(dim=(1, 2)) + 1e-6).numpy()
        X, T, S = np.concatenate([X, xn]), np.concatenate([T, tn]), np.concatenate([S, s_new])
        if rnd > 0:
            stats["noisy"].append(float(((a > 0) & ((a - 1) // N_DIR == balls - 1)).mean()))
            stats["noop"].append(float((a == 0).mean()))
            stats["coll"].append(float((coll > 0).mean()))
        Xt, Tt = torch.from_numpy(X), torch.from_numpy(T)
        ens.train(Xt, Tt, steps, bs, rng_train)
        if sur is not None:
            sur.fit(Xt, torch.from_numpy(S), steps, bs, rng_train)
        rnd += 1
        n = len(X)
        ev = evaluate(ens, test, var)
        curve.append({"n": n, "test": ev["all"]})
        if n in checkpoints:
            results[n] = {"test": ev, "ood_n6": evaluate(ens, ood, var)}
            log(f"  {strategy} s{seed} n={n} test={ev['all']:.4f} learnable={ev['learnable']:.4f} "
                f"coll={ev['coll']:.4f} ood={results[n]['ood_n6']['all']:.4f}")
    return {"strategy": strategy, "seed": seed, "results": results, "curve": curve,
            "acq_stats": stats, "cpu_s": time.process_time() - t_cpu, "wall_s": time.time() - t_wall,
            "config": dict(balls=balls, n0=n0, batch=batch, n_max=n_max, steps=steps, bs=bs, k=k,
                           imp=IMP, n_dir=N_DIR, H=H)}
