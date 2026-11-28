"""A 线 A4：信息增益打分（认知分歧 ÷ 偶然方差）滤噪声。规则见 预注册 §2.11 A4。世界、集成、评估沿用 ccs/active2.py（不改）。"""
from __future__ import annotations

import time

import numpy as np
import torch

from ccs.active import N_DIR, H, IMP, n_actions, sample_states, targets
from ccs.active2 import BETA, FIN, FOUT, TRIG_ACTION, Ensemble, evaluate, features, is_noisy, make_eval, step_world


@torch.no_grad()
def predict_mu_var(ens, X, chunk=8192):
    """各成员均值与预测方差 (k, n, balls, FOUT)。"""
    mus, vs = [], []
    for m in ens.models:
        m.eval()
        o = torch.cat([m(X[i:i + chunk], None) for i in range(0, len(X), chunk)])
        mus.append(o[..., :FOUT]); vs.append(o[..., FOUT:].clamp(-10, 6).exp())
    return torch.stack(mus), torch.stack(vs)


def run(strategy, seed, balls=4, n0=250, batch=250, n_max=4000, steps=500, bs=128, k=5,
        checkpoints=(500, 1000, 2000, 4000), n_test=5000, n_ood=2000, n_trig=1000, log=print):
    assert strategy in ("R_nll", "HD", "HD_ig", "HD_or")
    torch.set_num_threads(1)
    t_wall, t_cpu = time.time(), time.process_time()
    rng_act = np.random.default_rng(10_000 + seed)
    rng_train = np.random.default_rng(20_000 + seed)
    A = n_actions(balls)
    noisy_acts = np.arange(1 + (balls - 1) * N_DIR, A)

    test, ood = make_eval(n_test, balls, 8001), make_eval(n_ood, 6, 8002)
    trig = make_eval(n_trig, balls, 8003, action=TRIG_ACTION)
    var = torch.from_numpy(test["t"].reshape(-1, FOUT).var(0)).clamp_min(1e-8)
    for ev in (test, ood, trig):
        ev["xt"], ev["tt"] = torch.from_numpy(ev["x"]), torch.from_numpy(ev["t"])

    ens = Ensemble(k, seed, nll=True)
    X = np.zeros((0, balls, FIN), np.float32); T = np.zeros((0, balls, FOUT), np.float32)
    stats = {"noisy": [], "trig": [], "noop": [], "coll": []}
    ratio_hist, curve, results = [], [], {}
    rnd = 0
    while len(X) < n_max:
        m = n0 if rnd == 0 else batch
        world = np.random.default_rng(30_000 + seed * 1000 + rnd)
        pos, vel, g = sample_states(m, balls, world)
        if rnd == 0 or strategy == "R_nll":
            a = rng_act.integers(0, A, m)
        else:
            cand = np.repeat(np.arange(A)[None], m, 0)
            xs = torch.from_numpy(features(np.repeat(pos, A, 0), np.repeat(vel, A, 0), np.repeat(g, A), cand.reshape(-1)))
            if strategy == "HD_ig":
                mu, v = predict_mu_var(ens, xs)
                epi, alea = mu.var(0), v.mean(0)
                score = (0.5 * torch.log1p(epi / alea)).mean(dim=(1, 2)).reshape(m, A).numpy()
                r = (epi / alea).mean(dim=(1, 2)).reshape(m, A).numpy()
                other = np.setdiff1d(np.arange(A), np.r_[noisy_acts, TRIG_ACTION])
                ratio_hist.append({"noisy": float(r[:, noisy_acts].mean()), "trig": float(r[:, TRIG_ACTION].mean()),
                                   "other": float(r[:, other].mean())})
            else:
                score = (ens.predict_all(xs).var(0) / var).mean(dim=(1, 2)).reshape(m, A).numpy()
                if strategy == "HD_or":
                    score[:, noisy_acts] = -np.inf
            a = score.argmax(1)
        y, coll = step_world(pos, vel, g, a, rng_act)
        xn, tn = features(pos, vel, g, a), targets(pos, vel, y)
        X, T = np.concatenate([X, xn]), np.concatenate([T, tn])
        if rnd > 0:
            stats["noisy"].append(float(is_noisy(a, balls).mean()))
            stats["trig"].append(float((a == TRIG_ACTION).mean()))
            stats["noop"].append(float((a == 0).mean()))
            stats["coll"].append(float((coll > 0).mean()))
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
            "ratio_hist": ratio_hist, "cpu_s": time.process_time() - t_cpu, "wall_s": time.time() - t_wall,
            "config": dict(balls=balls, n0=n0, batch=batch, n_max=n_max, steps=steps, bs=bs, k=k, imp=IMP, n_dir=N_DIR,
                           H=H, trig_action=TRIG_ACTION, beta=BETA)}
