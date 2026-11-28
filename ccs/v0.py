"""雏形个体 v0：一个永不重启、能在活着时自我迭代的学习者。设计与判据见 预注册 §2.17。

一生：给定状态的机关世界（ccs/life4 的六条规则：机关球朝某方向推 → 这 10 帧重力乘以系数），每 E 个 tick 换一次
当前生效的规则（有时回到以前见过的规则），无限延续。
个体：β-NLL 集成世界模型 + DEUP 好奇心（L2 / L2e 的默认：ε = 0.5）+ 蓄水池回放 + 可选的"自信地错就集中投入"
算力分配（L5 的设计，作为可调项 burst）。
自我迭代（不重启）：每 ITER_EVERY 个 tick 提出一个候选改动（在白名单范围内改一个可调项），
把本体复制两份（现行版 / 候选版），在同一组留出的"探针世界"里各活 PT 个 tick（探针世界里会出现一条与当前不同的规则），
比较学新规则的误差与一般本领。候选在全部探针中都更好、且平均好 ≥ 5% → 通过关口（白名单内的参数改动预先批准；
结构改动需要人工批准文件）→ 替换，旧版本成为回滚点。替换后 ROLLBACK_WIN 个 tick 内一般本领变差超过 10% → 自动退回。
关口逻辑与 formal/Guardrail.lean 中证明的状态机一致：版本只能经"留出检验通过 ∧ 批准"改变，每次改变都留回滚点。
连续性：每 CKPT_EVERY 个 tick 原子化存档；进程中断后从存档继续（暂停不是重置）。外部可以通过 control.json 下指令
（存档后停止 / 设置可调项），无需重启。
"""
from __future__ import annotations

import copy
import json
import os
import time

import numpy as np
import torch

from ccs.active import n_actions, sample_states, targets
from ccs.active2 import FIN, FOUT, Ensemble, features, is_noisy
from ccs.active4 import predict_mu_var
from ccs.life1 import BATCH, BS, BUF, K
from ccs.life2 import ErrPred
from ccs.life4 import RULES, step_world

E, ITER_EVERY, PT, N_PROBE_WORLDS, METRIC_EVERY, CKPT_EVERY, ROLLBACK_WIN = 150, 150, 20, 2, 25, 50, 150
ITER_START = 300
DEFAULT_TUN = {"eps": 0.5, "lr": 1e-3, "burst": False, "z_alarm": 30.0}
RANGES = {"eps": (0.1, 0.7), "lr": (3e-4, 3e-3), "z_alarm": (10.0, 80.0)}
STRUCTURAL = set()            # 结构改动（换模块）需要人工批准；v0.0 暂无，接口留着
N_PROBE, G_STEPS, CALM, BURST, BURST_LEN, BANK_MAX = 4, 20, 14, 60, 10, 1200


def rule_schedule(seed, n=400):
    rng = np.random.default_rng(123_000 + seed)
    seq, seen = [int(rng.integers(len(RULES)))], set()
    seen.add(seq[0])
    for _ in range(n - 1):
        if seen and rng.random() < 0.4:
            r = int(rng.choice(sorted(seen)))
        else:
            r = int(rng.integers(len(RULES)))
        if r == seq[-1]:
            r = (r + 1 + int(rng.integers(len(RULES) - 1))) % len(RULES)
        seq.append(r); seen.add(r)
    return seq


def eval_sets(balls=4):
    rng = np.random.default_rng(9000)
    pos, vel, g = sample_states(1500, balls, rng)
    a = rng.integers(0, n_actions(balls), 1500)
    a[np.isin(a, [1 + d for d, _ in RULES]) | is_noisy(a, balls)] = 0
    y, _ = step_world(pos, vel, g, a, rng, [])
    gen = (torch.from_numpy(features(pos, vel, g, a)), torch.from_numpy(targets(pos, vel, y)))
    rules = []
    for k, (d, _) in enumerate(RULES):
        r2 = np.random.default_rng(9100 + k)
        p2, v2, g2 = sample_states(300, balls, r2)
        a2 = np.full(300, 1 + d)
        y2, _ = step_world(p2, v2, g2, a2, r2, [k])
        rules.append((torch.from_numpy(features(p2, v2, g2, a2)), torch.from_numpy(targets(p2, v2, y2))))
    var = gen[1].reshape(-1, FOUT).var(0).clamp_min(1e-8)
    return gen, rules, var


class Agent:
    def __init__(self, seed, tun, balls=4):
        self.balls, self.A = balls, n_actions(balls)
        self.ens = Ensemble(K, seed, nll=True)
        self.gp = ErrPred(seed, balls)
        self.alea_sum, self.alea_n = np.zeros(self.A), np.zeros(self.A)
        self.bufX = np.zeros((BUF, balls, FIN), np.float32); self.bufT = np.zeros((BUF, balls, FOUT), np.float32)
        self.seen, self.bank, self.burst_left, self.ticks_lived = 0, 0, 0, 0
        self.rng_act = np.random.default_rng(40_000 + seed); self.rng_tr = np.random.default_rng(50_000 + seed)
        self.rng_buf = np.random.default_rng(60_000 + seed); self.rng_g = np.random.default_rng(80_000 + seed)
        self.tun = {}
        self.set_tun(tun)

    def set_tun(self, tun):
        self.tun = dict(tun)
        for o in self.ens.opts:
            for pg in o.param_groups:
                pg["lr"] = self.tun["lr"]

    def step(self, world, active, var):
        """活一个 tick：选动作（含重复探针）→ 世界反馈 → 先预测记意外 → 学。返回这一 tick 的统计。"""
        m = BATCH - 2 * N_PROBE
        pos, vel, g = sample_states(m + N_PROBE, self.balls, world)
        a = self.rng_act.integers(0, self.A, m)
        if self.ticks_lived > 0:
            cand = np.tile(np.arange(self.A), m)
            xs = torch.from_numpy(features(np.repeat(pos[:m], self.A, 0), np.repeat(vel[:m], self.A, 0), np.repeat(g[:m], self.A), cand))
            alea = np.where(self.alea_n > 0, self.alea_sum / np.maximum(self.alea_n, 1), 0.0)
            sc = self.gp(xs).reshape(m, self.A).numpy() - alea[None]
            greedy = self.rng_act.random(m) >= self.tun["eps"]
            a[greedy] = sc[greedy].argmax(1)
        y, _ = step_world(pos[:m], vel[:m], g[:m], a, world, active)
        xn, tn = features(pos[:m], vel[:m], g[:m], a), targets(pos[:m], vel[:m], y)
        pa = (self.ticks_lived * N_PROBE + np.arange(N_PROBE)) % self.A
        pp, pv_, pg = pos[m:], vel[m:], g[m:]
        y1, _ = step_world(pp, pv_, pg, pa, world, active); y2, _ = step_world(pp, pv_, pg, pa, world, active)
        t1, t2 = targets(pp, pv_, y1), targets(pp, pv_, y2)
        d = 0.5 * (((torch.from_numpy(t1) - torch.from_numpy(t2)) ** 2) / var).mean(dim=(1, 2)).numpy()
        np.add.at(self.alea_sum, pa, d); np.add.at(self.alea_n, pa, 1)
        xp = features(pp, pv_, pg, pa)
        xn, tn = np.concatenate([xn, xp, xp]), np.concatenate([tn, t1, t2])
        xt, tt = torch.from_numpy(xn), torch.from_numpy(tn)
        mu, v = predict_mu_var(self.ens, xt)
        mm = mu.mean(0)
        e_s = (((mm - tt) ** 2) / var).mean(dim=(1, 2))
        zmax = float((((mm - tt) ** 2) / (v.mean(0) + mu.var(0))).mean(dim=(1, 2)).max())
        self.gp.add(xt, e_s); self.gp.train(self.rng_g)
        for i in range(len(xn)):
            if self.seen < BUF:
                self.bufX[self.seen], self.bufT[self.seen] = xn[i], tn[i]
            else:
                j = self.rng_buf.integers(0, self.seen + 1)
                if j < BUF:
                    self.bufX[j], self.bufT[j] = xn[i], tn[i]
            self.seen += 1
        if self.tun["burst"]:
            if self.ticks_lived >= 30 and zmax > self.tun["z_alarm"]:
                self.burst_left = BURST_LEN
            self.bank += G_STEPS
            steps = min(BURST if self.burst_left > 0 else CALM, self.bank)
            self.burst_left = max(0, self.burst_left - 1); self.bank -= steps
            if self.bank > BANK_MAX:
                steps += self.bank - BANK_MAX; self.bank = BANK_MAX
        else:
            steps = G_STEPS
        nb, nn_ = min(self.seen, BUF), len(xn)
        for mdl, opt in zip(self.ens.models, self.ens.opts):
            mdl.train()
            for _ in range(steps):
                i1 = torch.from_numpy(self.rng_tr.integers(0, nn_, BS // 2)); i2 = self.rng_tr.integers(0, nb, BS // 2)
                xb = torch.cat([xt[i1], torch.from_numpy(self.bufX[i2])]); tb = torch.cat([tt[i1], torch.from_numpy(self.bufT[i2])])
                loss = self.ens._loss(mdl(xb, None), tb)
                opt.zero_grad(); loss.backward(); opt.step()
        self.ticks_lived += 1
        return {"surprise": float(e_s.mean()), "zmax": zmax, "steps": steps}

    def err(self, X, T, var):
        return float((((self.ens.predict_all(X).mean(0) - T) ** 2) / var).mean())


def probe_score(agent, tun, probe_seed, cur_rule, gen, rules, var):
    """复制本体，按 tun 在留出的探针世界里活 PT 个 tick（出现一条与当前不同的规则），返回误差（越低越好）。"""
    a = copy.deepcopy(agent)
    a.set_tun(tun)
    new = (cur_rule + 1 + probe_seed % (len(RULES) - 1)) % len(RULES)
    tr = []
    for t in range(PT):
        a.step(np.random.default_rng(500_000_000 + probe_seed * 1000 + t), [new], var)
        if t >= PT // 2:
            tr.append(a.err(*rules[new], var))
    return float(np.mean(tr)) + a.err(*gen, var)


def propose(tun, rng):
    c = dict(tun)
    keys = ["eps", "lr", "burst"] + (["z_alarm"] if tun["burst"] else [])   # 集中投入关着时，报警阈值不起作用，不提
    k = rng.choice(keys)
    if k == "eps":
        c["eps"] = float(np.clip(round(c["eps"] + rng.choice([-0.1, 0.1]), 2), *RANGES["eps"]))
    elif k == "lr":
        c["lr"] = float(np.clip(c["lr"] * (1.5 if rng.random() < 0.5 else 1 / 1.5), *RANGES["lr"]))
    elif k == "burst":
        c["burst"] = not c["burst"]
    else:
        c["z_alarm"] = float(np.clip(c["z_alarm"] * (1.5 if rng.random() < 0.5 else 1 / 1.5), *RANGES["z_alarm"]))
    return c, str(k)


def live(seed, out_dir, total_ticks, self_iter=True, log=print):
    os.makedirs(out_dir, exist_ok=True)
    ck, ev_path, ctl = os.path.join(out_dir, "state.pt"), os.path.join(out_dir, "events.jsonl"), os.path.join(out_dir, "control.json")
    gen, rules, var = eval_sets()
    sched = rule_schedule(seed)
    if os.path.exists(ck):
        S = torch.load(ck, weights_only=False)
        log(f"resume s{seed} at tick {S['tick']}")
        S["resumes"] += 1
    else:
        S = {"tick": 0, "agent": Agent(seed, DEFAULT_TUN), "history": [], "rng_iter": np.random.default_rng(90_000 + seed),
             "pending": None, "resumes": 0, "gen_hist": [], "compute": {"life_ticks": 0, "probe_ticks": 0}}

    def event(kind, **kw):
        with open(ev_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"tick": S["tick"], "kind": kind, **kw}, ensure_ascii=False) + "\n")

    def save():
        torch.save(S, ck + ".tmp"); os.replace(ck + ".tmp", ck)

    if S["tick"] == 0:
        event("birth", tun=DEFAULT_TUN, self_iter=self_iter)
    elif S["resumes"]:
        event("resume", resumes=S["resumes"])
    while S["tick"] < total_ticks:
        t = S["tick"]
        if os.path.exists(ctl):                                           # 外部指令：不重启地调整
            try:
                cmd = json.load(open(ctl, encoding="utf-8"))
            except Exception:
                cmd = {}
            os.replace(ctl, ctl + f".done{t}")
            if cmd.get("set") and (cmd.get("approved") or not (set(cmd["set"]) & STRUCTURAL)):
                old = dict(S["agent"].tun); S["history"].append(old)
                S["agent"].set_tun({**old, **cmd["set"]}); event("external_set", old=old, new=S["agent"].tun)
            if cmd.get("stop"):
                save(); event("stop_checkpoint"); log(f"s{seed} stopped at tick {t} (checkpointed)")
                return S
        rule = sched[t // E]
        st = S["agent"].step(np.random.default_rng(700_000_000 + seed * 1_000_000 + t), [rule], var)
        S["compute"]["life_ticks"] += 1
        S["tick"] = t = t + 1
        if t % METRIC_EVERY == 0:
            g_ = S["agent"].err(*gen, var); tr = S["agent"].err(*rules[rule], var)
            S["gen_hist"].append((t, g_))
            event("metric", gen=g_, trig_cur=tr, rule=rule, epoch=(t - 1) // E, tun=S["agent"].tun, **st)
            if t % 250 == 0:
                log(f"  s{seed} t={t} rule={rule} gen={g_:.3f} trig={tr:.3f} tun={S['agent'].tun}")
        p = S["pending"]                                                  # 替换后的观察期：变差就自动回滚
        if p and t >= p["until"]:
            after = np.mean([g for tt_, g in S["gen_hist"] if tt_ > p["at"]][-4:])
            if after > 1.10 * p["base"]:
                bad = dict(S["agent"].tun); S["agent"].set_tun(p["prev"]); S["history"].append(bad)
                event("rollback", reverted_from=bad, to=p["prev"], base=p["base"], after=float(after))
            else:
                event("kept", tun=S["agent"].tun, base=p["base"], after=float(after))
            S["pending"] = None
        if self_iter and t >= ITER_START and t % ITER_EVERY == 0 and S["pending"] is None:
            inc = dict(S["agent"].tun)
            cand, key = propose(inc, S["rng_iter"])
            if cand != inc:
                ps = [1000 * seed + t + i for i in range(N_PROBE_WORLDS)]
                si = [probe_score(S["agent"], inc, q, rule, gen, rules, var) for q in ps]
                sc = [probe_score(S["agent"], cand, q, rule, gen, rules, var) for q in ps]
                S["compute"]["probe_ticks"] += 2 * N_PROBE_WORLDS * PT
                passed = all(c < i for c, i in zip(sc, si)) and np.mean(sc) <= 0.95 * np.mean(si)
                approved = key not in STRUCTURAL
                event("proposal", key=key, incumbent=inc, candidate=cand, score_inc=si, score_cand=sc, passed=bool(passed), approved=approved)
                if passed and approved:                                   # 关口：通过留出检验 ∧ 批准 → 替换，旧版成回滚点
                    S["history"].append(inc); S["agent"].set_tun(cand)
                    base = np.mean([g for _, g in S["gen_hist"][-4:]])
                    S["pending"] = {"at": t, "until": t + ROLLBACK_WIN, "prev": inc, "base": float(base)}
                    event("promote", new=cand, prev=inc)
                    log(f"  s{seed} t={t} PROMOTE {key}: {inc} -> {cand}")
        if t % CKPT_EVERY == 0:
            save()
    save(); event("end")
    return S
