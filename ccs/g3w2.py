"""W2：第二个环境上复现 G3（预注册 §2.18b，2026-11-25 晚写定，开跑前）。成长世界阶段 4 的持续场景版。

只换世界、探针与评估集；学习部分（双记忆、好奇心的误差预测器、回放、定期重训、O4a 巩固）用 ccs/g3.py 的同一份代码
（PopG3._learn）。每个个体一个 GrowWorld（64 个持续房间，阶段 4），世界状态随存档保存，中断续跑逐位相同。

每 tick 每个个体 64 条经历（同 G3 的 BATCH）：
  不带好奇心：64 个房间各做一个随机动作，各记一条；
  带好奇心：56 个房间按好奇心 / ε 选动作；4 个房间做探针动作（与 G3 相同的轮换），并从同一起点再模拟一次（反事实，
  不改变房间；房间沿第一次的结果继续）；其余 4 个房间这一 tick 不推、不记录。第 t tick 的房间 (4t + j) mod 64：
  j = 0–3 做探针，j = 4–7 不记录。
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

import ccs.growworld as GW
import ccs.v01 as V
from ccs import g3 as G3
from ccs.active import N_DIR

NB = 4                                                                  # 阶段 4：每个房间 4 个球
STAGE = 4
CONDS = ("CCS", "T_online", "T_periodic", "T_online_deup", "C_sleep")   # 前四个是主条件，C_sleep 只作描述
EVAL_GEN_SEEDS = tuple(range(99_000, 99_006))
EVAL_RULE_SEED = 99_100
PROBE_TAG = 31
PAUSE_FLAG = None
BATCH, N_PROBE, E = G3.BATCH, G3.N_PROBE, G3.E
assert GW.RULE_PERIOD == E and GW.n_actions(NB) == 1 + NB * N_DIR


def twin(w, rows, rng):
    """房间 rows 的一份副本（反事实模拟与评估集用；对副本 step 不影响原世界）。"""
    s = copy.copy(w)
    s.n = len(rows)
    for k in ("pos", "vel", "g", "nb", "stage", "present", "noisy_idx"):
        setattr(s, k, getattr(w, k)[rows].copy())
    s.rng = rng
    return s


def cand_features(w, rows, A):
    """房间 rows 的每个状态 × 每个候选动作的输入特征（状态在外、动作在内），(len(rows)·A, NB, FIN)。"""
    r = np.repeat(rows, A)
    cand = np.tile(np.arange(A), len(rows))
    special = np.array([GW.STAGES[s].special for s in w.stage[r]])
    x = GW.features(w.pos[r], w.vel[r], w.g[r], GW.impulse(cand, w.nb[r]), w.present[r], w.noisy_idx[r], special)
    return x[:, :NB]


class PopW2(G3.PopG3):
    def __init__(self, seeds, cfg):
        assert not cfg.get("slow_data") and "eps" not in cfg, "W2 不用 O5a 的开关"
        super().__init__(seeds, cfg, balls=NB)
        self.worlds = []
        for s in seeds:
            w = GW.GrowWorld(s)
            w.assign(np.full(w.n, STAGE))
            self.worlds.append(w)
        self.reset_stats()

    def reset_stats(self):
        self.st_speed, self.st_vmax, self.st_trig, self.st_n = np.zeros(self.n), np.zeros(self.n), np.zeros(self.n), 0

    def rooms(self):
        rot = (4 * self.ticks_lived + np.arange(GW.N_ROOMS)) % GW.N_ROOMS
        if self.cfg["curious"]:
            return rot[:N_PROBE], rot[2 * N_PROBE:]                        # 探针房间、正常选动作的房间（rot[4:8] 不推、不记录）
        return rot[:0], np.arange(GW.N_ROOMS)

    def _collect(self, worlds, actives, var):
        c = self.cfg
        n, A, t = self.n, self.A, self.ticks_lived
        npb = N_PROBE if c["curious"] else 0
        probe, reg = self.rooms()
        m = len(reg)
        assert m == BATCH - 2 * npb
        acts = [self.rng_act[i].integers(0, A, m) for i in range(n)]
        if c["curious"] and t > 0:
            Xc = torch.from_numpy(np.stack([cand_features(w, reg, A) for w in self.worlds])).to(V.DEV)
            with torch.no_grad():
                sc = F.softplus(self.g.net(Xc).mean(dim=(2, 3))).view(n, m, A).cpu().numpy()
            alea = np.where(self.alea_n > 0, self.alea_sum / np.maximum(self.alea_n, 1), 0.0)
            for i in range(n):
                greedy = self.rng_act[i].random(m) >= self.tun[i]["eps"]
                acts[i][greedy] = (sc[i] - alea[i][None])[greedy].argmax(1)
        xs, ts, aa = [], [], []
        for i, w in enumerate(self.worlds):
            assert w.tick == t, "世界与个体的 tick 不一致"
            a = np.zeros(GW.N_ROOMS, int)
            a[reg] = acts[i]
            if npb:
                pa = (t * npb + np.arange(npb)) % A
                a[probe] = pa
                b2 = twin(w, probe, np.random.default_rng([PROBE_TAG, self.seeds[i], t])).step(pa)   # 同一起点再模拟一次
            b = w.step(a)
            x, tt = b.x[:, :NB], b.t[:, :NB]
            x_i, t_i, a_i = [x[reg]], [tt[reg]], [a[reg]]
            if npb:
                t1, t2 = tt[probe], b2.t[:, :NB]
                d = 0.5 * (((torch.from_numpy(t1) - torch.from_numpy(t2)) ** 2) / var.cpu()).mean(dim=(1, 2)).numpy()
                np.add.at(self.alea_sum[i], pa, d); np.add.at(self.alea_n[i], pa, 1)
                x_i += [x[probe], b2.x[:, :NB]]; t_i += [t1, t2]; a_i += [pa, pa]
            xs.append(np.concatenate(x_i)); ts.append(np.concatenate(t_i)); aa.append(np.concatenate(a_i))
            sp = np.linalg.norm(w.vel[w.present], axis=-1)                 # 描述：房间状态、实际触发规则的比例
            self.st_speed[i] += sp.mean(); self.st_vmax[i] += (sp >= GW.V_MAX - 1e-6).mean(); self.st_trig[i] += b.triggered[reg].mean()
        self.st_n += 1
        return xs, ts, aa, [np.ones(BATCH, np.float32) for _ in range(n)], [np.ones(BATCH, bool) for _ in range(n)]


# ———————————————————— 评估集（开跑前固定，所有种子、所有条件共用） ————————————————————
def _eval_states(seed, n_snap, burn=50, every=10):
    w = GW.GrowWorld(seed)
    w.assign(np.full(w.n, STAGE))
    rng = np.random.default_rng([41, seed])
    snaps = []
    for k in range(burn + every * (n_snap - 1) + 1):
        if k >= burn and (k - burn) % every == 0:
            snaps.append(twin(w, np.arange(w.n), None))
        w.step(rng.integers(0, w.n_actions()))
    return snaps


def eval_sets():
    """一般动力学：评估世界 99_000–99_005 各 4 次 × 64 = 1,536 个状态，随机动作（推第 0 个球朝训练方向、推噪声球 → 0），不触发规则。
    规则 k：评估世界 99_100 + k，5 次 × 64 = 320 个状态，动作 = 该规则的触发动作。目标都从记录下的状态反事实模拟。"""
    xs, ts, acts = [], [], []
    for sd in EVAL_GEN_SEEDS:
        for j, s in enumerate(_eval_states(sd, 4)):
            s.rng = np.random.default_rng([42, sd, j])
            a = s.rng.integers(0, GW.n_actions(NB), s.n)
            ball, d = (a - 1) // N_DIR, (a - 1) % N_DIR
            a[(a > 0) & (((ball == 0) & np.isin(d, GW.TRAIN_DIRS)) | (ball == s.noisy_idx))] = 0
            b = s.step(a)
            assert not b.triggered.any()
            xs.append(b.x[:, :NB]); ts.append(b.t[:, :NB]); acts.append(a)
    gen = (torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ts)))
    gen_a = np.concatenate(acts)
    rules, rule_a = [], []
    for k, r in enumerate(GW.TRAIN_RULES):
        xs, ts = [], []
        for j, s in enumerate(_eval_states(EVAL_RULE_SEED + k, 5)):
            s.rule_override, s.rng = r, np.random.default_rng([43, k, j])
            b = s.step(np.full(s.n, 1 + r.who * N_DIR + r.direction))
            assert b.triggered.all()
            xs.append(b.x[:, :NB]); ts.append(b.t[:, :NB])
        rules.append((torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ts))))
        rule_a.append(np.full(len(rules[-1][0]), 1 + r.who * N_DIR + r.direction))
    var = gen[1].reshape(-1, GW.FOUT).var(0).clamp_min(1e-8)
    return gen, gen_a, rules, rule_a, var


# ———————————————————— 一生 ————————————————————
def live(cond, seeds, out_dir, total_ticks, log=print):
    os.makedirs(out_dir, exist_ok=True)
    ck, ev_path = os.path.join(out_dir, "state.pt"), os.path.join(out_dir, "events.jsonl")
    gen, gen_a, rules, rule_a, var_cpu = eval_sets()
    var = var_cpu.to(V.DEV)
    n = len(seeds)
    pop = PopW2(seeds, G3.ALL_CONDS[cond])
    if os.path.exists(ck):
        S = torch.load(ck, weights_only=False); pop.load(S.pop("pop")); S["resumes"] += 1
        log(f"{cond} resume at tick {S['tick']}")
    else:
        S = {"tick": 0, "resumes": 0}

    def event(kind, **kw):
        with open(ev_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"tick": S["tick"], "kind": kind, **kw}, default=float) + "\n")

    def save():
        S["pop"] = pop.state()
        bad = [k for k in ("slow", "fast", "g") if S["pop"][k] is not None and not G3._all_finite(S["pop"][k])]
        if bad:
            S.pop("pop"); raise RuntimeError(f"non-finite state in {bad} at tick {S['tick']}; not saved")
        torch.save(S, ck + ".tmp"); os.replace(ck + ".tmp", ck); S.pop("pop")
        if S["tick"] % G3.ARCHIVE_EVERY == 0:
            shutil.copyfile(ck, os.path.join(out_dir, f"state_t{S['tick']:04d}.pt"))

    event("birth" if S["tick"] == 0 else "resume", cond=cond, seeds=seeds, cfg=G3.ALL_CONDS[cond], world="growworld_stage4")
    t0 = time.time()
    while S["tick"] < total_ticks:
        t = S["tick"]
        if PAUSE_FLAG and os.path.exists(PAUSE_FLAG):
            save(); event("pause_for_game"); S["paused"] = True; return S
        cur = [pop.worlds[i].sched[t // E] for i in range(n)]              # 下标指向 GW.TRAIN_RULES
        pop.step(None, None, var)
        S["tick"] = t = t + 1
        if t % G3.TRIG_EVERY == 0:
            tr = np.zeros(n)
            for r in set(cur):
                er = pop.errs(*rules[r], rule_a[r], var)
                for i in range(n):
                    if cur[i] == r:
                        tr[i] = er[i]
            k = max(pop.st_n, 1)
            rec = {"trig": tr.tolist(), "rule": cur, "member_steps": pop.member_steps,
                   "speed": (pop.st_speed / k).tolist(), "vmax": (pop.st_vmax / k).tolist(), "trig_rate": (pop.st_trig / k).tolist()}
            pop.reset_stats()
            if t % G3.GEN_EVERY == 0:
                rec["gen"] = pop.errs(*gen, gen_a, var).tolist()
            if not (np.all(np.isfinite(rec["trig"])) and np.all(np.isfinite(rec.get("gen", 0.0)))):
                raise RuntimeError(f"non-finite metric at tick {t}; not logged, not saved")
            event("metric", **rec)
            if t % 250 == 0:
                log(f"  {cond} t={t} trig={np.round(tr, 3).tolist()} {(time.time() - t0) / 250:.1f}s/tick"); t0 = time.time()
        if t % G3.CKPT_EVERY == 0:
            save()
    save(); event("end")
    return S
