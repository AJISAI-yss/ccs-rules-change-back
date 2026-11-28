"""O1b 关口的探针设计（预注册 §2.21 O1b，2026-11-25 写定，开跑前）。读 v0.1 正式运行的不覆盖存档，只测量、不改算法。

  .venv-rocm/Scripts/python.exe tools/o1b_gate.py run [--ticks 500,...] [--out results/o1b]       每个快照一个 JSON，已存在就跳过
  .venv-rocm/Scripts/python.exe tools/o1b_gate.py dupcheck --device cuda|cpu                         同一个体放在批量的不同位置，活 150 tick 后是否相同
  .venv/Scripts/python.exe tools/o1b_gate.py dev        开发选择（tick 500–2500）→ results/o1b_dev_choice.json，最后一行 CHOICE <设计> / CHOICE NONE
  .venv/Scripts/python.exe tools/o1b_gate.py confirm    确认判定（tick 750–2750）→ results/o1b_summary.md
冒烟：run --ticks 500 --truth 6 --reps 2 --out <临时目录>。

与 O1a 的不同：①候选去重（开发集沿用 O1a 的候选生成再去掉重复；确认集要求 3 个互不相同）；②真相活 3 遍取平均（第 0 遍沿用存档里的随机数，
即 O1a 的真相；第 1、2 遍换掉世界与个体内部的随机数，现行版与候选版仍用同一套）；③每个探针世界的个体内部随机数也各自独立（O1a 里同一个体的
各探针世界共用一份），现行版与候选版仍共用。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SEEDS = [0, 0, 1, 1, 2, 2, 3, 3]
NON_ITER_ROWS = [1, 3, 5, 7]                       # v0.1：ITER = [True, False] * 4
DEV_TICKS = [500, 1000, 1500, 2000, 2500]
CONF_TICKS = [750, 1250, 1750, 2250, 2750]
FLAG = os.path.join(ROOT, "results", ".gpu_pause")
# 探针"电池"：(规则, 世界数, tick 数)。设计从电池里取世界：D0 = new20 的 2 个世界（4 组不相交）；D_wide = new20 全部 8 个；
# D_short = new5 的 8 个（2 组）；D_cur = cur5 的 8 个（2 组）。每次决定的开销（个体·tick，现行 + 候选）：D0 80、D_wide 320、D_short 80、D_cur 80。
BATTERIES = {"new20": ("new", 8, 20), "new5": ("new", 16, 5), "cur5": ("cur", 16, 5)}
DESIGNS = {"D0": ("new20", 2), "D_wide": ("new20", 8), "D_short": ("new5", 8), "D_cur": ("cur5", 8)}
COST = {"D0": 80, "D_wide": 320, "D_short": 80, "D_cur": 80}
ALTS = ["D_short", "D_wide", "D_cur"]
CHUNK_W = 2           # 探针每批最多几个世界。原为 4（开跑前估算显存时只算了参数与优化器）；11-25 晚实测 4 个世界一批峰值 11.6 GB，超过显卡，开跑前改为 2


def setup(device):
    import torch
    import ccs.v01 as V
    V.DEV = torch.device(device)
    from ccs.active import n_actions, sample_states
    from ccs.active2 import is_noisy
    from ccs.life4 import RULES
    from ccs.v0 import eval_sets, rule_schedule
    gen, rules, var_cpu = eval_sets(); var = var_cpu.to(V.DEV)
    rng0 = np.random.default_rng(9000); sample_states(1500, 4, rng0)
    gen_a = rng0.integers(0, n_actions(4), 1500)
    gen_a[np.isin(gen_a, [1 + d for d, _ in RULES]) | is_noisy(gen_a, 4)] = 0
    rule_a = [np.full(300, 1 + d) for d, _ in RULES]
    scheds = {s: rule_schedule(s) for s in set(SEEDS)}

    def trig_errs(sp, rule_of_row):
        out = np.zeros(sp.n)
        for r in set(rule_of_row):
            e = sp.errs(*rules[r], rule_a[r], var)
            for j in range(sp.n):
                if rule_of_row[j] == r:
                    out[j] = e[j]
        return out
    return V, dict(gen=gen, gen_a=gen_a, var=var, scheds=scheds, trig_errs=trig_errs, NR=len(RULES))


def reseed(sp, keys):
    """把子群体每一行的个体内部随机数换成按 keys[j] 生成的新随机数（keys 相同的行得到相同的随机数）。"""
    for a, tag in (("rng_act", 1), ("rng_tr", 2), ("rng_buf", 3)):
        setattr(sp, a, [np.random.default_rng([tag] + list(k)) for k in keys])


def make_pairs(V, pop, tick, distinct):
    pairs = []
    for r in NON_ITER_ROWS:
        got = []
        if distinct:                                                       # 确认集：3 个互不相同的候选
            rng = np.random.default_rng(223_000 + 10 * tick + r)
            while len(got) < 3:
                c, k = V.propose(pop.tun[r], rng)
                if c != pop.tun[r] and c not in [g[0] for g in got]:
                    got.append((c, k))
        else:                                                              # 开发集：与 O1a 相同的生成，再去重
            rng = np.random.default_rng(123_000 + 10 * tick + r)
            while len(got) < 3:
                c, k = V.propose(pop.tun[r], rng)
                if c != pop.tun[r]:
                    got.append((c, k))
            uniq = []
            for g in got:
                if g[0] not in [u[0] for u in uniq]:
                    uniq.append(g)
            got = uniq
        pairs += [(r, dict(pop.tun[r]), c, k) for c, k in got]
    return pairs


def battery(V, C, pop, pairs, tick, name):
    mode, W, L = BATTERIES[name]
    out = [{"si": [None] * W, "sc": [None] * W} for _ in pairs]
    for q0 in range(0, W, CHUNK_W):                                       # 分批控制显存（只改哪些行同批算；世界的随机数按世界编号，不按批）
        _battery_chunk(V, C, pop, pairs, tick, name, mode, range(q0, min(q0 + CHUNK_W, W)), L, out)
    return out


def free_gpu():
    """把缓存的显存还回去（不影响计算结果）。11-25 实测：4 个世界一批时峰值 11.6 GB、缓存保留 23 GB，溢出到共享内存。"""
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _battery_chunk(V, C, pop, pairs, tick, name, mode, qs, L, out):
    rows, tuns, meta = [], [], []
    for p_i, (r, inc, cand, _) in enumerate(pairs):
        for q in qs:
            for which, tn in (("inc", inc), ("cand", cand)):
                rows.append(r); tuns.append(tn); meta.append((p_i, q, which))
    sp = pop.subpop(rows, tuns)
    tag = {"new20": 11, "new5": 12, "cur5": 13}[name]
    reseed(sp, [(tag, SEEDS[rows[j]], tick, p_i, q) for j, (p_i, q, _) in enumerate(meta)])   # 现行 / 候选共用
    if mode == "new":                                                      # 与 O1a 一样：与 scheds[tick // E] 不同的一条规则
        rule = [(C["scheds"][SEEDS[rows[j]]][tick // V.E] + 1 + int(np.random.default_rng([tag, SEEDS[rows[j]], tick, p_i, q, 99]).integers(C["NR"] - 1))) % C["NR"]
                for j, (p_i, q, _) in enumerate(meta)]
    else:                                                                  # 个体刚才一直在过的那条规则（最后活过的 tick 所在段）
        rule = [C["scheds"][SEEDS[rows[j]]][(tick - 1) // V.E] for j in range(len(rows))]
    tr = np.zeros(len(rows))
    for pt in range(L):
        sp.step([np.random.default_rng([tag, SEEDS[rows[j]], tick, p_i, q, pt]) for j, (p_i, q, _) in enumerate(meta)], [[x] for x in rule], C["var"])
        if pt >= L // 2:
            tr += C["trig_errs"](sp, rule) / (L - L // 2)
    score = tr + sp.errs(*C["gen"], C["gen_a"], C["var"])
    for j, (p_i, q, which) in enumerate(meta):
        out[p_i]["si" if which == "inc" else "sc"][q] = float(score[j])
    del sp
    free_gpu()


def truth(V, C, pop, pairs, tick, ticks, reps):
    """现行版与各候选沿真实日程往下活 ticks tick，reps 遍（同一遍里现行 / 候选共用随机数），一次批量算完。"""
    base = NON_ITER_ROWS + [r for r, _, _, _ in pairs]
    btun = [pop.tun[r] for r in NON_ITER_ROWS] + [c for _, _, c, _ in pairs]
    rows, tuns, rep_of = [], [], []
    for rep in range(reps):
        rows += base; tuns += btun; rep_of += [rep] * len(base)
    sp = pop.subpop(rows, tuns)
    for j in range(len(rows)):                                            # 第 0 遍沿用存档里的随机数（= O1a 的真相）
        if rep_of[j] > 0:
            for a, tg in (("rng_act", 1), ("rng_tr", 2), ("rng_buf", 3)):
                getattr(sp, a)[j] = np.random.default_rng([tg, 21, rep_of[j], SEEDS[rows[j]], tick])
    acc, n_acc = np.zeros(len(rows)), 0
    for k in range(ticks):
        t = tick + k
        cur = [C["scheds"][SEEDS[r]][t // V.E] for r in rows]
        wr = [np.random.default_rng(700_000_000 + SEEDS[r] * 1_000_000 + t) if rep_of[j] == 0 else np.random.default_rng([22, rep_of[j], SEEDS[r], t])
              for j, r in enumerate(rows)]
        sp.step(wr, [[c] for c in cur], C["var"])
        if (k + 1) % 5 == 0:
            acc += C["trig_errs"](sp, cur); n_acc += 1
    sc = acc / max(n_acc, 1) + sp.errs(*C["gen"], C["gen_a"], C["var"])
    del sp
    free_gpu()
    nb = len(base)
    inc = [{r: float(sc[rep * nb + i]) for i, r in enumerate(NON_ITER_ROWS)} for rep in range(reps)]
    cand = [[float(sc[rep * nb + len(NON_ITER_ROWS) + p_i]) for p_i in range(len(pairs))] for rep in range(reps)]
    return inc, cand


def paused():
    return os.path.exists(FLAG)


def run(a):
    import torch
    V, C = setup("cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    for tick in [int(x) for x in a.ticks.split(",")]:
        path = os.path.join(a.out, f"snap_t{tick:04d}.json")
        if os.path.exists(path):
            print("skip", path, flush=True); continue
        if paused():
            print("paused (flag)", flush=True); sys.exit(3)
        t0 = time.time()
        S = torch.load(os.path.join(a.src, f"state_t{tick:04d}.pt"), weights_only=False)
        pop = V.Pop(SEEDS, [V.DEFAULT_TUN] * len(SEEDS)); pop.load(S["pop"])
        assert S["tick"] == tick
        pairs = make_pairs(V, pop, tick, distinct=tick not in DEV_TICKS)
        if a.smoke:                                                        # 冒烟：只留 2 对，探针每个世界只活 2 tick
            pairs = pairs[:2]
            for k in BATTERIES:
                BATTERIES[k] = (BATTERIES[k][0], BATTERIES[k][1], 2)
        bat = {}
        for name in BATTERIES:
            bat[name] = battery(V, C, pop, pairs, tick, name)
            if paused():
                print("paused (flag)", flush=True); sys.exit(3)
        ti, tc = truth(V, C, pop, pairs, tick, a.truth, a.reps)
        out = {"tick": tick, "truth_ticks": a.truth, "reps": a.reps, "pairs": []}
        for p_i, (r, inc, cand, key) in enumerate(pairs):
            out["pairs"].append({"row": r, "seed": SEEDS[r], "key": key, "inc": inc, "cand": cand,
                                 **{name: bat[name][p_i] for name in BATTERIES},
                                 "truth_inc": [ti[rep][r] for rep in range(a.reps)], "truth_cand": [tc[rep][p_i] for rep in range(a.reps)]})
        out["wall_s"] = time.time() - t0
        tmp = path + ".tmp"; json.dump(out, open(tmp, "w"), indent=1); os.replace(tmp, path)
        print(time.strftime("%H:%M:%S"), f"tick {tick}: {len(pairs)} pairs, {out['wall_s']:.0f}s", flush=True)
    print("ALL DONE", flush=True)


def dupcheck(a):
    """同一个体（同样的可调项、同样的随机数）放在批量里的 4 个不同位置，沿真实日程活 a.truth tick，比较分数。"""
    import torch
    V, C = setup("cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu")
    tick = 1000
    S = torch.load(os.path.join(a.src, f"state_t{tick:04d}.pt"), weights_only=False)
    pop = V.Pop(SEEDS, [V.DEFAULT_TUN] * len(SEEDS)); pop.load(S["pop"])
    rows = [3, 3, 1, 5, 7, 3, 1, 5, 7, 3]                                  # 行 3 出现在位置 0、1、5、9
    if V.DEV.type == "cpu":
        rows = [3, 3, 1, 5, 7, 3]                                         # CPU 慢：行 3 在位置 0、1、5（结果里第 4 个拷贝重复位置 5）
    sp = pop.subpop(rows, [pop.tun[r] for r in rows])
    c3 = [i for i, r in enumerate(rows) if r == 3]; c3 = (c3 + c3)[:4]
    acc, n_acc = np.zeros(len(rows)), 0
    for k in range(a.truth):
        t = tick + k
        cur = [C["scheds"][SEEDS[r]][t // V.E] for r in rows]
        sp.step([np.random.default_rng(700_000_000 + SEEDS[r] * 1_000_000 + t) for r in rows], [[c] for c in cur], C["var"])
        if (k + 1) % 5 == 0:
            acc += C["trig_errs"](sp, cur); n_acc += 1
            if k + 1 in (20, 50, 100, 150):
                print(f"tick +{k + 1}: row-3 copies trig-avg {np.round(acc[c3] / n_acc, 6).tolist()}", flush=True)
    sc = acc / max(n_acc, 1) + sp.errs(*C["gen"], C["gen_a"], C["var"])
    c1 = [i for i, r in enumerate(rows) if r == 1]
    res = {"device": str(V.DEV), "ticks": a.truth, "rows": rows, "row3_copies": [float(sc[i]) for i in c3], "row1_copies": [float(sc[i]) for i in c1],
           "max_rel_spread_row3": float((sc[c3].max() - sc[c3].min()) / sc[c3].mean())}
    print(json.dumps(res), flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"dupcheck_{V.DEV.type}.json"), "w"), indent=1)


# ---------------------------------------------------------------- 汇总 ----------------------------------------------------------------

def load(out, ticks):
    P = []
    for t in ticks:
        f = os.path.join(out, f"snap_t{t:04d}.json")
        assert os.path.exists(f), f"缺 {f}"
        d = json.load(open(f))
        for p in d["pairs"]:
            p["tick"] = t; P.append(p)
    return P


def rk(v):
    return np.argsort(np.argsort(v))


def spear(x, y):
    return float(np.corrcoef(rk(x), rk(y))[0, 1])


def worlds(p, design, draw):
    """某设计第 draw 组用到的世界（现行分数、候选分数）。"""
    bat, w = DESIGNS[design]
    si, sc = np.array(p[bat]["si"]), np.array(p[bat]["sc"])
    sl = slice(draw * w, (draw + 1) * w)
    return si[sl], sc[sl]


def n_draws(design):
    bat, w = DESIGNS[design]
    return BATTERIES[bat][1] // w


def pdiff(P, design, draw):
    out = []
    for p in P:
        si, sc = worlds(p, design, draw)
        out.append((sc.mean() - si.mean()) / si.mean())
    return np.array(out)


def tdiff(P):
    return np.array([np.mean([(c - i) / i for c, i in zip(p["truth_cand"], p["truth_inc"])]) for p in P])


def validity(P, design, td, idx=None):
    """一次决定的效度 = 各组探针分数差与真分数差的 Spearman 的平均（D_wide 只有 1 组）。"""
    idx = np.arange(len(P)) if idx is None else idx
    return float(np.mean([spear(pdiff(P, design, d)[idx], td[idx]) for d in range(n_draws(design))]))


def decisions(P, design, draw, rule):
    out = []
    for p in P:
        si, sc = worlds(p, design, draw)
        if rule == "orig":                                                  # v0.1 的放行规则：每个世界都更好且平均好 ≥ 5%
            out.append(bool(np.all(sc < si) and sc.mean() <= 0.95 * si.mean()))
        else:                                                               # 2·SE 规则：世界间相对差的均值 < 0 且超过 2 倍标准误
            d = (sc - si) / si
            out.append(bool(d.mean() < 0 and -d.mean() > 2 * d.std(ddof=1) / np.sqrt(len(d))))
    return np.array(out)


def describe(P, td, L):
    reps = len(P[0]["truth_cand"])
    R = np.array([[(p["truth_cand"][k] - p["truth_inc"][k]) / p["truth_inc"][k] for k in range(reps)] for p in P])
    from itertools import combinations
    rr = np.mean([spear(R[:, i], R[:, j]) for i, j in combinations(range(reps), 2)])
    L.append(f"- 真相：{reps} 遍，遍与遍之间真分数差的 Spearman 平均 {rr:.3f} → {reps} 遍平均的信度（Spearman-Brown）{reps * rr / (1 + (reps - 1) * rr):.3f}；"
             f"真分数差均值 {td.mean():+.2%}、标准差 {td.std(ddof=1):.2%}；好 ≥ 5% 的 {int((td <= -0.05).sum())} 个，比现行版好的 {int((td < 0).sum())} 个")
    for dname in ["D0"] + ALTS:
        nd = n_draws(dname)
        if nd >= 2:
            rel = np.mean([spear(pdiff(P, dname, i), pdiff(P, dname, j)) for i, j in combinations(range(nd), 2)])
            rel_s = f"两组之间 Spearman {rel:.3f}"
        else:                                                               # D_wide：前 4 个世界对后 4 个世界，再按 Spearman-Brown 折回 8 个
            h1 = np.array([(np.array(p["new20"]["sc"][:4]).mean() - np.array(p["new20"]["si"][:4]).mean()) / np.array(p["new20"]["si"][:4]).mean() for p in P])
            h2 = np.array([(np.array(p["new20"]["sc"][4:]).mean() - np.array(p["new20"]["si"][4:]).mean()) / np.array(p["new20"]["si"][4:]).mean() for p in P])
            r = spear(h1, h2); rel_s = f"折半 {r:.3f} → 8 个世界 {2 * r / (1 + r):.3f}"
        parts = []
        for rule in ("orig", "se2"):
            dec = np.array([decisions(P, dname, d, rule) for d in range(nd)])        # (组, 对)
            gain = np.mean([(dec[d] * -td).mean() for d in range(nd)])
            npass = dec.sum(1).mean(); prec = np.mean([(td[dec[d]] < 0).mean() if dec[d].any() else np.nan for d in range(nd)])
            fp = np.mean([(dec[d] & (td > 0)).sum() / max((td > 0).sum(), 1) for d in range(nd)])
            parts.append(f"{'原规则' if rule == 'orig' else '2·SE'}：每组放行 {npass:.1f}、放行里真的更好 {prec:.0%}、误放行率 {fp:.1%}、每次决定期望真收益 {gain:+.3%}")
        L.append(f"- {dname}（开销 {COST[dname]}）：信度 {rel_s}；" + "；".join(parts))


def dev(a):
    P = load(a.out, DEV_TICKS); td = tdiff(P)
    L = [f"# O1b 开发阶段（tick {DEV_TICKS}，{len(P)} 对，不进判定）", "", "| 设计 | 开销 | 效度（与 3 遍真相的 Spearman，一次决定） |", "|---|---|---|"]
    v = {d: validity(P, d, td) for d in ["D0"] + ALTS}
    for d in ["D0"] + ALTS:
        L.append(f"| {d} | {COST[d]} | {v[d]:.3f} |")
    L.append("")
    best = max(ALTS, key=lambda d: v[d]); choice = best
    cheap = [d for d in ALTS if COST[d] < COST[best]]
    if cheap:
        cb = max(cheap, key=lambda d: v[d])
        if v[best] - v[cb] < 0.05:
            L.append(f"- {cb}（开销 {COST[cb]}）与 {best}（开销 {COST[best]}）效度相差不到 0.05 → 按规则改选更省的 {cb}")
            choice = cb
    if v[choice] < 0.3:
        L.append(f"- 当选设计效度 {v[choice]:.3f} < 0.3 → 按规则 O1b 在开发阶段结束，记为**未支持**（确认集的数字只作描述）")
        choice_out = None
    else:
        choice_out = choice
    # 放行规则：按开发集上"每次决定的期望真收益"选
    gains = {}
    for rule in ("orig", "se2"):
        dec = np.array([decisions(P, choice, d, rule) for d in range(n_draws(choice))])
        gains[rule] = float(np.mean([(dec[d] * -td).mean() for d in range(len(dec))]))
    rule = max(gains, key=gains.get)
    L.append(f"- 放行规则（按开发集每次决定的期望真收益选）：原规则 {gains['orig']:+.3%}、2·SE {gains['se2']:+.3%} → {rule}")
    L += ["", f"**当选：{choice_out if choice_out else '无'}**", "", "## 描述", ""]
    describe(P, td, L)
    if a.o1a and os.path.isdir(a.o1a):                                      # 第 0 遍真相应等于 O1a 的真相（批量位置不同可能有差，见 dupcheck）
        o = {}
        for t in DEV_TICKS:
            for p in json.load(open(os.path.join(a.o1a, f"snap_t{t:04d}.json")))["pairs"]:
                o[(t, p["row"], json.dumps(p["cand"], sort_keys=True))] = (p["truth_inc"], p["truth_cand"])
        dd = [abs(p["truth_cand"][0] - o[(p["tick"], p["row"], json.dumps(p["cand"], sort_keys=True))][1]) / p["truth_cand"][0]
              for p in P if (p["tick"], p["row"], json.dumps(p["cand"], sort_keys=True)) in o]
        if dd:
            L.append(f"- 第 0 遍真相与 O1a 真相的相对差：中位数 {np.median(dd):.2%}，最大 {np.max(dd):.2%}（{len(dd)} 对）")
    print("\n".join(L))
    open(os.path.join(ROOT, "results", "o1b_dev_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"choice": choice_out, "rule": rule, "validity": v, "gains": gains}, open(os.path.join(ROOT, "results", "o1b_dev_choice.json"), "w"), indent=1)
    print(f"CHOICE {choice_out if choice_out else 'NONE'}")


def confirm(a):
    ch = json.load(open(os.path.join(ROOT, "results", "o1b_dev_choice.json")))
    P = load(a.out, CONF_TICKS); td = tdiff(P); n = len(P)
    L = [f"# O1b 确认（tick {CONF_TICKS}，{n} 对）", ""]
    v = {d: validity(P, d, td) for d in ["D0"] + ALTS}
    L += ["| 设计 | 开销 | 效度 |", "|---|---|---|"] + [f"| {d} | {COST[d]} | {v[d]:.3f} |" for d in ["D0"] + ALTS] + [""]
    choice = ch["choice"]
    if choice is None:
        L += ["**O1b：未支持（开发阶段已结束，以上只作描述）**"]
    else:
        rng = np.random.default_rng(0); B = []
        for _ in range(2000):
            ix = rng.integers(0, n, n)
            B.append(validity(P, choice, td, ix) - validity(P, "D0", td, ix))
        lo, hi = np.percentile(B, [2.5, 97.5])
        one = v[choice] >= 0.5; two = lo > 0
        verdict = "支持" if one and two else ("部分支持" if one or two else "未支持")
        L += [f"- **O1b-① 当选设计 {choice} 的效度 ≥ 0.5**：{v[choice]:.3f} → {'满足' if one else '不满足'}",
              f"- **O1b-② 比 D0 好**：差 {v[choice] - v['D0']:+.3f}，配对 bootstrap 95% 区间 {lo:+.3f} – {hi:+.3f} → {'满足' if two else '不满足'}",
              "", f"**O1b：{verdict}**（放行规则按开发集选定：{ch['rule']}）"]
    L += ["", "## 描述", ""]
    describe(P, td, L)
    print("\n".join(L))
    open(os.path.join(ROOT, "results", "o1b_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "dupcheck", "dev", "confirm"])
    ap.add_argument("--src", default=os.path.join(ROOT, "results", "v01", "pop"))
    ap.add_argument("--ticks", default=",".join(map(str, DEV_TICKS + CONF_TICKS)))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "o1b"))
    ap.add_argument("--o1a", default=os.path.join(ROOT, "results", "o1a"))
    ap.add_argument("--truth", type=int, default=150)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"run": run, "dupcheck": dupcheck, "dev": dev, "confirm": confirm}[a.mode](a)
