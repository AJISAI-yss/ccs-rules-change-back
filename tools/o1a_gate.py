"""O1a 关口的信度与效度（预注册 §2.21 O1a）。读 v0.1 正式运行的不覆盖存档，只测量、不改算法。

  .venv-rocm/Scripts/python.exe tools/o1a_gate.py run [--src results/v01/pop] [--ticks 500,1000,1500,2000,2500] [--out results/o1a]
  .venv/Scripts/python.exe tools/o1a_gate.py summary [--out results/o1a]
冒烟时可加 --draws 2 --truth 10。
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


def run(a):
    import torch
    import ccs.v01 as V
    V.DEV = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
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

    os.makedirs(a.out, exist_ok=True)
    for tick in [int(x) for x in a.ticks.split(",")]:
        path = os.path.join(a.out, f"snap_t{tick:04d}.json")
        if os.path.exists(path):
            print("skip", path); continue
        t0 = time.time()
        S = torch.load(os.path.join(a.src, f"state_t{tick:04d}.pt"), weights_only=False)
        pop = V.Pop(SEEDS, [V.DEFAULT_TUN] * len(SEEDS)); pop.load(S["pop"])
        assert S["tick"] == tick
        pairs = []                                                        # (row, inc_tun, cand_tun, key)
        for r in NON_ITER_ROWS:
            rng = np.random.default_rng(123_000 + 10 * tick + r); got = 0
            while got < a.cands:
                c, k = V.propose(pop.tun[r], rng)
                if c != pop.tun[r]:
                    pairs.append((r, dict(pop.tun[r]), c, k)); got += 1
        # ---- 探针：与 v0.1 的关口相同（2 个探针世界 × PT tick，后半段的新规则误差 + 结束时一般本领），换 draws 组探针各考一次 ----
        probe = []
        for d in range(a.draws):
            rows, tuns, meta = [], [], []
            for p_i, (r, inc, cand, _) in enumerate(pairs):
                for q in range(V.N_PROBE_WORLDS):
                    for which, tn in (("inc", inc), ("cand", cand)):
                        rows.append(r); tuns.append(tn); meta.append((p_i, q, which))
            sp = pop.subpop(rows, tuns)
            cur = {r: scheds[SEEDS[r]][tick // V.E] for r in NON_ITER_ROWS}
            news = [(cur[rows[j]] + 1 + (1000 * SEEDS[rows[j]] + tick + q + 7 * d) % (len(RULES) - 1)) % len(RULES) for j, (_, q, _) in enumerate(meta)]
            tr = np.zeros(len(rows))
            for pt in range(V.PT):
                sp.step([np.random.default_rng(500_000_000 + SEEDS[rows[j]] * 100_000 + tick * 10 + q * 1000 + pt + d * 10_000_000)
                         for j, (_, q, _) in enumerate(meta)], [[r_] for r_ in news], var)
                if pt >= V.PT // 2:
                    tr += trig_errs(sp, news) / (V.PT - V.PT // 2)
            score = tr + sp.errs(*gen, gen_a, var)
            res = []
            for p_i in range(len(pairs)):
                si = [float(score[j]) for j, (pp, q, w) in enumerate(meta) if pp == p_i and w == "inc"]
                sc = [float(score[j]) for j, (pp, q, w) in enumerate(meta) if pp == p_i and w == "cand"]
                res.append({"si": si, "sc": sc, "passed": bool(all(x < y for x, y in zip(sc, si)) and np.mean(sc) <= 0.95 * np.mean(si))})
            probe.append(res); del sp
        # ---- 真相：现行版与各候选沿真实日程往下活 truth tick（同样的随机数）----
        rows = NON_ITER_ROWS + [r for r, _, _, _ in pairs]
        tuns = [pop.tun[r] for r in NON_ITER_ROWS] + [c for _, _, c, _ in pairs]
        sp = pop.subpop(rows, tuns)
        acc, n_acc = np.zeros(len(rows)), 0
        for k in range(a.truth):
            t = tick + k
            cur = [scheds[SEEDS[r]][t // V.E] for r in rows]
            sp.step([np.random.default_rng(700_000_000 + SEEDS[r] * 1_000_000 + t) for r in rows], [[c] for c in cur], var)
            if (k + 1) % 5 == 0:                                         # 刚活过的这个 tick 所在规则上的机关误差
                acc += trig_errs(sp, cur); n_acc += 1
        truth = acc / max(n_acc, 1) + sp.errs(*gen, gen_a, var)
        del sp
        inc_truth = {r: float(truth[i]) for i, r in enumerate(NON_ITER_ROWS)}
        out = {"tick": tick, "draws": a.draws, "truth_ticks": a.truth, "pairs": []}
        for p_i, (r, inc, cand, key) in enumerate(pairs):
            out["pairs"].append({"row": r, "seed": SEEDS[r], "key": key, "inc": inc, "cand": cand,
                                 "probe": [probe[d][p_i] for d in range(a.draws)],
                                 "truth_inc": inc_truth[r], "truth_cand": float(truth[len(NON_ITER_ROWS) + p_i])})
        out["wall_s"] = time.time() - t0
        json.dump(out, open(path, "w"), indent=1)
        print(f"tick {tick}: {len(pairs)} pairs, {time.time() - t0:.0f}s", flush=True)
    print("ALL DONE", flush=True)


def summary(a):
    import glob
    from itertools import combinations
    P = [p for f in sorted(glob.glob(os.path.join(a.out, "snap_t*.json"))) for p in json.load(open(f))["pairs"]]
    if not P:
        print("no data"); return
    D = len(P[0]["probe"])
    agree = [np.mean([p["probe"][i]["passed"] == p["probe"][j]["passed"] for i, j in combinations(range(D), 2)]) for p in P]
    rel = lambda sc, si: (np.mean(sc) - np.mean(si)) / np.mean(si)
    pdiff = np.array([np.mean([rel(x["sc"], x["si"]) for x in p["probe"]]) for p in P])
    tdiff = np.array([(p["truth_cand"] - p["truth_inc"]) / p["truth_inc"] for p in P])
    rk = lambda v: np.argsort(np.argsort(v))
    rho = float(np.corrcoef(rk(pdiff), rk(tdiff))[0, 1])
    rho0 = float(np.corrcoef(rk(np.array([rel(p["probe"][0]["sc"], p["probe"][0]["si"]) for p in P])), rk(tdiff))[0, 1])
    gate = np.array([p["probe"][0]["passed"] for p in P]); good = tdiff <= -0.05
    L = [f"# O1a 关口的信度与效度（{len(P)} 对，每对 {D} 组探针）", "",
         f"- 信度：{D} 组探针的过 / 不过结论两两一致的比例 {np.mean(agree):.3f}（全部不过时也算一致；放行率 {np.mean([x['passed'] for p in P for x in p['probe']]):.3f}）",
         f"- 效度：探针分数差（{D} 组平均）与真分数差的 Spearman {rho:.3f}；只用第 1 组（即原关口）{rho0:.3f}",
         f"- 关口（第 1 组）对真相的混淆：放行 {gate.sum()} 次，其中真的好 {(gate & good).sum()}；真的好的共 {good.sum()} 个，被拒 {(~gate & good).sum()}",
         f"- 事先写定的用法：Spearman {'< 0.3 → O1b 先改探针设计' if rho < 0.3 else '≥ 0.3 → O1b 先改提案方式与省开销'}"]
    print("\n".join(L)); open(os.path.join(ROOT, "results", "o1a_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "summary"])
    ap.add_argument("--src", default=os.path.join(ROOT, "results", "v01", "pop"))
    ap.add_argument("--ticks", default="500,1000,1500,2000,2500")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "o1a"))
    ap.add_argument("--cands", type=int, default=3)
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--truth", type=int, default=150)
    a = ap.parse_args()
    run(a) if a.mode == "run" else summary(a)
