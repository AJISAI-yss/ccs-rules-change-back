"""L6 因材施教：按情境自己选学法（预注册 §2.16 L6）。CPU 服务器。

  .venv/bin/python run_life6.py [--workers 16] [--seeds 0,1,...] [--conds L6_fast,...] [--total 3000] [--out results/life6]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool


def job(a):
    from ccs.life6 import run
    c, s, total, out, rule_dir = a
    path = os.path.join(out, f"{c}_s{s}.json")
    if os.path.exists(path):
        return
    modes = json.load(open(os.path.join(rule_dir, f"L6_rule_s{s}.json")))["mode"] if c == "L6_shift" else None
    r = run(c, s, total=total, log=lambda m: print(m, flush=True), rule_modes=modes)
    json.dump(r, open(path, "w", encoding="utf-8"))
    print(f"done {c}_s{s}  {r['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--conds", default="L6_dual,L6_strat,L6_rule,L6_slow,L6_fast")   # 慢的（双记忆）先排
    ap.add_argument("--total", type=int, default=3000)
    ap.add_argument("--out", default="results/life6")
    ap.add_argument("--rule_dir", default="results/life6")                 # L6_shift 读同种子 L6_rule 的学法序列
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(c, int(s), a.total, a.out, a.rule_dir) for c in a.conds.split(",") for s in a.seeds.split(",")]
    print(f"{len(jobs)} runs, {a.workers} workers", flush=True)
    t = time.time()
    with Pool(a.workers) as p:
        p.map(job, jobs, chunksize=1)
    print(f"ALL DONE {time.time() - t:.0f}s", flush=True)
