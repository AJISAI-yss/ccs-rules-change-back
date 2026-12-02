"""O6a：观点机制叠在双记忆上；认对 vs 标签隔离（预注册 §2.21 O6a）。G15 CPU。

  .venv/bin/python run_o6.py [--workers 12] [--seeds 300,...,315] [--conds O6_dnv,...] [--total 3150] [--out results/o6]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool


def job(a):
    from ccs.o6 import run
    c, s, total, out = a
    path = os.path.join(out, f"{c}_s{s}.json")
    if os.path.exists(path):
        return
    r = run(c, s, total=total, log=lambda m: print(m, flush=True))
    json.dump(r, open(path, "w", encoding="utf-8"))
    print(f"done {c}_s{s}  {r['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", default=",".join(str(s) for s in range(300, 316)))
    ap.add_argument("--conds", default="O6_dnv,O6_drep,O6_nv,O6_rand,O6_replay")   # 慢的（双记忆）先排
    ap.add_argument("--total", type=int, default=3150)
    ap.add_argument("--out", default="results/o6")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(c, int(s), a.total, a.out) for c in a.conds.split(",") for s in a.seeds.split(",")]
    print(f"{len(jobs)} runs, {a.workers} workers", flush=True)
    t = time.time()
    with Pool(a.workers) as p:
        p.map(job, jobs, chunksize=1)
    print(f"ALL DONE {time.time() - t:.0f}s", flush=True)
