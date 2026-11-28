"""L7 内循环：质疑 → 假设 → 验证 → 改观点（预注册 §2.16 L7）。CPU 服务器。

  .venv/bin/python run_life7.py [--workers 16] [--seeds 0,1,...] [--conds L7_hyp,...] [--total 3150] [--out results/life7]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool


def job(a):
    from ccs.life7 import run
    c, s, total, out = a
    path = os.path.join(out, f"{c}_s{s}.json")
    if os.path.exists(path):
        return
    r = run(c, s, total=total, log=lambda m: print(m, flush=True))
    json.dump(r, open(path, "w", encoding="utf-8"))
    print(f"done {c}_s{s}  {r['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--conds", default="L7_dual,L7_hyp,L7_passive,L7_noverify,L7_replay")   # 慢的（双记忆）先排
    ap.add_argument("--total", type=int, default=3150)
    ap.add_argument("--out", default="results/life7")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(c, int(s), a.total, a.out) for c in a.conds.split(",") for s in a.seeds.split(",")]
    print(f"{len(jobs)} runs, {a.workers} workers", flush=True)
    t = time.time()
    with Pool(a.workers) as p:
        p.map(job, jobs, chunksize=1)
    print(f"ALL DONE {time.time() - t:.0f}s", flush=True)
