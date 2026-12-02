"""L2e：DEUP 加大随机覆盖（预注册 §2.16 L2e）。G15 CPU。L2_R、L2_HD、L2_DEUP 直接沿用 L2 的结果。

  .venv/Scripts/python.exe run_life2e.py [--workers 4] [--seeds 0-7]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

OUT = "results/life2"


def job(a):
    from ccs.life2 import run
    c, s = a
    path = os.path.join(OUT, f"{c}_s{s}.json")
    if os.path.exists(path):
        return
    r = run(c, s, log=lambda m: print(m, flush=True))
    json.dump(r, open(path, "w", encoding="utf-8"))
    print(f"done {c}_s{s}  {r['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(c, int(s)) for s in a.seeds.split(",") for c in ("L2_DEUP_e30", "L2_DEUP_e50")]
    print(f"{len(jobs)} runs, {a.workers} workers", flush=True)
    t = time.time()
    with Pool(a.workers) as p:
        p.map(job, jobs, chunksize=1)
    print(f"ALL DONE {time.time() - t:.0f}s", flush=True)
