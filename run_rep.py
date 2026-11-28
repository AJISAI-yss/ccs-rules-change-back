"""复现（预注册 §2.19）：用新种子 8–15 独立复现 L2e（ε = 0.5）与 L3。CPU 服务器。

  .venv/bin/python run_rep.py [--workers 14]
"""
import argparse
import importlib
import json
import os
import time
from multiprocessing import Pool

JOBS = [("ccs.life1", "L_stream", "results/life1"), ("ccs.life1", "L_replay", "results/life1"),
        ("ccs.life3", "L3_cls", "results/life3"), ("ccs.life3", "L3_replay2x", "results/life3"),
        ("ccs.life2", "L2_R", "results/life2"), ("ccs.life2", "L2_HD", "results/life2"), ("ccs.life2", "L2_DEUP_e50", "results/life2")]
SEEDS = range(8, 16)


def job(a):
    mod, cond, out, seed = a
    path = os.path.join(out, f"{cond}_s{seed}.json")
    if os.path.exists(path):
        return
    os.makedirs(out, exist_ok=True)
    r = importlib.import_module(mod).run(cond, seed, log=lambda m: None)
    json.dump(r, open(path, "w", encoding="utf-8"))
    print(f"done {cond}_s{seed} {r['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    jobs = [(m, c, o, s) for s in SEEDS for (m, c, o) in JOBS]
    jobs.sort(key=lambda j: j[1] != "L3_cls")          # 最慢的先跑
    print(f"{len(jobs)} runs, {a.workers} workers", flush=True)
    t = time.time()
    with Pool(a.workers) as p:
        p.map(job, jobs, chunksize=1)
    print(f"ALL DONE {time.time() - t:.0f}s", flush=True)
