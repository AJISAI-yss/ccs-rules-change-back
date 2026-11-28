"""雏形个体 v0（预注册 §2.17）。CPU 服务器，每个个体一个进程。

  .venv/bin/python run_v0.py [--workers 12] [--seeds 0-5] [--ticks 3000]
种子 0 的两个个体在 tick 1500 处做一次计划内的"中断 → 从存档继续"（连续性检验）。
"""
import argparse
import os
import time
from multiprocessing import Pool

OUT = "results/v0"


def job(a):
    import torch
    torch.set_num_threads(1)
    from ccs.v0 import live
    cond, seed, ticks = a
    d = os.path.join(OUT, f"{cond}_s{seed}")
    lg = lambda m: print(m, flush=True)
    t = time.time()
    if seed == 0 and not os.path.exists(os.path.join(d, "state.pt")):
        live(seed, d, ticks // 2, self_iter=cond == "V0_iter", log=lg)          # 计划内中断
    S = live(seed, d, ticks, self_iter=cond == "V0_iter", log=lg)
    print(f"done {cond}_s{seed} tick={S['tick']} resumes={S['resumes']} compute={S['compute']} {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    ap.add_argument("--ticks", type=int, default=3000)
    a = ap.parse_args()
    jobs = [(c, int(s), a.ticks) for s in a.seeds.split(",") for c in ("V0_iter", "V0_frozen")]
    print(f"{len(jobs)} lives, {a.workers} workers", flush=True)
    with Pool(a.workers) as p:
        p.map(job, jobs, chunksize=1)
    print("ALL DONE", flush=True)
