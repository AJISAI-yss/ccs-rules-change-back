"""V01d：v0.1 换上 D_cur 关口后，自我迭代在真实运行里有没有用（预注册 §2.17d）。G15 CPU。

每个进程一组种子，每个种子一对个体（迭代 / 不迭代），同一进程里批量地活。
  ~/ccs-lab/.venv/bin/python run_v01d.py --seeds 900,901 --out results/v01d/g0 [--ticks 3000] [--threads 4]
中途崩溃（含 NaN 防护报错）从最近的存档重来，最多 3 次；结束打印 ALL DONE / FAILED。
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def child(seeds, out, ticks, threads):
    os.environ["V01_GATE"] = "dcur"
    import torch
    torch.set_num_threads(threads)
    sys.path.insert(0, ROOT)
    import ccs.v01 as V
    assert V.GATE == "dcur"
    S2 = [s for s in seeds for _ in (0, 1)]
    V.live(S2, [True, False] * len(seeds), out, ticks, log=lambda m: print(m, flush=True))


def main(a):
    retries = 0
    while True:
        rc = subprocess.call([sys.executable, os.path.abspath(__file__), "--child", "--seeds", a.seeds, "--out", a.out,
                              "--ticks", str(a.ticks), "--threads", str(a.threads)], cwd=ROOT)
        if rc == 0:
            print("ALL DONE", flush=True); return
        if retries < 3 and os.path.exists(os.path.join(a.out, "state.pt")):
            retries += 1; print(f"crashed rc={rc}, retry {retries}/3 from last checkpoint", flush=True); continue
        print("FAILED rc", rc, flush=True); return


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ticks", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--child", action="store_true")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    child(seeds, a.out, a.ticks, a.threads) if a.child else main(a)
