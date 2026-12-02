"""V01e：固定学习率退火对照（预注册 §2.17e）。G15 CPU，与 V01d 同种子、同程序。

每个种子一对个体：偶数位按 results/v01e_sched.json 的固定日程改可调项（留一法，来自 V01d 其余 11 个迭代个体的平均轨迹），
奇数位保持默认（= V01d 的不迭代个体，用来核对与 V01d 逐位一致）。都不自我迭代。
  ~/ccs-lab/.venv/bin/python run_v01e.py --seeds 900,901 --out results/v01e/g0 [--ticks 3000] [--threads 4]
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
    import json
    import ccs.v01 as V
    assert V.GATE == "dcur"
    J = json.load(open(os.path.join(ROOT, "results", "v01e_sched.json")))
    sched = {int(k): {int(t): v for t, v in d.items()} for k, d in J["sched"].items()}
    S2 = [s for s in seeds for _ in (0, 1)]

    class SchedPop(V.Pop):
        def step(self, worlds, actives, var):
            t = (self.ticks_lived // 25) * 25                              # 日程点每 25 tick 一个（V01d 的 metric 间隔）；t < 25 用默认
            for i in range(0, self.n, 2):
                if t in sched[self.seeds[i]] and sched[self.seeds[i]][t] != self.tun[i]:
                    self.set_tun(i, sched[self.seeds[i]][t])
            return super().step(worlds, actives, var)

    V.Pop = SchedPop
    V.live(S2, [False, False] * len(seeds), out, ticks, log=lambda m: print(m, flush=True))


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
