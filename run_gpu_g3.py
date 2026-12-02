"""G3 主结果（预注册 §2.18），台式机 GPU（--device dml：DirectML；--device rocm：TheRock 的 Windows 原生 ROCm，2026-11-24 晚起）。四个条件各一个子进程同时跑，每个子进程 8 个种子批量地活。

文件名以 run_gpu_ 开头：外部的暂停脚本 把它当显卡实验（不降优先级、不挂起）。需要临时让出显卡时出现 results/.gpu_pause：
子进程存档后退出（返回码 3），等标志消失后从存档继续。

  .venv/Scripts/python.exe run_gpu_g3.py [--ticks 3000] [--conds CCS,T_online,T_online_deup,T_periodic] [--device rocm] [--max-running 2]
  O4a：... --conds CCS,C_sleep,C_half,C_bounded --seeds 200,...,207 --out results/o4_dev
  W2（§2.18b）：... --world w2 --conds CCS,T_online,T_periodic,T_online_deup,C_sleep --out results/w2 --max-running 3
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = {"dml": os.path.join(ROOT, ".venv-dml", "Scripts", "python.exe"), "rocm": os.path.join(ROOT, ".venv-rocm", "Scripts", "python.exe"),
      "cuda": os.path.join(ROOT, ".venv-cuda", "Scripts", "python.exe")}   # 2026-11-29 晚：换 RTX 3070（CUDA 12.8）
FLAG = os.path.join(ROOT, "results", ".gpu_pause")
OUT = os.path.join(ROOT, "results", "g3")
SEEDS = list(range(8))


def child(cond, ticks, device, world="g3"):
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x20)   # 正常优先级
    import torch
    if device == "dml":
        import torch_directml
        torch.backends.mha.set_fastpath_enabled(False)
        dev = torch_directml.device()
    else:
        dev = torch.device("cuda")                                        # ROCm 版 PyTorch 的设备名也是 cuda
    sys.path.insert(0, ROOT)
    import ccs.v01 as V
    import importlib
    G = importlib.import_module({"w2": "ccs.g3w2"}.get(world, "ccs.g3"))   # W2（预注册 §2.18b）：成长世界阶段 4
    V.DEV, G.PAUSE_FLAG = dev, FLAG
    S = G.live(cond, SEEDS, os.path.join(OUT, cond), ticks, log=lambda m: print(m, flush=True))
    sys.exit(3 if S.get("paused") else 0)


def saved_then_crashed(cond):
    """事件日志最后一条是 pause_for_game（存档已完成）。"""
    try:
        with open(os.path.join(OUT, cond, "events.jsonl"), encoding="utf-8") as f:
            last = f.readlines()[-1]
        return '"pause_for_game"' in last
    except (OSError, IndexError):
        return False


MAX_RETRY = 3   # 2026-11-24 21:38：两个子进程同时在显卡上报错崩溃（DirectML 报错信息是 GBK，被当 UTF-8 解码，原错误看不到）。
                # 每 tick 的随机数按 (种子, tick) 固定，从最近存档续跑逐位相同（CPU 上核对过；显卡上驱动出错前后续跑也逐位相同，11-24 核对），所以崩溃可按"从存档重来"处理；每条件最多 3 次，再崩才算 FAILED。


def main(ticks, conds, max_running=4, device="dml", world="g3"):
    # max_running：同时在显卡上的子进程数。四个一起跑时显存占满并溢出到内存约 8.8 GB，11-24 晚驱动出错；之后用 2。
    os.makedirs(OUT, exist_ok=True)
    todo, running, retries = list(conds), {}, {c: 0 for c in conds}
    while todo or running:
        for c, p in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[c]
            if rc == 3:
                print(time.strftime("%H:%M:%S"), f"{c} paused (flag)", flush=True); todo.insert(0, c)
            elif rc != 0 and saved_then_crashed(c):
                # 2026-11-24：DirectML 子进程偶尔在"存档、记下暂停"之后退出时崩溃（rc 3221225477）；存档是原子写入的，按暂停处理
                print(time.strftime("%H:%M:%S"), f"{c} crashed after saving (rc={rc}), requeued", flush=True); todo.insert(0, c)
            elif rc != 0 and retries[c] < MAX_RETRY and os.path.exists(os.path.join(OUT, c, "state.pt")):
                retries[c] += 1
                print(time.strftime("%H:%M:%S"), f"{c} crashed (rc={rc}), requeued from last checkpoint (retry {retries[c]}/{MAX_RETRY})", flush=True)
                todo.insert(0, c)                                  # 排回队首：刷新 / 崩溃后原来在跑的先续上
            elif rc != 0:
                print(time.strftime("%H:%M:%S"), f"FAILED {c} rc={rc}", flush=True)
            else:
                print(time.strftime("%H:%M:%S"), f"done {c}", flush=True)
        while todo and len(running) < max_running and not os.path.exists(FLAG):
            c = todo.pop(0)
            running[c] = subprocess.Popen([PY[device], os.path.abspath(__file__), "--child", c, "--ticks", str(ticks), "--device", device,
                                           "--seeds", ",".join(map(str, SEEDS)), "--out", OUT, "--world", world], cwd=ROOT)
        time.sleep(20)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=3000)
    ap.add_argument("--conds", default="CCS,T_online,T_online_deup,T_periodic")
    ap.add_argument("--child")
    ap.add_argument("--max-running", type=int, default=4)
    ap.add_argument("--device", default="dml", choices=["dml", "rocm", "cuda"])
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))     # O4a（2026-11-25）：开发 200–207、确认 300–315
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--world", default="g3", choices=["g3", "w2"])
    a = ap.parse_args()
    SEEDS, OUT = [int(x) for x in a.seeds.split(",")], os.path.abspath(a.out)
    child(a.child, a.ticks, a.device, a.world) if a.child else main(a.ticks, a.conds.split(","), a.max_running, a.device, a.world)
